"""
Conveyor IN/OUT pallet counter (single doorway, one tripwire pair).

Pipeline per frame:
  YOLO detection -> nearest-centroid tracker -> two-line tripwire
  -> INPUT (line 1 then 2) / OUTPUT (line 2 then 1) -> reporter

Run it through the launcher (works the same in PowerShell and bash):
    python run.py conveyor --source video.mp4 --model weights.pt --lines lines.json

Configuration is read from environment variables so the same file runs
unchanged on the edge device; run.py maps its flags onto them:
    CONVEYOR_MODEL, CONVEYOR_LINES, CONVEYOR_VIDEO (replay) / CAMERA_INOUT_URL (live),
    CONVEYOR_TRACK_CLASSES, CONVEYOR_IMGSZ, CONVEYOR_CONF, CONVEYOR_MATCH_DIST,
    CONVEYOR_AGNOSTIC_NMS, CONVEYOR_OUTPUT, CONVEYOR_SHOW, CONVEYOR_SPEED, CONVEYOR_HOLD

Replaying a file uses the video's own clock, so counts are identical at any
playback or processing speed.
"""
from collections import defaultdict
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))  # shared camera_config
from camera_config import camera_url
try:
    from sklearn.cluster import DBSCAN  # only needed for box counting
except ImportError:
    DBSCAN = None
import matplotlib.pyplot as plt
from collections import Counter
from ultralytics import YOLO
import numpy as np
import random
import torch
import time
import json
import cv2
import os
import requests
from uuid import uuid4
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from reporting import create_reporter  # backend client if installed, else console

def get_filename():
    current_date = datetime.now().strftime("%Y-%m-%d")

    base_filename0 = f"Prediction_outputs/New_nvr/ch0/Camera_ch0_{current_date}.avi"
    base_filename1 = f"Prediction_outputs/New_nvr/ch0/Pred_ch0_{current_date}.avi"

    counter = 1
    Camera_outputs = base_filename0
    Yolo_outputs   = base_filename1

    print('Camera_outputs:', Camera_outputs)
    print('Yolo_outputs:', Yolo_outputs)

    # Check BOTH files properly
    while os.path.exists(Yolo_outputs) or os.path.exists(Camera_outputs):
        Camera_outputs = f"Prediction_outputs/New_nvr/ch0/Camera_ch0_{current_date}_{counter}.avi"
        Yolo_outputs   = f"Prediction_outputs/New_nvr/ch0/Pred_ch0_{current_date}_{counter}.avi"
        counter += 1

        print('Camera_outputs:', Camera_outputs)
        print('Yolo_outputs:', Yolo_outputs)

    return Camera_outputs, Yolo_outputs

### reporting integration
fastapi_reporter = create_reporter(
    api_url=(
        "http://127.0.0.1:8000"
        "/api/scan"
    ),
    device_id="DEVICE-01",
    camera_id="CAM-01",
    loc_id="LOC-01",
    host_shared_dir="outputs/shared_images",
    container_shared_dir="/shared_images",
    auxiliary_rtsp_urls=[
        camera_url("CONVEYOR_SIDE"),
        camera_url("OCR"),
    ],
)
Pallet_lable='Dummy'
Confidence =0.95

# ---------------------------------
CLASS_NAMES = ["box", "pallet","Label","Forklift"]  
BOX_CLASS_ID = CLASS_NAMES.index("box")
PALLET_CLASS_ID = CLASS_NAMES.index("pallet")

# Helper Functions (same as before)
def iou(box1, box2):
    x1, y1, x2, y2 = box1
    xx1, yy1, xx2, yy2 = box2
    xi1 = max(x1, xx1); yi1 = max(y1, yy1)
    xi2 = min(x2, xx2); yi2 = min(y2, yy2)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (xx2 - xx1) * (yy2 - yy1)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def non_max_suppression(bboxes, iou_threshold=0.5):
    bboxes = np.array(bboxes, dtype=float)
    keep = []
    while len(bboxes) > 0:
        current = bboxes[0]
        keep.append(current)
        rest = bboxes[1:]
        new_rest = [box for box in rest if iou(current.tolist(), box.tolist()) <= iou_threshold]
        bboxes = np.array(new_rest)
    return [b.astype(int) for b in keep]

def draw_text_with_background(image, text, pos, font=cv2.FONT_HERSHEY_DUPLEX, font_scale=0.7, text_color=(0, 0, 255), bg_color=(255, 255, 255), thickness=1, padding=5):
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(image, (x - padding, y - text_height - padding), (x + text_width + padding, y + padding), bg_color, -1)
    cv2.putText(image, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
# ---------------------------------
# Use GPU if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Paths
yolo_model_path = 'Demo/best.pt'
yolo_model_path = 'models/Pallet_count_coco_carton_mod_13_July_2026.engine'#Pallet_count_label_coco_carton_mod_09_July_2026_yolo26n
#yolo_model_path = 'models/Pallet_count_elev_27_July_2026.engine'
video_path = 'Demo/new_dataset_02July2026_long.mp4'
json_file_path = 'Annotated_slots/Demo_day_14_july.json'
video_path = camera_url("INOUT") # New NVR
#video_path ='Prediction_outputs/New_nvr/ch0/donot_delete/Camera_ch0_2026-07-14_6.avi'
#video_path = 'Prediction_outputs/New_nvr/ch0/Camera_ch0_2026-07-21_3.avi'

# Test/replay overrides (defaults above stay the production values)
yolo_model_path = os.getenv("CONVEYOR_MODEL", yolo_model_path)
json_file_path = os.getenv("CONVEYOR_LINES", json_file_path)
video_path = os.getenv("CONVEYOR_VIDEO") or video_path
REPLAY = bool(os.getenv("CONVEYOR_VIDEO"))
SHOW_WINDOW = os.getenv("CONVEYOR_SHOW", "1") != "0"
OUTPUT_VIDEO = os.getenv("CONVEYOR_OUTPUT")
MATCH_DISTANCE = float(os.getenv("CONVEYOR_MATCH_DIST", "100"))
PLAYBACK_SPEED = float(os.getenv("CONVEYOR_SPEED", "1"))  # window replay only, e.g. 0.25 = 4x slower
HOLD_LAST_FRAME = os.getenv("CONVEYOR_HOLD", "0") != "0"  # keep window open at the end until a key
DETECT_KWARGS = {"verbose": False}
if os.getenv("CONVEYOR_IMGSZ"):
    DETECT_KWARGS["imgsz"] = int(os.getenv("CONVEYOR_IMGSZ"))
if os.getenv("CONVEYOR_CONF"):
    DETECT_KWARGS["conf"] = float(os.getenv("CONVEYOR_CONF"))
# One box per object across classes: stops a pallet detected as two classes in
# the same frame from becoming two tracks (and two counts)
if os.getenv("CONVEYOR_AGNOSTIC_NMS", "0") != "0":
    DETECT_KWARGS["agnostic_nms"] = True

# Video time when replaying a file, so results do not depend on playback speed
_video_clock = [0.0]
def clock():
    return _video_clock[0] if REPLAY else time.time()

# Load YOLO model
model = YOLO(yolo_model_path)

# Which classes are tracked as pallets: env list, else "pallet" if the model
# has it, else every non-label class (e.g. a product-class model).
MODEL_NAMES = {int(k): v for k, v in model.names.items()}
_lower = [n.lower() for n in MODEL_NAMES.values()]
if os.getenv("CONVEYOR_TRACK_CLASSES"):
    TRACK_CLASS_NAMES = {c.strip().lower() for c in os.getenv("CONVEYOR_TRACK_CLASSES").split(",")}
elif "pallet" in _lower:
    TRACK_CLASS_NAMES = {"pallet"}
else:
    TRACK_CLASS_NAMES = {n for n in _lower if "label" not in n}
BOX_COUNTING = ("box" in _lower and DBSCAN is not None
                and os.getenv("CONVEYOR_BOX_COUNT", "1") != "0")
if BOX_COUNTING:
    BOX_CLASS_ID = _lower.index("box")
    PALLET_CLASS_ID = _lower.index("pallet") if "pallet" in _lower else -1
print(f"[INFO] Model classes: {MODEL_NAMES}")
print(f"[INFO] Tracked classes: {sorted(TRACK_CLASS_NAMES)}  box counting: {BOX_COUNTING}")

# Load direction lines
with open(json_file_path, 'r') as file:
    annotation_data = json.load(file)

# Parse lines
lines_data = annotation_data["lines"]
lines = sorted(lines_data, key=lambda x: x["order"])

print(f"[INFO] Loaded {len(lines)} direction lines")

# Open video
# A bare number is a local camera index (e.g. "0" = built-in webcam)
cap = cv2.VideoCapture(int(video_path) if str(video_path).isdigit() else video_path)
ret, frame = cap.read()

#frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)#ROTATE_90_CLOCKWISE ROTATE_90_COUNTERCLOCKWISE
if not ret:
    raise ValueError("Could not read video file")

VIDEO_HEIGHT, VIDEO_WIDTH = frame.shape[:2]
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

print(f"[INFO] Video resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
S = min(1.0, VIDEO_HEIGHT / 2160)  # overlay scale (layout below is for 4K)

# Convert normalized coordinates to pixel coordinates
def denormalize_points(points_norm, img_width, img_height):
    """Convert normalized coordinates to pixel coordinates"""
    points_pixel = []
    for norm_x, norm_y in points_norm:
        x = int(norm_x * img_width)
        y = int(norm_y * img_height)
        points_pixel.append((x, y))
    return points_pixel

# Prepare lines with pixel coordinates
lines_pixel = []
for line in lines:
    points_norm = line["points_norm"]
    points_pixel = denormalize_points(points_norm, VIDEO_WIDTH, VIDEO_HEIGHT)
    lines_pixel.append({
        "order": line["order"],
        "points": points_pixel,
        "crossed_pallets": set()
    })

# Video writer setup - FIXED to use correct dimensions
fps = cap.get(cv2.CAP_PROP_FPS) or 30
output_video_path = "InOut/output_videos/output_line_direction.avi"
out = None
if REPLAY:
    # Replay: no raw-camera recording; optionally save the annotated frames
    if OUTPUT_VIDEO:
        os.makedirs(os.path.dirname(OUTPUT_VIDEO) or ".", exist_ok=True)
        out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*'mp4v'), fps, (VIDEO_WIDTH, VIDEO_HEIGHT))
        output_video_path = OUTPUT_VIDEO
    Camera_outputs = OUTPUT_VIDEO
else:
    Camera_outputs, Yolo_outputs = get_filename()
    os.makedirs("InOut/output_videos", exist_ok=True)
    os.makedirs(os.path.dirname(Camera_outputs), exist_ok=True)

    # Use MJPG codec for better compatibility
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(Camera_outputs, fourcc, fps, (VIDEO_WIDTH, VIDEO_HEIGHT))

# Check if video writer opened successfully
if out is None:
    save_video = False
elif not out.isOpened():
    print("[WARNING] MJPG codec failed, trying XVID...")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(Camera_outputs, fourcc, fps, (VIDEO_WIDTH, VIDEO_HEIGHT))

if out is None:
    pass
elif not out.isOpened():
    print("[ERROR] Could not create video writer!")
    print("Will process without saving video")
    save_video = False
else:
    save_video = True
    print(f"[INFO] Video will be saved to: {Camera_outputs}")

class PalletTracker:
    """Track individual pallet crossing lines"""
    def __init__(self, pallet_id, center_x, center_y, class_name=None):
        self.id = pallet_id
        self.positions = []
        self.crossed_lines = set()
        self.cross_sequence = []
        self.last_position = (center_x, center_y)
        self.first_seen = clock()
        self.last_seen = clock()
        self.direction = None
        self.counted = False
        self.class_votes = Counter()
        if class_name:
            self.class_votes[class_name] += 1

    @property
    def class_name(self):
        return self.class_votes.most_common(1)[0][0] if self.class_votes else None

    def update_position(self, center_x, center_y, class_name=None):
        self.positions.append((center_x, center_y))
        self.last_position = (center_x, center_y)
        self.last_seen = clock()
        if class_name:
            self.class_votes[class_name] += 1
        if len(self.positions) > 30:
            self.positions.pop(0)
    
    def check_line_crossing(self, line, line_idx):
        """Check if pallet crossed Line 1 and Line 2 only."""
        
        # Only process Line 1 and Line 2
        if line["order"] not in [1, 2]:
            return False
        
        if len(self.positions) < 2:
            return False

        prev_x, prev_y = self.positions[-2]
        curr_x, curr_y = self.positions[-1]
        (x1, y1), (x2, y2) = line["points"]

        crossed = line_intersection(
            prev_x, prev_y,
            curr_x, curr_y,
            x1, y1,
            x2, y2
        )

        if crossed and line_idx not in self.crossed_lines:
            self.crossed_lines.add(line_idx)
            
            # Store the line order (1 or 2) in sequence
            line_order = line["order"]
            self.cross_sequence.append(line_order)

            print(f"[TRACK] Pallet {self.id} crossed LINE {line_order} "
                f"(Sequence: {self.cross_sequence})")

            # Keep only the last two crossings
            if len(self.cross_sequence) > 2:
                self.cross_sequence = self.cross_sequence[-2:]

            # Check if we have exactly 2 crossings and they're both Line 1 and 2
            if len(self.cross_sequence) == 2 and not self.counted:
                
                # Check if both lines have been crossed
                if set(self.cross_sequence) == {1, 2}:
                    
                    if self.cross_sequence == [1, 2]:
                        self.direction = "INPUT"
                        self.counted = True
                        print(f"[COUNT] t={clock():.1f}s Pallet {self.id} -> INPUT (1 -> 2)")
                        return "INPUT"

                    elif self.cross_sequence == [2, 1]:
                        self.direction = "OUTPUT"
                        self.counted = True
                        print(f"[COUNT] t={clock():.1f}s Pallet {self.id} -> OUTPUT (2 -> 1)")
                        return "OUTPUT"
                        
                    # Reset sequence if it's not a valid 1->2 or 2->1 pattern
                    else:
                        self.cross_sequence = []

            return True

        return False

def line_intersection(p1_x, p1_y, p2_x, p2_y, p3_x, p3_y, p4_x, p4_y):
    """Check if line segment (p1-p2) intersects with line segment (p3-p4)"""
    def orientation(px, py, qx, qy, rx, ry):
        val = (qy - py) * (rx - qx) - (qx - px) * (ry - qy)
        if val == 0: return 0
        return 1 if val > 0 else 2
    
    o1 = orientation(p1_x, p1_y, p2_x, p2_y, p3_x, p3_y)
    o2 = orientation(p1_x, p1_y, p2_x, p2_y, p4_x, p4_y)
    o3 = orientation(p3_x, p3_y, p4_x, p4_y, p1_x, p1_y)
    o4 = orientation(p3_x, p3_y, p4_x, p4_y, p2_x, p2_y)
    
    if o1 != o2 and o3 != o4:
        return True
    
    if o1 == 0 and on_segment(p1_x, p1_y, p3_x, p3_y, p2_x, p2_y): return True
    if o2 == 0 and on_segment(p1_x, p1_y, p4_x, p4_y, p2_x, p2_y): return True
    if o3 == 0 and on_segment(p3_x, p3_y, p1_x, p1_y, p4_x, p4_y): return True
    if o4 == 0 and on_segment(p3_x, p3_y, p2_x, p2_y, p4_x, p4_y): return True
    
    return False

def lines_in_crossing_order(tracker, lines_pixel):
    """
    (idx, line) pairs ordered by where the tracker's last step crosses each
    line. When one step jumps over both lines, they are recorded in the
    order the pallet actually passed them, not in list order.
    """
    indexed = list(enumerate(lines_pixel))
    if len(tracker.positions) < 2:
        return indexed
    (px, py), (qx, qy) = tracker.positions[-2], tracker.positions[-1]
    dx, dy = qx - px, qy - py

    def t_along_step(item):
        (ax, ay), (bx, by) = item[1]["points"]
        ex, ey = bx - ax, by - ay
        denom = dx * ey - dy * ex
        if denom == 0:
            return float("inf")
        return ((ax - px) * ey - (ay - py) * ex) / denom

    return sorted(indexed, key=t_along_step)

def on_segment(px, py, qx, qy, rx, ry):
    """Check if point q lies on line segment pr"""
    return (min(px, rx) <= qx <= max(px, rx) and 
            min(py, ry) <= qy <= max(py, ry))

def detect_pallets(frame):
    """Detect pallets and return bounding boxes with centers"""
    results = model(frame, **DETECT_KWARGS)
    pallets = []

    for result in results:
        if result.boxes is not None:
            for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy()):
                class_name = result.names[int(cls)]
                if class_name.lower() in TRACK_CLASS_NAMES:
                    x1, y1, x2, y2 = map(int, box[:4])
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    pallets.append({
                        'bbox': (x1, y1, x2, y2),
                        'center': (center_x, center_y),
                        'class_name': class_name,
                    })
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    cv2.circle(frame, (center_x, center_y), 20, (0, 255, 0), -1)
    
    return pallets

# Initialize tracking
pallet_trackers = {}
next_pallet_id = 0
tracking_timeout = 1.0

# Statistics
stats = {
    "input": 0,
    "output": 0
}
class_stats = defaultdict(lambda: {"input": 0, "output": 0})

font = cv2.FONT_HERSHEY_SIMPLEX
line_colors = {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 255, 255), 4: (0, 0, 255)}

# Show line configuration
debug_frame = frame.copy()
for line in lines_pixel:
    p1, p2 = line["points"]
    order = line["order"]
    color = line_colors[order]
    cv2.line(debug_frame, p1, p2, color, 3)
    cv2.circle(debug_frame, p1, 6, color, -1)
    cv2.circle(debug_frame, p2, 6, color, -1)
    
    mid_x = (p1[0] + p2[0]) // 2
    mid_y = (p1[1] + p2[1]) // 2
    cv2.putText(debug_frame, f"LINE {order}", (mid_x-30, mid_y-10), 
                font, 0.6, color, 2)
'''
cv2.imshow("Direction Lines - Press any key to start", debug_frame)
cv2.waitKey(0)
cv2.destroyAllWindows()
'''
print("[INFO] Starting pallet direction tracking...")
print("[INFO] Direction detection: 1 -> 2 -> 3 -> 4 = INPUT, 4 -> 3 -> 2 -> 1 = OUTPUT")
print("[INFO] Press 'q' to quit, 'r' to reset counters")

# Main loop
frame_count = 0
total_boxes_counted = 0  # Track total boxes across all pallets
total_pallet_count = 0

### reporting integration
EVENT_TIMEOUT_SECONDS = 15.0

pending_fastapi_events = {}
### end: reporting integration

while cap.isOpened():
    
    ret, frame = cap.read()
    #VIDEO_HEIGHT, VIDEO_WIDTH = frame.shape[:2]

    #frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)#ROTATE_90_CLOCKWISE ROTATE_90_COUNTERCLOCKWISE
    if not ret:
        break
    image_original = frame.copy()

    frame_count += 1
    if REPLAY:
        _video_clock[0] = frame_count / fps
    current_time = clock()
    
    # Detect pallets for tracking
    detected_pallets = detect_pallets(frame)
    
    # Update existing trackers or create new ones
    matched_ids = set()
    
    for pallet in detected_pallets:
        center = pallet['center']
        best_match = None
        best_distance = MATCH_DISTANCE

        for tid, tracker in pallet_trackers.items():
            if tid in matched_ids:
                continue
            last_x, last_y = tracker.last_position
            distance = np.sqrt((center[0] - last_x)**2 + (center[1] - last_y)**2)
            if distance < best_distance:
                best_distance = distance
                best_match = tid
        
        if best_match is not None:
            matched_ids.add(best_match)
            pallet_trackers[best_match].update_position(center[0], center[1], pallet['class_name'])
        else:
            tracker = PalletTracker(next_pallet_id, center[0], center[1], pallet['class_name'])
            pallet_trackers[next_pallet_id] = tracker
            next_pallet_id += 1
    
    # Remove old trackers
    for tid in list(pallet_trackers.keys()):
        if current_time - pallet_trackers[tid].last_seen > tracking_timeout:
            del pallet_trackers[tid]
    
    # Check line crossings for each tracker
    for tid, tracker in pallet_trackers.items():
        for idx, line in lines_in_crossing_order(tracker, lines_pixel):
            result = tracker.check_line_crossing(line, idx)
            if result == "INPUT":
                stats["input"] += 1
                class_stats[tracker.class_name]["input"] += 1
                ### reporting integration
                pending_fastapi_events[tid] = {
                    "source_scan_type": "inbound",
                    "frame": frame.copy(),
                    "detected_at": clock(),
                    "class_name": tracker.class_name,
                }

                print(
                    f"[FASTAPI PENDING] pallet_id={tid} "
                    f"direction=inbound"
                )
                ###
            elif result == "OUTPUT":
                stats["output"] += 1
                class_stats[tracker.class_name]["output"] += 1
                ### reporting integration
                pending_fastapi_events[tid] = {
                    "source_scan_type": "outbound",
                    "frame": frame.copy(),
                    "detected_at": clock(),
                    "class_name": tracker.class_name,
                }

                print(
                    f"[FASTAPI PENDING] pallet_id={tid} "
                    f"direction=outbound"
                )
                ###
    
    # Draw lines
    for line in lines_pixel:
        p1, p2 = line["points"]
        order = line["order"]
        color = line_colors[order]
        cv2.line(frame, p1, p2, color, 3)
        cv2.circle(frame, p1, 6, color, -1)
        cv2.circle(frame, p2, 6, color, -1)
        
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2
        cv2.putText(frame, f"LINE {order}", (mid_x-30, mid_y-10), 
                    font, 0.6, color, 2)
    
    # Draw tracker information
    for tid, tracker in list(pallet_trackers.items()):
        if tracker.positions:
            last_pos = tracker.positions[-1]
            cv2.putText(frame, f"ID:{tid} {tracker.class_name or ''}", (last_pos[0]-20, last_pos[1]-10),
                       font, 1.4 * S, (255, 255, 0), 2)
            if tracker.cross_sequence:
                seq_text = f"[{','.join(map(str, tracker.cross_sequence))}]"
                cv2.putText(frame, seq_text, (last_pos[0]-30, last_pos[1]-25), 
                           font, 0.3, (0, 255, 255), 1)
    
    # Draw statistics
    # Panel laid out for a 4K stream; scaled down for smaller video
    def P(x, y_from_bottom):
        return (int(x * S), VIDEO_HEIGHT - int(y_from_bottom * S))
    fs, th = 3 * S, max(1, int(5 * S))
    cv2.rectangle(frame, P(0, 500), P(600, 10), (255, 255, 255), -1)
    cv2.putText(frame, f"INPUT : {stats['input']}"                    , P(10, 420), font, fs, (0, 0, 0), th)# cv2.putText(frame, f"INPUT (1 -> 2 -> 3 -> 4): {stats['input']}"  , (10, VIDEO_HEIGHT-420), font, 3, (255, 255, 255), 5)
    cv2.putText(frame, f"OUTPUT: {stats['output']}"                   , P(10, 320), font, fs, (0, 0, 0), th)# cv2.putText(frame, f"OUTPUT (4 -> 3 -> 2 -> 1): {stats['output']}", (10, VIDEO_HEIGHT-320), font, 3, (255, 255, 255), 5)
    cv2.putText(frame, f"NET   : {stats['input'] - stats['output']}"  , P(10, 220), font, fs, (0, 0, 0), th)# cv2.putText(frame, f"NET: {stats['input'] - stats['output']}"     , (10, VIDEO_HEIGHT-220), font, 3, (255, 255, 255), 5)
    cv2.putText(frame, f"ACTIVE: {len(pallet_trackers)}"              , P(10, 120), font, fs, (0, 0, 0), th)# cv2.putText(frame, f"ACTIVE: {len(pallet_trackers)}"              , (10, VIDEO_HEIGHT-120), font, 3, (255, 255, 255), 5)
    cv2.putText(frame, f"PALLETS: {total_pallet_count}",                P(10, 20 ), font, fs, (0, 0, 0), th)
    for k, (cname, cs) in enumerate(sorted(class_stats.items(), key=lambda kv: str(kv[0]))):
        cv2.putText(frame, f"{cname}: IN {cs['input']} OUT {cs['output']}",
                    P(10, 560 + 90 * k), font, fs * 0.6, (0, 255, 255), th)
   #cv2.putText(frame, f"PALLETS: {total_pallet_count}", (10, VIDEO_HEIGHT-20), font, 3, (255, 255, 0), 5)

    #----------------- Box counting ----------------
    # Create a copy of the frame for box counting (resized for YOLO)
    # Clean frame: `frame` already carries the drawn lines and stats
    # panel, which the detector would otherwise see.
    if BOX_COUNTING:
        image_for_yolo = cv2.resize(image_original, (640, 640))
        results_yolo = model(image_for_yolo, verbose=False)[0]
        detections = results_yolo.boxes
    else:
        detections = []  # model has no "box" class: skip box counting

    boxes = []
    pallets_yolo = []

    for box in detections:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls_id == BOX_CLASS_ID:
            boxes.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))
        elif cls_id == PALLET_CLASS_ID:
            pallets_yolo.append((x1, y1, x2, y2))

    if len(pallets_yolo) == 0:
        pallets_yolo = [(0, 0, 2048, 2048)]

    filtered_pallets = non_max_suppression(pallets_yolo, iou_threshold=0.5)

    Pallet_num = 0
    
    # Create overlay for box counting visualization (on original frame size)
    overlay_frame = frame.copy()

    ### reporting integration
    detected_count_result = None
    ### end: reporting integration
    for px1, py1, px2, py2 in filtered_pallets:
        pallet_boxes = []
        filtered_boxes = []

        # First pass: collect all boxes within this pallet
        for (bx1, by1, bx2, by2), (cx, cy) in boxes:
            if px1 <= cx <= px2 and py1 <= cy <= py2:
                overlap = any(iou((bx1, by1, bx2, by2), fb) > 0.3 for fb in filtered_boxes)
                if not overlap:
                    filtered_boxes.append((bx1, by1, bx2, by2))
                    pallet_boxes.append((cx, cy))

        # Apply NMS to clean up overlapping boxes
        filtered_boxes = non_max_suppression(filtered_boxes, iou_threshold=0.3)
    
        # Update pallet_boxes to match filtered_boxes
        pallet_boxes = [((bx1 + bx2) // 2, (by1 + by2) // 2) for (bx1, by1, bx2, by2) in filtered_boxes]

        # Skip if no boxes found
        if len(pallet_boxes) == 0:
            continue

        # Convert to numpy array for clustering
        centers = np.array(pallet_boxes)
        total_boxes_actual = len(centers)

        ### reporting integration
        detected_count_result = {
            "quantity": total_boxes_actual,
            "confidence": 0.95,  # temporary until AI coder provides confidence
            "frame": frame.copy(),
        }
        ### reporting integration
    
        # Cluster boxes by x-coordinate to identify columns
        x_coords = centers[:, 0].reshape(-1, 1)
        
        # Only apply DBSCAN if we have enough points
        if len(centers) >= 2:
            db = DBSCAN(eps=25, min_samples=2).fit(x_coords)
            labels = db.labels_
        else:
            labels = np.array([0])  # Single point
        
        # Group centers by cluster label
        groups = []
        for label in sorted(set(labels)):
            if label == -1:
                continue
            group = centers[labels == label]
            groups.append(group)
    
        # ================ COUNTING LOGIC ================
        calculated_total_direct = len(centers)
    
        # Grid-based calculation (for display/verification)
        if groups:
            group_sizes = [len(g) for g in groups]
            if len(set(group_sizes)) == 1:
                rows = group_sizes[0]
                cols = len(groups)
                calculated_total_grid = rows * cols
            else:
                rows = max(group_sizes)
                cols = len(groups)
                calculated_total_grid = rows * cols
        else:
            rows = 0
            cols = 0
            calculated_total_grid = 0
    
        # ALWAYS use direct count as the final answer
        calculated_total = calculated_total_direct
    
        # ================ VISUALIZATION on ORIGINAL frame ================
        # Scale boxes from 640x640 back to original frame size
        scale_x = VIDEO_WIDTH / 640
        scale_y = VIDEO_HEIGHT / 640
        
        for idx, (bx1, by1, bx2, by2) in enumerate(filtered_boxes):
            # Scale coordinates back to original size
            bx1_orig = int(bx1 * scale_x)
            by1_orig = int(by1 * scale_y)
            bx2_orig = int(bx2 * scale_x)
            by2_orig = int(by2 * scale_y)
            
            # Draw box number on original frame
            center_x_orig = (bx1_orig + bx2_orig) // 2
            center_y_orig = (by1_orig + by2_orig) // 2
            #cv2.putText(frame, str(idx + 1), (center_x_orig - 10, center_y_orig + 5),   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            cv2.rectangle(frame, (bx1_orig, by1_orig), (bx2_orig, by2_orig), (0, 255, 0), 1)
    
        # Display information on original frame
        px1_orig = int(px1 * scale_x)
        py1_orig = int(py1 * scale_y)
        px2_orig = int(px2 * scale_x)
        py2_orig = int(py2 * scale_y)
        
        info_y_offset = py1_orig + 20
        draw_text_with_background(frame, f"Pallet {Pallet_num}", (px1_orig, info_y_offset))
        draw_text_with_background(frame, f"Boxes: {calculated_total}", (px1_orig, info_y_offset + 30))
    
        if groups:
            group_info = f"Groups: {len(groups)}, Layout: {rows}x{cols}"
            draw_text_with_background(frame, group_info, (px1_orig, info_y_offset + 60))
    
        # Draw pallet boundary on original frame
        #cv2.rectangle(frame, (px1_orig, py1_orig), (px2_orig, py2_orig), (255, 0, 0), 3)
    
        Pallet_num += 1
        
        total_boxes_counted += calculated_total
    
    total_pallet_count = Pallet_num

    ### reporting integration
    if pending_fastapi_events:
        now = clock()

        # Current temporary logic:
        # assign the ready count to the oldest pending pallet event.
        if detected_count_result is not None:
            oldest_pallet_id = min(
                pending_fastapi_events,
                key=lambda pallet_id: pending_fastapi_events[pallet_id][
                    "detected_at"
                ],
            )

            event = pending_fastapi_events.pop(oldest_pallet_id)

            quantity = detected_count_result["quantity"]

            if quantity > 0:
                send_result = fastapi_reporter.send_success(
                    source_scan_type=event["source_scan_type"],
                    raw_item_name=Pallet_lable,
                    quantity=quantity,
                    confidence=detected_count_result["confidence"],
                    frame=detected_count_result["frame"],
                )

                print(
                    f"[FASTAPI RESULT] pallet_id={oldest_pallet_id} "
                    f"success={send_result['success']} "
                    f"quantity={quantity}"
                )

        # Send unknown when direction is known but count never becomes ready.
        for pallet_id, event in list(pending_fastapi_events.items()):
            elapsed_seconds = now - event["detected_at"]

            if BOX_COUNTING and elapsed_seconds < EVENT_TIMEOUT_SECONDS:
                continue

            send_result = fastapi_reporter.send_unknown(
                source_scan_type=event["source_scan_type"],
                raw_item_name=event.get("class_name") or Pallet_lable,
                quantity=None,
                confidence=0.0,
                frame=event["frame"],
                failure_reason="count_timeout" if BOX_COUNTING else "box_counting_disabled",
            )

            print(
                f"[FASTAPI UNKNOWN] pallet_id={pallet_id} "
                f"direction={event['source_scan_type']} "
                f"success={send_result['success']}"
            )

            del pending_fastapi_events[pallet_id]
    ### end: reporting integration
    # Add box counting summary to frame
    #cv2.putText(frame, f"BOXES: {total_boxes_counted}", (10, 190), font, 1.0, (255, 255, 0), 2)
    #-----------------------------------------------
    timestamp_ = datetime.now().strftime("%I:%M:%S %p")
    cv2.rectangle(frame, (VIDEO_WIDTH-int(860*S), 0), (VIDEO_WIDTH, int(100*S)), (100, 100, 100), -1)
    cv2.putText(frame, f"Time:{timestamp_}",                                  (VIDEO_WIDTH-int(850*S), int(80*S)), cv2.FONT_HERSHEY_SIMPLEX, 3*S, (255  , 255, 255), max(1, int(5*S)))
    # Display frame
    if SHOW_WINDOW:
        disp_scale = min(1600 / VIDEO_WIDTH, 900 / VIDEO_HEIGHT, 1.0)
        frame_display = cv2.resize(frame, (int(VIDEO_WIDTH * disp_scale), int(VIDEO_HEIGHT * disp_scale)))
        cv2.imshow("Pallet Direction Tracking + Box Counting (Right Cam)0.", frame_display)

    # Write frame to video - NOW using original frame dimensions
    if save_video and out is not None and out.isOpened():
        try:
            out.write(frame if REPLAY else image_original)

        except Exception as e:
            print(f"[WARNING] Failed to write frame {frame_count}: {e}")
            # Try to reinitialize if error occurs
            if frame_count % 100 == 0:
                print(f"[INFO] Reinitializing video writer at frame {frame_count}")
                out.release()
                fourcc = cv2.VideoWriter_fourcc(*'MJPG')
                out = cv2.VideoWriter(output_video_path, fourcc, fps, (VIDEO_WIDTH, VIDEO_HEIGHT))
                if out.isOpened():
                    print("[INFO] Video writer reinitialized successfully")
                else:
                    print("[ERROR] Failed to reinitialize video writer")
                    save_video = False
    
    if not SHOW_WINDOW:
        continue
    key = cv2.waitKey(max(1, int(1000 / (fps * PLAYBACK_SPEED))) if REPLAY else 1) & 0xFF
    if key == ord(' '):  # pause / resume
        key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        stats = {"input": 0, "output": 0}
        pallet_trackers.clear()
        print("[INFO] Counters reset")

if SHOW_WINDOW and HOLD_LAST_FRAME:
    print("[INFO] Video finished - press any key in the window to close")
    cv2.waitKey(0)

# Final summary
print("\n" + "="*60)
print("FINAL DIRECTION COUNT SUMMARY (LINE-BASED)")
print("="*60)
print(f"INPUT Pallets  (1 -> 2 -> 3 -> 4):  {stats['input']}")
print(f"OUTPUT Pallets (4 -> 3 -> 2 -> 1):  {stats['output']}")
print(f"Net Flow (Input - Output): {stats['input'] - stats['output']}")
print("BY CLASS:")
for cname, cs in sorted(class_stats.items(), key=lambda kv: str(kv[0])):
    print(f"  {str(cname):15s} INPUT {cs['input']:3d}  OUTPUT {cs['output']:3d}")
print("="*60)
print(f"\nBOX COUNTING SUMMARY:")
print(f"Total Pallets detected: {total_pallet_count}")
print(f"Total Boxes counted: {total_boxes_counted}")
if total_pallet_count > 0:
    print(f"Average boxes per pallet: {total_boxes_counted / total_pallet_count:.1f}")
print("="*60)

cap.release()
if out is not None:
    out.release()
### reporting integration
if fastapi_reporter is not None:
    fastapi_reporter.close()
### end: reporting integration
cv2.destroyAllWindows()

print(f"\n[INFO] Output video saved to: {output_video_path}")