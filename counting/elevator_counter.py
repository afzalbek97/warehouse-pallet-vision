"""
Elevator IN/OUT pallet counter (two doors in one camera view, four lines).

Right door: lines 1-2, left door: lines 3-4. Leaving an elevator
(1->2 / 3->4) is INPUT, entering it (2->1 / 4->3) is OUTPUT.

Pipeline per frame:
  YOLO detection -> nearest-centroid tracker -> per-door two-line tripwire
  -> per-door INPUT / OUTPUT counts -> reporter

Run it through the launcher:
    python run.py elevator --source video.mp4 --model weights.pt --lines lines4.json

Configuration (environment variables, set by run.py):
    ELEVATOR_MODEL, ELEVATOR_LINES, ELEVATOR_VIDEO (replay) / CAMERA_ELEVATOR_MAIN_URL (live),
    ELEVATOR_TRACK_CLASSES, ELEVATOR_IMGSZ, ELEVATOR_CONF, ELEVATOR_MATCH_DIST,
    ELEVATOR_MASK, ELEVATOR_MAX_SECONDS, ELEVATOR_OUTPUT, ELEVATOR_SHOW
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
# def get_filename():
#     current_date = datetime.now().strftime("%Y-%m-%d")

#     base_filename0 = f"Prediction_outputs/nvr/hikvision/Main/Camera_hikvision_{current_date}.avi"
#     base_filename1 = f"Prediction_outputs/nvr/hikvision/Main/Pred_hikvision_{current_date}.avi"

#     counter = 1
#     Camera_outputs = base_filename0
#     Yolo_outputs = base_filename1

#     print('Camera_outputs:', Camera_outputs)
#     print('Yolo_outputs:', Yolo_outputs)

#     while os.path.exists(Yolo_outputs) or os.path.exists(Camera_outputs):
#         Camera_outputs = f"Prediction_outputs/nvr/hikvision/Main/Camera_hikvision_{current_date}_{counter}.avi"
#         Yolo_outputs = f"Prediction_outputs/nvr/hikvision/Main/Pred_hikvision_{current_date}_{counter}.avi"
#         counter += 1

#         print('Camera_outputs:', Camera_outputs)
#         print('Yolo_outputs:', Yolo_outputs)

#     return Camera_outputs, Yolo_outputs
Pallet_lable='Dummy'
Confidence =0.95

# ---------------- FastAPI reporting configuration ----------------
# Replace these deployment values before running.
reporter = create_reporter(
    api_url="http://127.0.0.1:8000/api/scan",
    device_id="DEVICE-01",
    camera_id="CAM-01",
    loc_id="LOC-01",
    host_shared_dir="outputs/shared_images",
    container_shared_dir="/shared_images",
    auxiliary_rtsp_urls=[
        # "rtsp://user:password@camera-address/Streaming/Channels/101",
    ],
)

# ---------------------------------
CLASS_NAMES = [
    "Box",
    "Pallet",
    "Label",
    "Forklift",
    "Pallet_bottle",
    "Pallet_blue",
    "Pallet_black",
    "Pallet_green"
]

BOX_CLASS_ID = CLASS_NAMES.index("Box")

PALLET_CLASS_IDS = {
    CLASS_NAMES.index("Pallet"),
    CLASS_NAMES.index("Pallet_bottle"),
    CLASS_NAMES.index("Pallet_blue"),
    CLASS_NAMES.index("Pallet_black"),
    CLASS_NAMES.index("Pallet_green"),
}

# Helper Functions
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
# Every path can be overridden from the environment, so the same script runs
# on the live camera or replays a recording with another model:
#   ELEVATOR_MODEL   .pt or .engine
#   ELEVATOR_LINES   JSON with lines of order 1-4 (tools/draw_tripwires.py --lines 4)
#   ELEVATOR_VIDEO   video file; when unset the ELEVATOR_MAIN camera is used
yolo_model_path = os.getenv("ELEVATOR_MODEL", 'models/Pallet_count_elev_27_July_2026.engine')
json_file_path = os.getenv("ELEVATOR_LINES", 'Annotated_slots/Demo_elv_24_july_R1.json')
video_path = os.getenv("ELEVATOR_VIDEO") or camera_url("ELEVATOR_MAIN")
model = YOLO(yolo_model_path)

# ---- Which detections are tracked, read from the model itself ----
# The original 8-class engine tracks "pallet". A model without that class
# (e.g. the 6-class product model) tracks every class except the label
# classes: a label sits on the load, so tracking it too would count the
# same load twice. ELEVATOR_TRACK_CLASSES="Dummy,paper cup" overrides both.
MODEL_NAMES = {int(k): str(v) for k, v in model.names.items()}
_track_env = os.getenv("ELEVATOR_TRACK_CLASSES", "").strip()
if _track_env:
    TRACK_CLASS_NAMES = {n.strip().lower() for n in _track_env.split(",") if n.strip()}
elif any(n.lower() == "pallet" for n in MODEL_NAMES.values()):
    TRACK_CLASS_NAMES = {"pallet"}
else:
    TRACK_CLASS_NAMES = {n.lower() for n in MODEL_NAMES.values() if "label" not in n.lower()}
print(f"[INFO] Model classes: {MODEL_NAMES}")
print(f"[INFO] Tracked classes: {sorted(TRACK_CLASS_NAMES)}")

# Box counting needs a "Box" class; the 640x640 class-id logic below is only
# valid for the model it was written for.
BOX_COUNTING = (any(n.lower() == "box" for n in MODEL_NAMES.values())
                and DBSCAN is not None
                and os.getenv("ELEVATOR_BOX_COUNT", "1") != "0")
if not BOX_COUNTING:
    print("[INFO] Box counting OFF (needs a 'Box' class and scikit-learn)")

# The region mask below was drawn for the production camera view; set
# ELEVATOR_MASK=0 when replaying footage from a different camera position.
USE_MASK = os.getenv("ELEVATOR_MASK", "1") != "0"

# Inference size / confidence for the tracking detector. Unset = Ultralytics
# defaults (640, 0.25), as before. A wide frame (e.g. 2560x720) shrunk to 640
# makes loads tiny; ELEVATOR_IMGSZ=1600 restores the detail.
DETECT_KWARGS = {"verbose": False}
if os.getenv("ELEVATOR_IMGSZ"):
    DETECT_KWARGS["imgsz"] = int(os.getenv("ELEVATOR_IMGSZ"))
if os.getenv("ELEVATOR_CONF"):
    DETECT_KWARGS["conf"] = float(os.getenv("ELEVATOR_CONF"))
print(f"[INFO] Detector settings: {DETECT_KWARGS}")
SHOW_WINDOW = os.getenv("ELEVATOR_SHOW", "1") != "0"
OUTPUT_VIDEO = os.getenv("ELEVATOR_OUTPUT")  # optional annotated video path
MAX_SECONDS = float(os.getenv("ELEVATOR_MAX_SECONDS", "0"))  # replay: stop after N seconds of video (0 = whole file)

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

if not ret:
    raise ValueError("Could not read video file")

VIDEO_HEIGHT, VIDEO_WIDTH = frame.shape[:2]
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

print(f"[INFO] Video resolution: {VIDEO_WIDTH}x{VIDEO_HEIGHT}")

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

# Video writer setup
fps = cap.get(cv2.CAP_PROP_FPS) or 30
# output_video_path = "InOut/output_videos/output_line_direction.avi"
# Camera_outputs, Yolo_outputs = get_filename()

# # os.makedirs("InOut/output_videos", exist_ok=True)

#  # Use MJPG codec for better compatibility
# fourcc = cv2.VideoWriter_fourcc(*'MJPG')
# out = cv2.VideoWriter(Camera_outputs, fourcc, fps, (VIDEO_WIDTH, VIDEO_HEIGHT))

# # Check if video writer opened successfully
# if not out.isOpened():
#     print("[WARNING] MJPG codec failed, trying XVID...")
#     fourcc = cv2.VideoWriter_fourcc(*'XVID')
#     out = cv2.VideoWriter(Camera_outputs, fourcc, fps, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
# if not out.isOpened():
#     print("[ERROR] Could not create video writer!")
#     print("Will process without saving video")
#     save_video = False
# else:
#     save_video = True
#     print(f"[INFO] Video will be saved to: {Camera_outputs}")
# --- REQUIRED: without these two lines a NameError is raised below ---
save_video = False
out = None
if OUTPUT_VIDEO:
    os.makedirs(os.path.dirname(OUTPUT_VIDEO) or ".", exist_ok=True)
    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                          (VIDEO_WIDTH, VIDEO_HEIGHT))
    save_video = out.isOpened()
print(f"[INFO] Annotated video: {OUTPUT_VIDEO if save_video else 'not saved'}")
# Track timeouts use the stream's own time. Live camera: wall clock, as
# before. Recording: video time (frame / fps), so the result does not depend
# on how fast this machine decodes or how fast the window plays.
REPLAY = bool(os.getenv("ELEVATOR_VIDEO"))
_video_clock = [0.0]

def clock():
    return _video_clock[0] if REPLAY else time.time()

class PalletTracker:
    """Track individual pallet crossing lines"""
    def __init__(self, pallet_id, center_x, center_y, system_type="right"):
        self.id = pallet_id
        self.positions = []
        self.crossed_lines = set()
        self.cross_sequence = []
        self.last_position = (center_x, center_y)
        self.first_seen = clock()
        self.last_seen = clock()
        self.direction = None
        self.counted = False
        self.system_type = system_type  # "right" or "left"
        self.class_votes = Counter()    # detected class per frame

    @property
    def class_name(self):
        """Most frequent class seen for this track (robust to one-frame flips)."""
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "unknown"

    def update_position(self, center_x, center_y, class_name=None):
        if class_name:
            self.class_votes[class_name] += 1
        self.positions.append((center_x, center_y))
        self.last_position = (center_x, center_y)
        self.last_seen = clock()
        if len(self.positions) > 30:
            self.positions.pop(0)
    
    def check_line_crossing(self, line, line_idx):
        """Check if pallet crossed the lines for its system."""
        
        # Determine which lines belong to which system
        line_order = line["order"]
        
        # Right system uses lines 1 and 2
        if self.system_type == "right" and line_order not in [1, 2]:
            return False
        
        # Left system uses lines 3 and 4
        if self.system_type == "left" and line_order not in [3, 4]:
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
            
            # Store the line order in sequence
            self.cross_sequence.append(line_order)
            
            system_name = "RIGHT" if self.system_type == "right" else "LEFT"

            print(f"[TRACK {system_name}] Pallet {self.id} crossed LINE {line_order} "
                f"(Sequence: {self.cross_sequence})")

            # Keep only the last two crossings
            if len(self.cross_sequence) > 2:
                self.cross_sequence = self.cross_sequence[-2:]

            # Check if we have exactly 2 crossings
            if len(self.cross_sequence) == 2 and not self.counted:
                
                # Right system: check for 1->2 (INPUT) or 2->1 (OUTPUT)
                if self.system_type == "right":
                    if self.cross_sequence == [1, 2]:
                        self.direction = "INPUT"
                        self.counted = True
                        print(f"[COUNT RIGHT] t={clock():.1f}s Pallet {self.id} -> INPUT (1 -> 2)")
                        return "INPUT"
                    elif self.cross_sequence == [2, 1]:
                        self.direction = "OUTPUT"
                        self.counted = True
                        print(f"[COUNT RIGHT] t={clock():.1f}s Pallet {self.id} -> OUTPUT (2 -> 1)")
                        return "OUTPUT"
                    else:
                        self.cross_sequence = []
                
                # Left system: check for 3->4 (INPUT) or 4->3 (OUTPUT)
                elif self.system_type == "left":
                    if self.cross_sequence == [3, 4]:
                        self.direction = "INPUT"
                        self.counted = True
                        print(f"[COUNT LEFT] t={clock():.1f}s Pallet {self.id} -> INPUT (3 -> 4)")
                        return "INPUT"
                    elif self.cross_sequence == [4, 3]:
                        self.direction = "OUTPUT"
                        self.counted = True
                        print(f"[COUNT LEFT] t={clock():.1f}s Pallet {self.id} -> OUTPUT (4 -> 3)")
                        return "OUTPUT"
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
    (index, line) pairs ordered by where the latest movement step meets
    each line. When one step crosses two close lines (fast forklift, low
    fps), the sequence must follow the direction of travel, not the order
    of the lines in the file; otherwise every double crossing reads [1, 2].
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
                    cv2.circle(frame, (center_x, center_y), 4, (0, 255, 0), -1)
    
    return pallets

# Initialize tracking for both systems
pallet_trackers_right = {}
pallet_trackers_left = {}
next_pallet_id_right = 0
next_pallet_id_left = 0
tracking_timeout = 1.0
# Max centre jump (px) between frames that still counts as the same load.
# 100 suits the live stream; time-lapse or low-fps footage needs more.
MATCH_DISTANCE = float(os.getenv("ELEVATOR_MATCH_DIST", "100"))

# Statistics for both systems
stats_right = {"input": 0, "output": 0}
stats_left = {"input": 0, "output": 0}
# Same counts broken down by detected class: {(side, class): {"input", "output"}}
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
    cv2.putText(debug_frame, f"LINE {order}", (mid_x-30, mid_y-10), font, 0.6, color, 2)

print("[INFO] Starting pallet direction tracking...")
print("[INFO] RIGHT System: Lines 1 -> 2 = INPUT, 2 -> 1 = OUTPUT")
print("[INFO] LEFT System: Lines 3 -> 4 = INPUT, 4 -> 3 = OUTPUT")
print("[INFO] Press 'q' to quit, 'r' to reset counters")

# Main loop
frame_count = 0
total_boxes_counted = 0
total_pallet_count = 0

relative_polygon = np.array([
    [0.266, 0.000],
    [0.326, 1.000],
    [0.938, 1.000],
    [0.902, 0.924],
    [0.953, 0.465],
    [0.764, 0.222],
    [0.678, 0.160],
    [0.553, 0.063],
    [0.555, 0.000]
], dtype=np.float32)
frame_numer = 0
Skip_frame = 5
while (1):
    
    ret, frame = cap.read()
    if not ret or frame is None:
        break

    image_original = frame.copy()
    pending_scan_events = []
    
    height, width = frame.shape[:2]

    # Convert normalized coordinates to pixel coordinates
    polygon = np.round(relative_polygon * np.array([width, height])).astype(np.int32)

    if USE_MASK:
        # Create mask
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [polygon], 255)

        # Apply mask
        frame = cv2.bitwise_and(frame, frame, mask=mask)
    
    if not ret:
        break
    
    frame_count += 1
    if REPLAY:
        _video_clock[0] = frame_count / fps
        if MAX_SECONDS and frame_count / fps > MAX_SECONDS:
            print(f"[INFO] Reached ELEVATOR_MAX_SECONDS={MAX_SECONDS:g}")
            break
    current_time = clock()
    
    # Detect pallets for tracking
    detected_pallets = detect_pallets(frame)
    
    # Update existing trackers for RIGHT system
    matched_ids_right = set()
    for pallet in detected_pallets:
        center = pallet['center']
        best_match = None
        best_distance = MATCH_DISTANCE
        
        for tid, tracker in pallet_trackers_right.items():
            if tid in matched_ids_right:
                continue
            last_x, last_y = tracker.last_position
            distance = np.sqrt((center[0] - last_x)**2 + (center[1] - last_y)**2)
            if distance < best_distance:
                best_distance = distance
                best_match = tid
        
        if best_match is not None:
            matched_ids_right.add(best_match)
            pallet_trackers_right[best_match].update_position(center[0], center[1], pallet['class_name'])
        else:
            tracker = PalletTracker(next_pallet_id_right, center[0], center[1], "right")
            tracker.class_votes[pallet['class_name']] += 1
            pallet_trackers_right[next_pallet_id_right] = tracker
            next_pallet_id_right += 1
    
    # Update existing trackers for LEFT system
    matched_ids_left = set()
    for pallet in detected_pallets:
        center = pallet['center']
        best_match = None
        best_distance = MATCH_DISTANCE
        
        for tid, tracker in pallet_trackers_left.items():
            if tid in matched_ids_left:
                continue
            last_x, last_y = tracker.last_position
            distance = np.sqrt((center[0] - last_x)**2 + (center[1] - last_y)**2)
            if distance < best_distance:
                best_distance = distance
                best_match = tid
        
        if best_match is not None:
            matched_ids_left.add(best_match)
            pallet_trackers_left[best_match].update_position(center[0], center[1], pallet['class_name'])
        else:
            tracker = PalletTracker(next_pallet_id_left, center[0], center[1], "left")
            tracker.class_votes[pallet['class_name']] += 1
            pallet_trackers_left[next_pallet_id_left] = tracker
            next_pallet_id_left += 1
    
    # Remove old trackers for RIGHT system
    for tid in list(pallet_trackers_right.keys()):
        if current_time - pallet_trackers_right[tid].last_seen > tracking_timeout:
            del pallet_trackers_right[tid]
    
    # Remove old trackers for LEFT system
    for tid in list(pallet_trackers_left.keys()):
        if current_time - pallet_trackers_left[tid].last_seen > tracking_timeout:
            del pallet_trackers_left[tid]
    
    # Check line crossings for RIGHT system
    for tid, tracker in pallet_trackers_right.items():
        for idx, line in lines_in_crossing_order(tracker, lines_pixel):
            result = tracker.check_line_crossing(line, idx)
            if result == "INPUT":
                stats_right["input"] += 1
                class_stats[("right", tracker.class_name)]["input"] += 1
                pending_scan_events.append(("inbound", "right", tid, tracker.class_name))
            elif result == "OUTPUT":
                stats_right["output"] += 1
                class_stats[("right", tracker.class_name)]["output"] += 1
                pending_scan_events.append(("outbound", "right", tid, tracker.class_name))
    
    # Check line crossings for LEFT system
    for tid, tracker in pallet_trackers_left.items():
        for idx, line in lines_in_crossing_order(tracker, lines_pixel):
            result = tracker.check_line_crossing(line, idx)
            if result == "INPUT":
                stats_left["input"] += 1
                class_stats[("left", tracker.class_name)]["input"] += 1
                pending_scan_events.append(("inbound", "left", tid, tracker.class_name))
            elif result == "OUTPUT":
                stats_left["output"] += 1
                class_stats[("left", tracker.class_name)]["output"] += 1
                pending_scan_events.append(("outbound", "left", tid, tracker.class_name))
    # Unmasked, un-annotated copy for the box-count detector below.
    clean_frame = image_original.copy()
    frame = image_original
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
        #cv2.putText(frame, f"LINE {order}", (mid_x-30, mid_y-10), font, 0.6, color, 2)
    
    # Draw tracker information for RIGHT system
    for tid, tracker in list(pallet_trackers_right.items()):
        if tracker.positions:
            last_pos = tracker.positions[-1]
            
            #cv2.putText(frame, f"R-{tid}", (last_pos[0]-20, last_pos[1]-10), font, 0.8, (255, 255, 0), 2)
            cv2.circle(frame, last_pos, 10, color, 2)
            if tracker.cross_sequence:
                seq_text = f"[{','.join(map(str, tracker.cross_sequence))}]"
                cv2.putText(frame, seq_text, (last_pos[0]-30, last_pos[1]-25), font, 0.4, (0, 255, 255), 1)
    
    # Draw tracker information for LEFT system
    for tid, tracker in list(pallet_trackers_left.items()):
        if tracker.positions:
            last_pos = tracker.positions[-1]
            
            cv2.putText(frame, f"L-{tid}", (last_pos[0]-20, last_pos[1]-10), font, 1, (0, 255, 255), 2)
            
            if tracker.cross_sequence:
                seq_text = f"[{','.join(map(str, tracker.cross_sequence))}]"
                cv2.putText(frame, seq_text, (last_pos[0]-30, last_pos[1]-25), font, 0.4, (0, 255, 255), 1)
    
    # Draw statistics for RIGHT system (Left side of display)
    # Panel layout was designed for a high-resolution stream; scale it down
    # so it stays in the bottom-left corner of smaller video.
    S = min(1.0, VIDEO_HEIGHT / 2160)
    def P(x, y_from_bottom):
        return int(x * S), VIDEO_HEIGHT - int(y_from_bottom * S)
    fs, th = 2 * S, max(1, int(3 * S))

    cv2.rectangle(frame, P(0, 600), P(550, 10), (255, 255, 255), -1)
    cv2.line(frame, P(550, 600), P(550, 0), (0, 0, 0), 2)
    cv2.putText(frame, "  RIGHT Elev", P(10, 520), font, fs, (255, 0, 0), th + 1)
    cv2.putText(frame, f"INPUT : {stats_right['input']}", P(10, 420), font, fs, (0, 0, 0), th)
    cv2.putText(frame, f"OUTPUT: {stats_right['output']}", P(10, 320), font, fs, (0, 0, 0), th)
    cv2.putText(frame, f"NET   : {stats_right['input'] - stats_right['output']}", P(10, 220), font, fs, (0, 0, 0), th)
    cv2.putText(frame, f"ACTIVE: {len(pallet_trackers_right)}", P(10, 120), font, fs, (0, 0, 0), th)

    # Draw statistics for LEFT system (Right side of display)
    cv2.rectangle(frame, P(560, 600), P(1110, 10), (255, 255, 255), -1)
    cv2.putText(frame, "  LEFT Elev", P(570, 520), font, fs, (0, 255, 0), th + 1)
    cv2.putText(frame, f"INPUT : {stats_left['input']}", P(570, 420), font, fs, (0, 0, 0), th)
    cv2.putText(frame, f"OUTPUT: {stats_left['output']}", P(570, 320), font, fs, (0, 0, 0), th)
    cv2.putText(frame, f"NET   : {stats_left['input'] - stats_left['output']}", P(570, 220), font, fs, (0, 0, 0), th)
    cv2.putText(frame, f"ACTIVE: {len(pallet_trackers_left)}", P(570, 120), font, fs, (0, 0, 0), th)

    cv2.line(frame, P(0, 500), P(1110, 500), (0, 0, 0), 3)

    # Per-class counts, one line each, above the panel
    for row, ((side, cname), counts) in enumerate(sorted(class_stats.items())):
        draw_text_with_background(
            frame, f"{side.upper()} {cname}: IN {counts['input']} / OUT {counts['output']}",
            P(10, 640 + 70 * row), font_scale=max(0.5, 1.2 * S))

    # Class name next to each tracked load
    for trk in list(pallet_trackers_right.values()):
        if trk.positions:
            x_, y_ = trk.positions[-1]
            cv2.putText(frame, trk.class_name, (x_ + 12, y_ + 5), font, max(0.5, S), (255, 255, 0), 2)
    #cv2.putText(frame, f"PALLETS: {total_pallet_count}", (10, VIDEO_HEIGHT-20), font, 2, (0, 0, 0), 3)
    #cv2.putText(frame, f"BOXES  : {total_boxes_counted}", (570, VIDEO_HEIGHT-20), font, 2, (0, 0, 0), 3)

    #----------------- Box counting ----------------
    # Create a copy of the frame for box counting (resized for YOLO)
    if BOX_COUNTING:
        image_for_yolo = cv2.resize(clean_frame, (640, 640))
        results_yolo = model(image_for_yolo, verbose=False)[0]
        detections = results_yolo.boxes
    else:
        detections = []

    boxes = []
    pallets_yolo = []

    for box in detections:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls_id == BOX_CLASS_ID:
            boxes.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))
        elif cls_id in PALLET_CLASS_IDS:
            pallets_yolo.append((x1, y1, x2, y2))

    if len(pallets_yolo) == 0:
        pallets_yolo = [(0, 0, 2048, 2048)]

    filtered_pallets = non_max_suppression(pallets_yolo, iou_threshold=0.5)

    Pallet_num = 0
    frame_pallet_quantities = []
    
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
        frame_pallet_quantities.append(calculated_total)
    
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
    
        Pallet_num += 1
        
        total_boxes_counted += calculated_total
    
    total_pallet_count = Pallet_num

    # ---------------- FastAPI reporting ----------------
    # Direction is finalized earlier in this frame. Send only after the
    # existing box-counting logic has produced its result.
    if pending_scan_events:
        if len(frame_pallet_quantities) == 1:
            event_quantity = frame_pallet_quantities[0]
            for source_scan_type, elevator_side, tracker_id, item_class in pending_scan_events:
                report_result = reporter.send_success(
                    source_scan_type=source_scan_type,
                    raw_item_name=item_class or Pallet_lable,
                    quantity=event_quantity,
                    confidence=Confidence,
                    frame=frame,
                )
                print(
                    f"[REPORT {elevator_side.upper()}-{tracker_id}] "
                    f"success={report_result['success']}"
                )
        else:
            if not BOX_COUNTING:
                failure_reason = "box_counting_disabled"
            elif not frame_pallet_quantities:
                failure_reason = "box_count_failed"
            else:
                failure_reason = "multiple_pallet_counts_ambiguous"
            for source_scan_type, elevator_side, tracker_id, item_class in pending_scan_events:
                report_result = reporter.send_unknown(
                    source_scan_type=source_scan_type,
                    raw_item_name=item_class or Pallet_lable,
                    frame=frame,
                    failure_reason=failure_reason,
                )
                print(
                    f"[REPORT {elevator_side.upper()}-{tracker_id}] "
                    f"unknown success={report_result['success']} "
                    f"reason={failure_reason}"
                )
    
    # Add timestamp
    timestamp_ = datetime.now().strftime("%I:%M:%S %p")
    cv2.rectangle(frame, (VIDEO_WIDTH-int(860*S), 0), (VIDEO_WIDTH, int(100*S)), (100, 100, 100), -1)
    cv2.putText(frame, f"Time:{timestamp_}", (VIDEO_WIDTH-int(850*S), int(80*S)), cv2.FONT_HERSHEY_SIMPLEX, 3*S, (255, 255, 255), max(1, int(5*S)))

    if save_video:
        out.write(frame)

    # Display frame
    if SHOW_WINDOW:
        # Keep the aspect ratio (a 2560x720 frame squeezed into 1080x720 is unreadable)
        disp_scale = min(1600 / VIDEO_WIDTH, 900 / VIDEO_HEIGHT, 1.0)
        frame_display = cv2.resize(frame, (int(VIDEO_WIDTH * disp_scale), int(VIDEO_HEIGHT * disp_scale)))
        cv2.imshow("Pallet Direction Tracking (Left Elev)", frame_display)
    
    #  #Write frame to video
    # if save_video and out is not None and out.isOpened():
    #     try:
    #         if (frame_numer%Skip_frame==0): out.write(frame)
    #     except Exception as e:
    #         print(f"[WARNING] Failed to write frame {frame_count}: {e}")
    #         if frame_count % 100 == 0:
    #             print(f"[INFO] Reinitializing video writer at frame {frame_count}")
    #             out.release()
    #             fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    #             out = cv2.VideoWriter(output_video_path, fourcc, fps, (VIDEO_WIDTH, VIDEO_HEIGHT))
    #             if out.isOpened():
    #                 print("[INFO] Video writer reinitialized successfully")
    #             else:
    #                 print("[ERROR] Failed to reinitialize video writer")
    #                 save_video = False
    
    # Live camera: don't wait. Recording: play at its own fps so it can be watched.
    wait_ms = max(1, int(1000 / fps)) if (os.getenv("ELEVATOR_VIDEO") and SHOW_WINDOW) else 1
    key = cv2.waitKey(wait_ms) & 0xFF
    if key == ord(' '):            # space = pause / resume (q still quits)
        key = 0
        while key not in (ord(' '), ord('q')):
            key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        stats_right = {"input": 0, "output": 0}
        stats_left = {"input": 0, "output": 0}
        pallet_trackers_right.clear()
        pallet_trackers_left.clear()
        print("[INFO] Counters reset")
    frame_numer+=1
# Final summary
print("\n" + "="*60)
print("FINAL DIRECTION COUNT SUMMARY")
print("="*60)
print("\nRIGHT SYSTEM (Lines 1 & 2):")
print(f"  INPUT Pallets  (1 -> 2):  {stats_right['input']}")
print(f"  OUTPUT Pallets (2 -> 1):  {stats_right['output']}")
print(f"  Net Flow: {stats_right['input'] - stats_right['output']}")
print("\nLEFT SYSTEM (Lines 3 & 4):")
print(f"  INPUT Pallets  (3 -> 4):  {stats_left['input']}")
print(f"  OUTPUT Pallets (4 -> 3):  {stats_left['output']}")
print(f"  Net Flow: {stats_left['input'] - stats_left['output']}")
if class_stats:
    print("\nBY CLASS:")
    for (side, cname), counts in sorted(class_stats.items()):
        print(f"  {side.upper():5s} {cname:15s} INPUT {counts['input']:3d}  OUTPUT {counts['output']:3d}")
print("="*60)
print(f"\nBOX COUNTING SUMMARY:")
print(f"Total Pallets detected: {total_pallet_count}")
print(f"Total Boxes counted: {total_boxes_counted}")
if total_pallet_count > 0:
    print(f"Average boxes per pallet: {total_boxes_counted / total_pallet_count:.1f}")
print("="*60)

reporter.close()
cap.release()
if out is not None:
    out.release()
cv2.destroyAllWindows()

# print(f"\n[INFO] Output video saved to: {Camera_outputs}")

