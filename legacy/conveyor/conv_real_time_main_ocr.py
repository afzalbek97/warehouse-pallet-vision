"""
Warehouse CCTV - Split Pallet IN/OUT + OCR

MAIN CAMERA:
    Used ONLY for pallet direction / IN-OUT management.
    Input:
        Prediction_outputs/New_nvr/ch0/Camera_ch0_2026-08-13.avi
    RTSP alternative:
        <camera stream URL from .env>

OCR CAMERA:
    Used ONLY for OCR.
    Input:
        Prediction_outputs/New_nvr/ocr/Camera_ocr_2026-08-18_4.avi
    RTSP alternatives:
        <camera stream URL from .env>
        <camera stream URL from .env>

Important:
- No box counting is performed on the pallet IN/OUT camera.
- No OCR is performed on the pallet IN/OUT camera.
- OCR is performed only on the auxiliary OCR stream.
- Pallet direction is determined only from Line 1 and Line 2:
      1 -> 2 = INPUT
      2 -> 1 = OUTPUT
"""

from collections import defaultdict
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pipeline"))  # shared camera_config
from camera_config import camera_url
from ultralytics import YOLO
import numpy as np
import torch
import time
import json
import cv2
import os
import easyocr
from PIL import Image, ImageDraw, ImageFont
from datetime import datetime
from integrations.fastapi_reporter import FastApiReporter
import threading
from queue import Queue, Empty, Full
import sys


# ============================================================
# CONFIGURATION
# ============================================================

# YOLO model used for pallet detection on the main camera and
# box detection on the OCR camera.
YOLO_MODEL_PATH = "models/Pallet_count_coco_carton_mod_13_July_2026.engine"

JSON_FILE_PATH = "Annotated_slots/Demo_day_14_july.json"

# ---------------- MAIN CAMERA: PALLET IN/OUT ONLY ----------------
MAIN_VIDEO_PATH = (
    "Prediction_outputs/New_nvr/ch0/Camera_ch0_2026-08-13.avi"
)
MAIN_RTSP_URL = camera_url("INOUT")

# ---------------- AUXILIARY CAMERA: OCR ONLY --------------------
AUXILIARY_VIDEO_PATHS = [
    "Prediction_outputs/New_nvr/ocr/Camera_ocr_2026-08-18_4.avi",
]

AUXILIARY_RTSP_URLS = [
    camera_url("OCR")
]

# Set True if you want to use RTSP instead of the AVI files.
USE_MAIN_RTSP = False
USE_AUXILIARY_RTSP = False

# Output folders
MAIN_OUTPUT_DIR = "Prediction_outputs/New_nvr/ch0"
OCR_OUTPUT_DIR = "Prediction_outputs/New_nvr/ocr"

# FastAPI
FASTAPI_ENABLED = True
FASTAPI_URL = (
    "http://127.0.0.1:8000"
    "/api/scan"
)
DEVICE_ID = "DEVICE-01"
CAMERA_ID = "CAM-01"
LOC_ID = "LOC-01"
HOST_SHARED_DIR = "outputs/shared_images"
CONTAINER_SHARED_DIR = "/shared_images"

PALLET_LABEL = "Dummy"
PALLET_CONFIDENCE = 0.95

# OCR
MIN_OCR_CONFIDENCE = 0.25
OCR_ROI_PADDING = 0.10
OCR_SCALE = 2.0
OCR_EVERY_N_FRAMES = 45

# Main-camera tracking
TRACKING_MATCH_DISTANCE = 100
TRACKING_TIMEOUT_SECONDS = 1.0

# Frame processing intervals
MAIN_PROCESS_EVERY_N_FRAMES = 2  # Process main camera every 2 frames

# Threading control
STOP_THREADS = False

# Display settings
DISPLAY_WIDTH = 1920
DISPLAY_HEIGHT = 1080
# For 4K displays, uncomment these lines and comment the above:
# DISPLAY_WIDTH = 3840
# DISPLAY_HEIGHT = 2160


# ============================================================
# FASTAPI
# ============================================================

fastapi_reporter = None

if FASTAPI_ENABLED:
    fastapi_reporter = FastApiReporter(
        api_url=FASTAPI_URL,
        device_id=DEVICE_ID,
        camera_id=CAMERA_ID,
        loc_id=LOC_ID,
        host_shared_dir=HOST_SHARED_DIR,
        container_shared_dir=CONTAINER_SHARED_DIR,
        auxiliary_rtsp_urls=AUXILIARY_VIDEO_PATHS,
    )


# ============================================================
# HELPERS
# ============================================================

def get_date_output_paths(directory, camera_prefix, prediction_prefix):
    """Create non-conflicting output names."""
    os.makedirs(directory, exist_ok=True)

    current_date = datetime.now().strftime("%Y-%m-%d")
    camera_path = os.path.join(
        directory, f"{camera_prefix}_{current_date}.avi"
    )
    prediction_path = os.path.join(
        directory, f"{prediction_prefix}_{current_date}.avi"
    )

    counter = 1
    while os.path.exists(camera_path) or os.path.exists(prediction_path):
        camera_path = os.path.join(
            directory, f"{camera_prefix}_{current_date}_{counter}.avi"
        )
        prediction_path = os.path.join(
            directory, f"{prediction_prefix}_{current_date}_{counter}.avi"
        )
        counter += 1

    return camera_path, prediction_path


def open_capture(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video source: {path}")
    return cap


def iou(box1, box2):
    x1, y1, x2, y2 = box1
    xx1, yy1, xx2, yy2 = box2

    xi1 = max(x1, xx1)
    yi1 = max(y1, yy1)
    xi2 = min(x2, xx2)
    yi2 = min(y2, yy2)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    box1_area = max(0, x2 - x1) * max(0, y2 - y1)
    box2_area = max(0, xx2 - xx1) * max(0, yy2 - yy1)

    union = box1_area + box2_area - inter_area
    return inter_area / union if union > 0 else 0.0


def non_max_suppression(bboxes, iou_threshold=0.5):
    if not bboxes:
        return []

    bboxes = np.array(bboxes, dtype=float)
    keep = []

    while len(bboxes) > 0:
        current = bboxes[0]
        keep.append(current)

        rest = bboxes[1:]
        new_rest = [
            box for box in rest
            if iou(current.tolist(), box.tolist()) <= iou_threshold
        ]

        bboxes = np.array(new_rest)

    return [b.astype(int) for b in keep]


# ============================================================
# FONT / OCR DRAWING
# ============================================================

FONT_CACHE = {}

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    r"C:\Windows\Fonts\malgun.ttf",
]

OCR_FONT = next(
    (font for font in FONT_CANDIDATES if os.path.exists(font)),
    None,
)

if OCR_FONT is None:
    raise FileNotFoundError(
        "No suitable font found for OCR text rendering."
    )


def get_font(font_size):
    if font_size not in FONT_CACHE:
        FONT_CACHE[font_size] = ImageFont.truetype(
            OCR_FONT, font_size
        )
    return FONT_CACHE[font_size]


def draw_pil_texts_with_background(
    image,
    items,
    font_size=24,
    text_color=(0, 0, 255),
    bg_color=(255, 255, 255),
    padding=5,
):
    """
    Draw several (text, (x, y)) labels with ONE BGR<->PIL conversion.

    Converting a full 4K frame per label made drawing slower than OCR.
    """
    if not items:
        return

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)

    draw = ImageDraw.Draw(pil_image)
    font = get_font(font_size)

    pil_text_color = (
        text_color[2],
        text_color[1],
        text_color[0],
    )

    for text, (x, y) in items:
        bbox = draw.textbbox((x, y), text, font=font)

        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        draw.rectangle(
            (
                x - padding,
                y - padding,
                x + text_width + padding,
                y + text_height + padding,
            ),
            fill=bg_color,
        )

        draw.text(
            (x, y),
            text,
            font=font,
            fill=pil_text_color,
        )

    image[:] = cv2.cvtColor(
        np.array(pil_image),
        cv2.COLOR_RGB2BGR,
    )


def draw_pil_text_with_background(
    image,
    text,
    pos,
    font_size=24,
    text_color=(0, 0, 255),
    bg_color=(255, 255, 255),
    padding=5,
):
    draw_pil_texts_with_background(
        image, [(text, pos)], font_size, text_color, bg_color, padding,
    )


def put_latest(frame_queue, item):
    """Never block a worker on the display: drop the oldest frame instead."""
    try:
        frame_queue.put_nowait(item)
    except Full:
        try:
            frame_queue.get_nowait()
        except Empty:
            pass
        try:
            frame_queue.put_nowait(item)
        except Full:
            pass


def draw_text_with_background(
    image,
    text,
    pos,
    font=cv2.FONT_HERSHEY_DUPLEX,
    font_scale=0.7,
    text_color=(0, 0, 255),
    bg_color=(255, 255, 255),
    thickness=1,
    padding=5,
):
    (text_width, text_height), _ = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness,
    )

    x, y = pos

    cv2.rectangle(
        image,
        (x - padding, y - text_height - padding),
        (x + text_width + padding, y + padding),
        bg_color,
        -1,
    )

    cv2.putText(
        image,
        text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


# ============================================================
# PALLET DIRECTION
# ============================================================

def line_intersection(
    p1_x, p1_y,
    p2_x, p2_y,
    p3_x, p3_y,
    p4_x, p4_y,
):
    def orientation(px, py, qx, qy, rx, ry):
        val = (qy - py) * (rx - qx) - (qx - px) * (ry - qy)

        if val == 0:
            return 0

        return 1 if val > 0 else 2

    def on_segment(px, py, qx, qy, rx, ry):
        return (
            min(px, rx) <= qx <= max(px, rx)
            and min(py, ry) <= qy <= max(py, ry)
        )

    o1 = orientation(p1_x, p1_y, p2_x, p2_y, p3_x, p3_y)
    o2 = orientation(p1_x, p1_y, p2_x, p2_y, p4_x, p4_y)
    o3 = orientation(p3_x, p3_y, p4_x, p4_y, p1_x, p1_y)
    o4 = orientation(p3_x, p3_y, p4_x, p4_y, p2_x, p2_y)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(
        p1_x, p1_y, p3_x, p3_y, p2_x, p2_y
    ):
        return True

    if o2 == 0 and on_segment(
        p1_x, p1_y, p4_x, p4_y, p2_x, p2_y
    ):
        return True

    if o3 == 0 and on_segment(
        p3_x, p3_y, p1_x, p1_y, p4_x, p4_y
    ):
        return True

    if o4 == 0 and on_segment(
        p3_x, p3_y, p2_x, p2_y, p4_x, p4_y
    ):
        return True

    return False


class PalletTracker:
    """Track one pallet and detect only Line 1 / Line 2 crossing."""

    def __init__(self, pallet_id, center_x, center_y):
        self.id = pallet_id
        self.positions = [(center_x, center_y)]
        self.crossed_lines = set()
        self.cross_sequence = []
        self.last_position = (center_x, center_y)
        self.last_seen = time.time()
        self.direction = None
        self.counted = False

    def update_position(self, center_x, center_y):
        self.positions.append((center_x, center_y))
        self.last_position = (center_x, center_y)
        self.last_seen = time.time()

        if len(self.positions) > 30:
            self.positions.pop(0)

    def check_line_crossing(self, line, line_idx):
        # ONLY Line 1 and Line 2 are used for IN/OUT.
        if line["order"] not in (1, 2):
            return None

        if len(self.positions) < 2:
            return None

        prev_x, prev_y = self.positions[-2]
        curr_x, curr_y = self.positions[-1]

        (x1, y1), (x2, y2) = line["points"]

        crossed = line_intersection(
            prev_x, prev_y,
            curr_x, curr_y,
            x1, y1,
            x2, y2,
        )

        if not crossed or line_idx in self.crossed_lines:
            return None

        self.crossed_lines.add(line_idx)

        line_order = line["order"]
        self.cross_sequence.append(line_order)

        print(
            f"[TRACK] Pallet {self.id} crossed LINE {line_order} "
            f"(Sequence: {self.cross_sequence})"
        )

        if len(self.cross_sequence) > 2:
            self.cross_sequence = self.cross_sequence[-2:]

        if len(self.cross_sequence) == 2 and not self.counted:
            if self.cross_sequence == [1, 2]:
                self.direction = "INPUT"
                self.counted = True

                print(
                    f"[COUNT] Pallet {self.id} -> INPUT (1 -> 2)"
                )
                return "INPUT"

            if self.cross_sequence == [2, 1]:
                self.direction = "OUTPUT"
                self.counted = True

                print(
                    f"[COUNT] Pallet {self.id} -> OUTPUT (2 -> 1)"
                )
                return "OUTPUT"

        return None


def denormalize_points(points_norm, img_width, img_height):
    return [
        (
            int(norm_x * img_width),
            int(norm_y * img_height),
        )
        for norm_x, norm_y in points_norm
    ]


def load_direction_lines(video_width, video_height):
    with open(JSON_FILE_PATH, "r") as file:
        annotation_data = json.load(file)

    lines_data = annotation_data["lines"]
    lines = sorted(lines_data, key=lambda x: x["order"])

    lines_pixel = []

    for line in lines:
        points_pixel = denormalize_points(
            line["points_norm"],
            video_width,
            video_height,
        )

        lines_pixel.append(
            {
                "order": line["order"],
                "points": points_pixel,
                "crossed_pallets": set(),
            }
        )

    print(
        f"[INFO] Loaded {len(lines_pixel)} direction lines. "
        f"Only Line 1 and Line 2 are used for IN/OUT."
    )

    return lines_pixel


# ============================================================
# YOLO PALLET DETECTION - MAIN CAMERA ONLY
# ============================================================

def detect_pallets(frame, model):
    results = model(frame, verbose=False)
    pallets = []

    for result in results:
        if result.boxes is None:
            continue

        for box, cls in zip(
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.cls.cpu().numpy(),
        ):
            class_name = result.names[int(cls)]

            if class_name != "pallet":
                continue

            x1, y1, x2, y2 = map(int, box[:4])

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            pallets.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "center": (center_x, center_y),
                }
            )

    return pallets


# ============================================================
# OCR - AUXILIARY CAMERA ONLY
# ============================================================

def run_box_ocr(
    frame,
    filtered_boxes,
    scale_x,
    scale_y,
    reader,
):
    """Run OCR ONLY on YOLO-detected box ROIs from OCR camera."""

    ocr_results = []

    frame_h, frame_w = frame.shape[:2]

    for box_index, (bx1, by1, bx2, by2) in enumerate(
        filtered_boxes
    ):
        x1 = max(
            0,
            min(frame_w, int(bx1 * scale_x)),
        )
        y1 = max(
            0,
            min(frame_h, int(by1 * scale_y)),
        )
        x2 = max(
            0,
            min(frame_w, int(bx2 * scale_x)),
        )
        y2 = max(
            0,
            min(frame_h, int(by2 * scale_y)),
        )

        if x2 <= x1 or y2 <= y1:
            continue

        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = int(box_width * OCR_ROI_PADDING)
        pad_y = int(box_height * OCR_ROI_PADDING)

        roi_x1 = max(0, x1 - pad_x)
        roi_y1 = max(0, y1 - pad_y)
        roi_x2 = min(frame_w, x2 + pad_x)
        roi_y2 = min(frame_h, y2 + pad_y)

        box_roi = frame[
            roi_y1:roi_y2,
            roi_x1:roi_x2,
        ]

        if box_roi.size == 0:
            continue

        box_roi_upscaled = cv2.resize(
            box_roi,
            None,
            fx=OCR_SCALE,
            fy=OCR_SCALE,
            interpolation=cv2.INTER_CUBIC,
        )

        results = reader.readtext(
            box_roi_upscaled,
            detail=1,
            paragraph=False,
            text_threshold=0.4,
            low_text=0.3,
            link_threshold=0.3,
            mag_ratio=1.5,
        )

        for bbox, text, ocr_conf in results:
            if ocr_conf < MIN_OCR_CONFIDENCE:
                continue

            points = np.array(
                bbox,
                dtype=np.float32,
            )

            points /= OCR_SCALE

            points[:, 0] += roi_x1
            points[:, 1] += roi_y1

            points = points.astype(np.int32)

            ocr_results.append(
                {
                    "box_index": box_index,
                    "text": text,
                    "confidence": float(ocr_conf),
                    "points": points,
                }
            )

    return ocr_results


def draw_ocr_results(frame, ocr_results):
    labels = []

    for result in ocr_results:
        points = result["points"]
        text = result["text"]
        confidence = result["confidence"]

        cv2.polylines(
            frame,
            [points],
            isClosed=True,
            color=(0, 255, 0),
            thickness=2,
        )

        text_x = int(points[:, 0].min())
        text_y = int(points[:, 1].min())

        ocr_label = (
            f"{text} ({confidence * 100:.1f}%)"
        )

        labels.append(
            (
                ocr_label,
                (
                    text_x,
                    max(text_y - 30, 20),
                ),
            )
        )

    draw_pil_texts_with_background(
        frame,
        labels,
        font_size=24,
        text_color=(0, 0, 255),
        bg_color=(255, 255, 255),
        padding=4,
    )


def detect_boxes_for_ocr(frame, model):
    """
    Detect BOX objects on the auxiliary OCR camera.
    This function is used only by the OCR pipeline.
    """

    image_for_yolo = cv2.resize(
        frame,
        (640, 640),
    )

    result = model(
        image_for_yolo,
        verbose=False,
    )[0]

    boxes = []

    if result.boxes is None:
        return boxes

    class_names = result.names

    for box in result.boxes:
        cls_id = int(box.cls[0].item())

        class_name = class_names.get(
            cls_id,
            str(cls_id),
        )

        if class_name.lower() != "box":
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0],
        )

        boxes.append(
            (x1, y1, x2, y2)
        )

    return non_max_suppression(
        boxes,
        iou_threshold=0.3,
    )


# ============================================================
# VIDEO WRITER
# ============================================================

def create_writer(path, fps, width, height):
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(
        path,
        fourcc,
        fps,
        (width, height),
    )

    if writer.isOpened():
        return writer

    print(
        "[WARNING] MJPG writer failed. Trying XVID..."
    )

    fourcc = cv2.VideoWriter_fourcc(*"XVID")

    writer = cv2.VideoWriter(
        path,
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        return None

    return writer


# ============================================================
# FASTAPI EVENT
# ============================================================

def report_pallet_direction(direction, frame):
    """
    Report only pallet IN/OUT.

    No box quantity is calculated by this application.
    Therefore quantity is None.
    """

    if not FASTAPI_ENABLED or fastapi_reporter is None:
        return

    source_scan_type = (
        "inbound"
        if direction == "INPUT"
        else "outbound"
    )

    try:
        result = fastapi_reporter.send_success(
            source_scan_type=source_scan_type,
            raw_item_name=PALLET_LABEL,
            quantity=None,
            confidence=PALLET_CONFIDENCE,
            frame=frame,
        )

        print(
            f"[FASTAPI PALLET {direction}] "
            f"success={result.get('success')}"
        )

    except Exception as exc:
        print(
            f"[FASTAPI ERROR] "
            f"Could not report {direction}: {exc}"
        )


# ============================================================
# MAIN CAMERA LOOP (THREADED)
# ============================================================

def run_pallet_in_out(model, device, stop_event, frame_queue=None):
    """
    MAIN CAMERA:
    Pallet IN/OUT management ONLY.
    Process every MAIN_PROCESS_EVERY_N_FRAMES frames.
    Runs in a separate thread.
    """
    source = (
        MAIN_RTSP_URL
        if USE_MAIN_RTSP
        else MAIN_VIDEO_PATH
    )

    print(
        "\n============================================================"
    )
    print("[THREAD] MAIN CAMERA: PALLET IN/OUT ONLY")
    print(
        f"Source: {source}"
    )
    print(
        f"Processing every {MAIN_PROCESS_EVERY_N_FRAMES} frames"
    )
    print(
        "============================================================"
    )

    try:
        cap = open_capture(source)

        ret, frame = cap.read()

        if not ret:
            cap.release()
            print(f"[MAIN ERROR] Could not read main camera source: {source}")
            return

        video_height, video_width = frame.shape[:2]

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        fps = cap.get(cv2.CAP_PROP_FPS) or 30

        main_camera_output, _ = get_date_output_paths(
            MAIN_OUTPUT_DIR,
            "Processed_ch0",
            "Pred_ch0",
        )

        out = create_writer(
            main_camera_output,
            fps,
            video_width,
            video_height,
        )

        lines_pixel = load_direction_lines(
            video_width,
            video_height,
        )

        pallet_trackers = {}
        next_pallet_id = 0

        stats = {
            "input": 0,
            "output": 0,
        }

        frame_count = 0
        font = cv2.FONT_HERSHEY_SIMPLEX

        line_colors = {
            1: (255, 0, 0),
            2: (0, 255, 0),
            3: (0, 255, 255),
            4: (0, 0, 255),
        }

        print("[MAIN] Pallet tracking started.")

        while cap.isOpened() and not stop_event.is_set():
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1
            current_time = time.time()

            # Process detection only every MAIN_PROCESS_EVERY_N_FRAMES frames
            if frame_count % MAIN_PROCESS_EVERY_N_FRAMES == 0:
                detected_pallets = detect_pallets(
                    frame,
                    model,
                )

                matched_ids = set()

                # Match detections to existing pallet trackers.
                for pallet in detected_pallets:
                    center_x, center_y = pallet["center"]

                    best_match = None
                    best_distance = TRACKING_MATCH_DISTANCE

                    for tid, tracker in pallet_trackers.items():
                        if tid in matched_ids:
                            continue

                        last_x, last_y = tracker.last_position

                        distance = np.sqrt(
                            (center_x - last_x) ** 2
                            + (center_y - last_y) ** 2
                        )

                        if distance < best_distance:
                            best_distance = distance
                            best_match = tid

                    if best_match is not None:
                        matched_ids.add(best_match)

                        pallet_trackers[
                            best_match
                        ].update_position(
                            center_x,
                            center_y,
                        )

                    else:
                        pallet_trackers[
                            next_pallet_id
                        ] = PalletTracker(
                            next_pallet_id,
                            center_x,
                            center_y,
                        )

                        next_pallet_id += 1

                # Remove stale trackers.
                for tid in list(pallet_trackers.keys()):
                    if (
                        current_time
                        - pallet_trackers[tid].last_seen
                        > TRACKING_TIMEOUT_SECONDS
                    ):
                        del pallet_trackers[tid]

                # Check only Line 1 / Line 2.
                for tid, tracker in pallet_trackers.items():
                    for idx, line in enumerate(lines_pixel):
                        direction = tracker.check_line_crossing(
                            line,
                            idx,
                        )

                        if direction == "INPUT":
                            stats["input"] += 1

                            print(
                                f"[PALLET EVENT] "
                                f"ID={tid} INPUT"
                            )

                            report_pallet_direction(
                                "INPUT",
                                frame.copy(),
                            )

                        elif direction == "OUTPUT":
                            stats["output"] += 1

                            print(
                                f"[PALLET EVENT] "
                                f"ID={tid} OUTPUT"
                            )

                            report_pallet_direction(
                                "OUTPUT",
                                frame.copy(),
                            )

            # Draw direction lines (always display)
            for line in lines_pixel:
                p1, p2 = line["points"]
                order = line["order"]

                color = line_colors.get(
                    order,
                    (255, 255, 255),
                )

                cv2.line(
                    frame,
                    p1,
                    p2,
                    color,
                    3,
                )

                cv2.circle(
                    frame,
                    p1,
                    6,
                    color,
                    -1,
                )

                cv2.circle(
                    frame,
                    p2,
                    6,
                    color,
                    -1,
                )

                mid_x = (p1[0] + p2[0]) // 2
                mid_y = (p1[1] + p2[1]) // 2

                cv2.putText(
                    frame,
                    f"LINE {order}",
                    (mid_x - 30, mid_y - 10),
                    font,
                    0.6,
                    color,
                    2,
                )

            # Draw detected pallet boxes and tracker IDs (if processed this frame)
            if frame_count % MAIN_PROCESS_EVERY_N_FRAMES == 0:
                for pallet in detected_pallets:
                    x1, y1, x2, y2 = pallet["bbox"]

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2,
                    )

                for tid, tracker in pallet_trackers.items():
                    if not tracker.positions:
                        continue

                    x, y = tracker.positions[-1]

                    cv2.putText(
                        frame,
                        f"PALLET ID:{tid}",
                        (x - 50, y - 20),
                        font,
                        0.8,
                        (255, 255, 0),
                        2,
                    )

                    if tracker.cross_sequence:
                        seq_text = (
                            "["
                            + ",".join(
                                map(
                                    str,
                                    tracker.cross_sequence,
                                )
                            )
                            + "]"
                        )

                        cv2.putText(
                            frame,
                            seq_text,
                            (x - 30, y + 20),
                            font,
                            0.6,
                            (0, 255, 255),
                            2,
                        )

            # Display processing status
            processing_status = (
                "PROCESSING"
                if frame_count % MAIN_PROCESS_EVERY_N_FRAMES == 0
                else "SKIPPED"
            )
            
            cv2.putText(
                frame,
                f"[MAIN] Frame: {frame_count} | Status: {processing_status}",
                (10, 30),
                font,
                0.7,
                (0, 255, 255) if frame_count % MAIN_PROCESS_EVERY_N_FRAMES == 0 else (100, 100, 100),
                2,
            )

            # Pallet IN/OUT summary
            cv2.rectangle(
                frame,
                (0, video_height - 230),
                (600, video_height - 10),
                (255, 255, 255),
                -1,
            )

            cv2.putText(
                frame,
                f"INPUT : {stats['input']}",
                (10, video_height - 170),
                font,
                1.8,
                (0, 0, 0),
                4,
            )

            cv2.putText(
                frame,
                f"OUTPUT: {stats['output']}",
                (10, video_height - 110),
                font,
                1.8,
                (0, 0, 0),
                4,
            )

            cv2.putText(
                frame,
                f"NET   : {stats['input'] - stats['output']}",
                (10, video_height - 50),
                font,
                1.8,
                (0, 0, 0),
                4,
            )

            timestamp = datetime.now().strftime(
                "%I:%M:%S %p"
            )

            cv2.rectangle(
                frame,
                (video_width - 500, 0),
                (video_width, 70),
                (100, 100, 100),
                -1,
            )

            cv2.putText(
                frame,
                f"Time: {timestamp}",
                (video_width - 490, 50),
                font,
                1.2,
                (255, 255, 255),
                2,
            )

            if out is not None:
                out.write(frame)

            # Send frame to queue for display if needed
            if frame_queue is not None:
                put_latest(frame_queue, ("main", frame.copy()))

            # Show display (only if we're not using the queue system for display)
            if frame_queue is None:
                display = cv2.resize(
                    frame,
                    (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                )

                cv2.imshow(
                    "MAIN - Pallet IN/OUT ONLY",
                    display,
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    stop_event.set()
                    break

                if key == ord("r"):
                    stats = {
                        "input": 0,
                        "output": 0,
                    }

                    pallet_trackers.clear()

                    print(
                        "[INFO] Pallet counters reset."
                    )

        cap.release()

        if out is not None:
            out.release()

        print(
            "\n============================================================"
        )
        print("PALLET IN/OUT SUMMARY")
        print(
            "============================================================"
        )
        print(
            f"INPUT  (1 -> 2): {stats['input']}"
        )
        print(
            f"OUTPUT (2 -> 1): {stats['output']}"
        )
        print(
            f"NET: {stats['input'] - stats['output']}"
        )
        print(
            "============================================================"
        )

        print(
            f"[MAIN] Output saved to: {main_camera_output}"
        )

    except Exception as e:
        print(f"[MAIN ERROR] {e}")
        import traceback
        traceback.print_exc()


# ============================================================
# OCR CAMERA LOOP (THREADED)
# ============================================================

def run_ocr_only(model, reader, device, stop_event, frame_queue=None):
    """
    AUXILIARY CAMERA:
    OCR ONLY.
    OCR runs every OCR_EVERY_N_FRAMES frames.
    Runs in a separate thread.

    No pallet IN/OUT logic.
    No direction lines.
    No FastAPI pallet events.
    """
    sources = (
        AUXILIARY_RTSP_URLS
        if USE_AUXILIARY_RTSP
        else AUXILIARY_VIDEO_PATHS
    )

    print(
        "\n============================================================"
    )
    print("[THREAD] AUXILIARY CAMERA: OCR ONLY")
    print(
        f"OCR running every {OCR_EVERY_N_FRAMES} frames"
    )
    print(
        "============================================================"
    )

    for source_index, source in enumerate(sources):
        if stop_event.is_set():
            break

        print(
            f"[OCR] Source {source_index + 1}: {source}"
        )

        try:
            cap = open_capture(source)

            ret, frame = cap.read()

            if not ret:
                cap.release()
                print(
                    f"[OCR WARNING] Could not read: {source}"
                )
                continue

            video_height, video_width = frame.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            fps = cap.get(cv2.CAP_PROP_FPS) or 30

            current_date = datetime.now().strftime(
                "%Y-%m-%d"
            )

            output_path = os.path.join(
                OCR_OUTPUT_DIR,
                f"Processed_ocr_{current_date}_{source_index + 1}.avi",
            )

            os.makedirs(
                OCR_OUTPUT_DIR,
                exist_ok=True,
            )

            out = create_writer(
                output_path,
                fps,
                video_width,
                video_height,
            )

            last_ocr_results = []
            filtered_boxes = []

            scale_x = video_width / 640.0
            scale_y = video_height / 640.0

            frame_count = 0

            print(
                "[OCR] Started. "
                f"OCR every {OCR_EVERY_N_FRAMES} frames."
            )

            while cap.isOpened() and not stop_event.is_set():
                ret, frame = cap.read()

                if not ret:
                    break

                frame_count += 1

                # ------------------------------------------------
                # OCR CAMERA ONLY:
                # detect boxes -> OCR inside boxes
                # only on frames that are multiples of OCR_EVERY_N_FRAMES
                # ------------------------------------------------
                run_ocr = (
                    frame_count % OCR_EVERY_N_FRAMES == 0
                )

                if run_ocr:
                    filtered_boxes = detect_boxes_for_ocr(
                        frame,
                        model,
                    )

                    try:
                        if len(filtered_boxes) > 0:
                            last_ocr_results = run_box_ocr(
                                frame,
                                filtered_boxes,
                                scale_x,
                                scale_y,
                                reader,
                            )
                        else:
                            last_ocr_results = []

                        print(
                            f"[OCR] Frame {frame_count}: "
                            f"{len(last_ocr_results)} text results"
                        )

                    except Exception as exc:
                        print(
                            f"[OCR WARNING] {exc}"
                        )
                        last_ocr_results = []
                # On the other frames the boxes from the last OCR pass are
                # drawn again. Running YOLO here too (as before) made
                # OCR_EVERY_N_FRAMES throttle only EasyOCR, not the GPU.

                # Draw detected box regions (always display)
                for bx1, by1, bx2, by2 in filtered_boxes:
                    x1 = int(bx1 * scale_x)
                    y1 = int(by1 * scale_y)
                    x2 = int(bx2 * scale_x)
                    y2 = int(by2 * scale_y)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2,
                    )

                # Draw cached OCR results (only if OCR was run on this frame)
                if run_ocr and last_ocr_results:
                    draw_ocr_results(
                        frame,
                        last_ocr_results,
                    )
                elif not run_ocr and last_ocr_results:
                    # Draw cached results from previous OCR run
                    draw_ocr_results(
                        frame,
                        last_ocr_results,
                    )

                # Show OCR status
                status = (
                    "OCR: RUNNING"
                    if run_ocr
                    else (
                        "OCR: CACHED "
                        f"(every {OCR_EVERY_N_FRAMES} frames)"
                    )
                )

                draw_pil_text_with_background(
                    frame,
                    status,
                    (20, 30),
                    font_size=22,
                    text_color=(
                        (0, 150, 0)
                        if run_ocr
                        else (100, 100, 0)
                    ),
                    bg_color=(255, 255, 255),
                    padding=5,
                )

                # Add frame counter
                cv2.putText(
                    frame,
                    f"[OCR] Frame: {frame_count}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

                timestamp = datetime.now().strftime(
                    "%I:%M:%S %p"
                )

                cv2.putText(
                    frame,
                    f"Time: {timestamp}",
                    (20, video_height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )

                if out is not None:
                    out.write(frame)

                # Send frame to queue for display if needed
                if frame_queue is not None:
                    put_latest(frame_queue, ("ocr", frame.copy()))

                # Show display (only if we're not using the queue system for display)
                if frame_queue is None:
                    display = cv2.resize(
                        frame,
                        (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                    )

                    cv2.imshow(
                        f"OCR ONLY - Camera {source_index + 1}",
                        display,
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        stop_event.set()
                        break

            cap.release()

            if out is not None:
                out.release()

            print(
                f"[OCR] Output saved to: {output_path}"
            )

        except Exception as e:
            print(f"[OCR ERROR] {e}")
            import traceback
            traceback.print_exc()

    print(
        "[OCR] All auxiliary OCR sources completed."
    )


# ============================================================
# DISPLAY THREAD (OPTIONAL)
# ============================================================

def display_frames(frame_queue, stop_event):
    """Display frames from both cameras in separate windows."""
    main_window_name = "MAIN - Pallet IN/OUT ONLY"
    ocr_window_name = "OCR ONLY"
    
    # Create windows with larger default sizes
    cv2.namedWindow(main_window_name, cv2.WINDOW_NORMAL)
    cv2.namedWindow(ocr_window_name, cv2.WINDOW_NORMAL)
    
    # Set initial window size
    cv2.resizeWindow(main_window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    cv2.resizeWindow(ocr_window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
    
    main_frame = None
    ocr_frame = None
    
    print(f"[DISPLAY] Display size set to {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
    print("[DISPLAY] Press 'q' to quit, 'f' for fullscreen, 'n' for normal")
    
    while not stop_event.is_set():
        try:
            source, frame = frame_queue.get(timeout=0.1)
            
            if source == "main":
                main_frame = frame
            elif source == "ocr":
                ocr_frame = frame

        except Empty:
            pass
        
        # Display frames if available
        if main_frame is not None:
            # Maintain aspect ratio while fitting to display size
            h, w = main_frame.shape[:2]
            scale = min(DISPLAY_WIDTH / w, DISPLAY_HEIGHT / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            display = cv2.resize(main_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            cv2.imshow(main_window_name, display)
            
        if ocr_frame is not None:
            h, w = ocr_frame.shape[:2]
            scale = min(DISPLAY_WIDTH / w, DISPLAY_HEIGHT / h)
            new_w = int(w * scale)
            new_h = int(h * scale)
            display = cv2.resize(ocr_frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            cv2.imshow(ocr_window_name, display)
        
        # Check for key press
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            stop_event.set()
            break
        elif key == ord('f'):  # Press 'f' for fullscreen toggle
            cv2.setWindowProperty(main_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            cv2.setWindowProperty(ocr_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            print("[DISPLAY] Fullscreen mode enabled")
        elif key == ord('n'):  # Press 'n' for normal window mode
            cv2.setWindowProperty(main_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(ocr_window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(main_window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
            cv2.resizeWindow(ocr_window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)
            print("[DISPLAY] Normal window mode")
    
    cv2.destroyAllWindows()


# ============================================================
# MAIN
# ============================================================

def main():
    print(
        "\n============================================================"
    )
    print("WAREHOUSE - SPLIT CAMERA PIPELINE (MULTI-THREADED)")
    print(
        "============================================================"
    )
    print("MAIN CAMERA : Pallet IN/OUT ONLY (every 2 frames)")
    print("OCR CAMERA  : OCR ONLY (every 45 frames)")
    print("BOTH STREAMS PROCESSED SIMULTANEOUSLY")
    print(f"DISPLAY RESOLUTION: {DISPLAY_WIDTH}x{DISPLAY_HEIGHT}")
    print(
        "============================================================"
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"[INFO] Using device: {device}"
    )

    print(
        f"[INFO] Loading YOLO: {YOLO_MODEL_PATH}"
    )

    # One instance per thread: Ultralytics models (TensorRT engines in
    # particular) are not thread-safe and fail at random when shared.
    model_main = YOLO(YOLO_MODEL_PATH)
    model_ocr = YOLO(YOLO_MODEL_PATH)

    print(
        "[INFO] Loading EasyOCR..."
    )

    reader = easyocr.Reader(
        ["ko", "en"],
        gpu=(device == "cuda"),
    )

    # Create stop event for thread coordination
    stop_event = threading.Event()
    
    # Create queue for frame sharing between threads
    frame_queue = Queue(maxsize=10)

    # Create and start threads
    threads = []

    # Main camera thread
    main_thread = threading.Thread(
        target=run_pallet_in_out,
        args=(model_main, device, stop_event, frame_queue),
        name="MainCameraThread",
        daemon=True
    )
    threads.append(main_thread)
    main_thread.start()

    # OCR camera thread
    ocr_thread = threading.Thread(
        target=run_ocr_only,
        args=(model_ocr, reader, device, stop_event, frame_queue),
        name="OCRThread",
        daemon=True
    )
    threads.append(ocr_thread)
    ocr_thread.start()

    # Display thread (handles both windows)
    display_thread = threading.Thread(
        target=display_frames,
        args=(frame_queue, stop_event),
        name="DisplayThread",
        daemon=True
    )
    threads.append(display_thread)
    display_thread.start()

    try:
        # Wait for all threads to complete
        for thread in threads:
            thread.join()

    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt detected. Stopping threads...")
        stop_event.set()
        
        # Wait for threads to finish
        for thread in threads:
            thread.join(timeout=2.0)
            
        print("[INFO] All threads stopped.")

    finally:
        if fastapi_reporter is not None:
            try:
                fastapi_reporter.close()
            except Exception as exc:
                print(
                    f"[WARNING] FastAPI close error: {exc}"
                )

        cv2.destroyAllWindows()

    print(
        "\n[INFO] Split camera processing completed."
    )


if __name__ == "__main__":
    main()