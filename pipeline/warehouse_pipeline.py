"""
Warehouse CCTV — Pallet IN/OUT + OCR, single process, two cameras.

MAIN CAMERA (5MP camera via NVR): pallet direction and box counting.
OCR CAMERA (4K camera, direct):   reads the product label.

The two threads are linked through ocr_event_bridge: the OCR thread
deposits timestamped readings, and when a tripwire fires the IN/OUT thread
asks what was on the pallet around that moment.

Design points (see docs/ARCHITECTURE.md):
  1. Separate YOLO instance per thread (Ultralytics is not thread-safe)
  2. Threaded frame readers with reconnect, so RTSP drops do not kill it
  3. Newest-frame-only reading, so heavy work cannot cause frame backlog
  4. Each decoded frame is processed exactly once (frame ids)
  5. OCR and IN/OUT threads paired by time, not by shared state
  6. YOLO runs only on sampled frames in the OCR thread
  7. Only confident catalogue matches are reported as successful scans

Run from the repository root:
    python pipeline/warehouse_pipeline.py
"""

import os
from camera_config import camera_url

# Must be set before any VideoCapture is created.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false;qt.qpa.*=false")

import cv2
import sys
import json
import time
import torch
import easyocr
import threading
import numpy as np
from queue import Queue, Empty, Full
from datetime import datetime
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

from reporting import create_reporter
from ocr_event_bridge import (
    OcrResultBuffer,
    PendingPalletEvents,
    direction_to_scan_type,
)

try:
    from product_matcher import ProductCatalogue, resolve
    CATALOGUE_AVAILABLE = True
except ImportError:
    CATALOGUE_AVAILABLE = False
    print("[WARN] product_matcher not available — raw OCR text will be sent")


# ============================================================
# CONFIGURATION
# ============================================================

# Paths are relative to the repository root and can be overridden from the
# environment (or .env) without touching code.
YOLO_MODEL_PATH = os.environ.get(
    "YOLO_MODEL_PATH", "models/pallet_box_detector.engine")
JSON_FILE_PATH = os.environ.get(
    "TRIPWIRE_LINES_PATH", "config/tripwire_lines.json")
PRODUCTS_JSON = os.environ.get("PRODUCTS_JSON", "config/products.json")

# ---------------- MAIN CAMERA: PALLET IN/OUT + BOX COUNT ----------------
MAIN_VIDEO_PATH = os.environ.get(
    "MAIN_VIDEO_PATH", "data/recordings/inout.avi")

# ---------------- OCR CAMERA --------------------
OCR_VIDEO_PATH = os.environ.get(
    "OCR_VIDEO_PATH", "data/recordings/ocr.avi")

# SET BOTH TO True FOR LIVE OPERATION.
USE_MAIN_RTSP = False
USE_OCR_RTSP = False

# Stream URLs are resolved only for live sources, so replaying files does
# not need (or warn about) camera configuration.
MAIN_RTSP_URL = camera_url("INOUT") if USE_MAIN_RTSP else None
OCR_RTSP_URL = camera_url("OCR") if USE_OCR_RTSP else None

MAIN_OUTPUT_DIR = "outputs/inout"
OCR_OUTPUT_DIR = "outputs/ocr"

# Backend reporting
FASTAPI_ENABLED = True
FASTAPI_URL = os.environ.get(
    "WAREHOUSE_API_URL",
    "http://127.0.0.1:8000/api/scan")
DEVICE_ID = os.environ.get("DEVICE_ID", "DEVICE-01")
CAMERA_ID = os.environ.get("CAMERA_ID", "CAM-01")
LOC_ID = os.environ.get("LOC_ID", "LOC-01")
HOST_SHARED_DIR = os.environ.get(
    "HOST_SHARED_DIR", "outputs/shared_images")
CONTAINER_SHARED_DIR = "/shared_images"

# The reporter opens its own RTSP connection per auxiliary URL. Every entry
# here costs another main-stream slot on the camera, on top of the OCR
# thread's own connection — leave this empty unless the extra image is
# genuinely needed, or you will hit the stream limit and get silently
# downgraded to the sub-stream.
REPORTER_AUXILIARY_URLS = []

PALLET_CONFIDENCE = 0.95

# Box counting is not required yet, so a fixed quantity is sent instead.
#
# This is not cosmetic: FastApiReporter._validate_input rejects a
# successful scan with quantity=None or 0, the exception is swallowed by
# the caller's try/except, and NOTHING reaches the backend. A hardcoded
# value keeps the reporting path alive until real counting is wired in.
#
# Set USE_REAL_BOX_COUNT = True to switch to YOLO box counting.
USE_REAL_BOX_COUNT = False
HARDCODED_QUANTITY = 1

# OCR
MIN_OCR_CONFIDENCE = 0.25
OCR_ROI_PADDING = 0.10
OCR_SCALE = 2.0
OCR_EVERY_N_FRAMES = 15

# Red channel + CLAHE before OCR (docs/ARCHITECTURE.md). Off by default so
# OCR behaves exactly as before; switch on after comparing with
# `python tools/ocr_replay_test.py video.avi --preprocess`.
OCR_PREPROCESS_RED_CLAHE = False

# Skip OCR on frames blurrier than this (Laplacian variance). 0 disables
# the check. Around 100.0 is a reasonable starting point — tune first.
MIN_SHARPNESS = 0.0

# "review" verdicts mean an operator should confirm the product. False
# reports them through send_unknown (product name attached, reason
# "ocr_needs_review"); True reports them as successful scans, which was
# the previous behaviour.
SEND_REVIEW_AS_SUCCESS = False

# Main-camera tracking
TRACKING_MATCH_DISTANCE = 100
TRACKING_TIMEOUT_SECONDS = 1.0
MAIN_PROCESS_EVERY_N_FRAMES = 2

# Class names in the YOLO model
BOX_CLASS = "box"
PALLET_CLASS = "pallet"

DISPLAY_WIDTH = 1920
DISPLAY_HEIGHT = 1080


# ============================================================
# SHARED STATE
# ============================================================

ocr_buffer = OcrResultBuffer()
pending_events = PendingPalletEvents(ocr_buffer)

catalogue = None
if CATALOGUE_AVAILABLE and os.path.exists(PRODUCTS_JSON):
    catalogue = ProductCatalogue.from_json(PRODUCTS_JSON)
    print(f"[INFO] Catalogue loaded: {len(catalogue.items)} items")

fastapi_reporter = None
if FASTAPI_ENABLED:
    fastapi_reporter = create_reporter(
        api_url=FASTAPI_URL,
        device_id=DEVICE_ID,
        camera_id=CAMERA_ID,
        loc_id=LOC_ID,
        host_shared_dir=HOST_SHARED_DIR,
        container_shared_dir=CONTAINER_SHARED_DIR,
        auxiliary_rtsp_urls=REPORTER_AUXILIARY_URLS,
    )


# ============================================================
# CAMERA STREAM
# ============================================================

class CameraStream:
    """
    Reads a source in its own thread, keeping only the newest frame.

    Two problems this solves:

    1. Frame backlog. Detection and OCR are slower than the stream, so
       reading inside the processing loop lets frames queue up in the
       FFmpeg buffer. The view then drifts behind real time and parts of a
       moving pallet are never seen.

    2. Reconnection. A single dropped packet used to end the thread.
       Here the capture is released and reopened, which also frees the
       camera's stream slot rather than leaving it stale.

    For file sources it loops back to the start rather than reconnecting,
    so testing against recordings behaves sensibly.
    """

    def __init__(self, source, is_live, name="camera"):
        self.source = source
        self.is_live = is_live
        self.name = name

        self.frame = None
        self.frame_time = None
        # Increments once per frame actually decoded. Consumers compare it
        # with the last id they processed so the same frame is never
        # processed, counted or written twice.
        self.frame_id = 0
        self.fps = None
        self.lock = threading.Lock()
        self.running = True
        self.connected = False

        self.cap = None
        self.thread = threading.Thread(
            target=self._loop, name=f"{name}-reader", daemon=True
        )
        self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            fps = cap.get(cv2.CAP_PROP_FPS)
            # Some RTSP sources report 0 or absurd values (e.g. 90000).
            self.fps = fps if 1 <= fps <= 120 else 10.0
            self.connected = True
            print(f"[{self.name}] connected: {self.source}")
            return cap

        self.connected = False
        print(f"[{self.name}] could not open: {self.source}")
        cap.release()
        return None

    def _loop(self):
        while self.running:
            if self.cap is None:
                self.cap = self._open()
                if self.cap is None:
                    time.sleep(2)
                    continue

            ok, f = self.cap.read()

            if not ok or f is None:
                if not self.is_live:
                    # File ended — loop it.
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue

                print(f"[{self.name}] stream lost, reconnecting...")
                self.connected = False
                self.cap.release()
                self.cap = None
                time.sleep(2)
                continue

            with self.lock:
                self.frame = f
                self.frame_time = time.time()
                self.frame_id += 1

            if not self.is_live:
                # Real-time pacing when replaying a file, at its own fps.
                time.sleep(1.0 / (self.fps or 30.0))

    def read(self):
        """
        Returns (frame, capture_timestamp, frame_id) or (None, None, 0).

        The frame is a private copy the caller may draw on.
        """
        with self.lock:
            if self.frame is None:
                return None, None, 0
            return self.frame.copy(), self.frame_time, self.frame_id

    def wait_for_first_frame(self, timeout=30):
        deadline = time.time() + timeout
        while time.time() < deadline:
            frame, _, _ = self.read()
            if frame is not None:
                return frame
            time.sleep(0.2)
        return None

    def release(self):
        self.running = False
        self.thread.join(timeout=3)
        if self.cap is not None:
            self.cap.release()


# ============================================================
# HELPERS
# ============================================================

def get_date_output_path(directory, prefix):
    os.makedirs(directory, exist_ok=True)
    current_date = datetime.now().strftime("%Y-%m-%d")

    path = os.path.join(directory, f"{prefix}_{current_date}.avi")
    counter = 1
    while os.path.exists(path):
        path = os.path.join(
            directory, f"{prefix}_{current_date}_{counter}.avi"
        )
        counter += 1

    return path


def iou(box1, box2):
    x1, y1, x2, y2 = box1
    xx1, yy1, xx2, yy2 = box2

    xi1, yi1 = max(x1, xx1), max(y1, yy1)
    xi2, yi2 = min(x2, xx2), min(y2, yy2)

    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    a1 = max(0, x2 - x1) * max(0, y2 - y1)
    a2 = max(0, xx2 - xx1) * max(0, yy2 - yy1)
    union = a1 + a2 - inter

    return inter / union if union > 0 else 0.0


def non_max_suppression(bboxes, iou_threshold=0.5):
    if not bboxes:
        return []

    bboxes = np.array(bboxes, dtype=float)
    keep = []

    while len(bboxes) > 0:
        current = bboxes[0]
        keep.append(current)
        rest = [b for b in bboxes[1:]
                if iou(current.tolist(), b.tolist()) <= iou_threshold]
        bboxes = np.array(rest)

    return [b.astype(int) for b in keep]


def put_latest(frame_queue, item):
    """
    Hand a frame to the display without ever blocking the worker.

    A blocking put stalls detection whenever the display falls behind;
    dropping the oldest queued frame keeps the display current instead.
    """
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


def preprocess_red_clahe(bgr):
    """Red channel plus CLAHE (see docs/ARCHITECTURE.md)."""
    red = bgr[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(red)


def sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def create_writer(path, fps, width, height):
    for codec in ("MJPG", "XVID"):
        writer = cv2.VideoWriter(
            path, cv2.VideoWriter_fourcc(*codec), fps, (width, height)
        )
        if writer.isOpened():
            return writer
        writer.release()

    print(f"[WARNING] No working codec for {path}")
    return None


# ============================================================
# FONT / DRAWING
# ============================================================

FONT_CACHE = {}
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    r"C:\Windows\Fonts\malgun.ttf",
]

OCR_FONT = next((f for f in FONT_CANDIDATES if os.path.exists(f)), None)

if OCR_FONT is None:
    raise FileNotFoundError("No suitable font found for OCR text rendering.")


def get_font(size):
    if size not in FONT_CACHE:
        FONT_CACHE[size] = ImageFont.truetype(OCR_FONT, size)
    return FONT_CACHE[size]


def draw_pil_texts(image, items, font_size=24,
                   text_color=(0, 0, 255), bg_color=(255, 255, 255),
                   padding=5):
    """
    Draw several (text, (x, y)) labels with ONE BGR<->PIL round trip.

    Converting a 4K frame costs tens of milliseconds; doing it once per
    label, as before, made drawing slower than the OCR it displayed.
    """
    if not items:
        return

    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    font = get_font(font_size)
    fill = (text_color[2], text_color[1], text_color[0])

    for text, (x, y) in items:
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle(
            (x - padding, y - padding, bbox[2] + padding, bbox[3] + padding),
            fill=bg_color,
        )
        draw.text((x, y), text, font=font, fill=fill)

    image[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)


def draw_pil_text(image, text, pos, font_size=24,
                  text_color=(0, 0, 255), bg_color=(255, 255, 255),
                  padding=5):
    draw_pil_texts(image, [(text, pos)], font_size, text_color,
                   bg_color, padding)


def draw_text_bg(image, text, pos, font=cv2.FONT_HERSHEY_DUPLEX,
                 scale=0.7, color=(0, 0, 255), bg=(255, 255, 255),
                 thickness=1, padding=5):
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos

    cv2.rectangle(image, (x - padding, y - th - padding),
                  (x + tw + padding, y + padding), bg, -1)
    cv2.putText(image, text, (x, y), font, scale, color,
                thickness, cv2.LINE_AA)


# ============================================================
# PALLET DIRECTION
# ============================================================

def line_intersection(p1x, p1y, p2x, p2y, p3x, p3y, p4x, p4y):
    def orientation(px, py, qx, qy, rx, ry):
        val = (qy - py) * (rx - qx) - (qx - px) * (ry - qy)
        if val == 0:
            return 0
        return 1 if val > 0 else 2

    def on_segment(px, py, qx, qy, rx, ry):
        return (min(px, rx) <= qx <= max(px, rx)
                and min(py, ry) <= qy <= max(py, ry))

    o1 = orientation(p1x, p1y, p2x, p2y, p3x, p3y)
    o2 = orientation(p1x, p1y, p2x, p2y, p4x, p4y)
    o3 = orientation(p3x, p3y, p4x, p4y, p1x, p1y)
    o4 = orientation(p3x, p3y, p4x, p4y, p2x, p2y)

    if o1 != o2 and o3 != o4:
        return True

    if o1 == 0 and on_segment(p1x, p1y, p3x, p3y, p2x, p2y):
        return True
    if o2 == 0 and on_segment(p1x, p1y, p4x, p4y, p2x, p2y):
        return True
    if o3 == 0 and on_segment(p3x, p3y, p1x, p1y, p4x, p4y):
        return True
    if o4 == 0 and on_segment(p3x, p3y, p2x, p2y, p4x, p4y):
        return True

    return False


class PalletTracker:
    """Track one pallet and detect Line 1 / Line 2 crossings."""

    def __init__(self, pallet_id, center_x, center_y):
        self.id = pallet_id
        self.positions = [(center_x, center_y)]
        self.crossed_lines = set()
        self.cross_sequence = []
        self.last_position = (center_x, center_y)
        self.last_seen = time.time()
        self.direction = None
        self.counted = False
        self.bbox = None

    def update_position(self, center_x, center_y, bbox=None):
        self.positions.append((center_x, center_y))
        self.last_position = (center_x, center_y)
        self.last_seen = time.time()

        if bbox is not None:
            self.bbox = bbox

        if len(self.positions) > 30:
            self.positions.pop(0)

    def check_line_crossing(self, line, line_idx):
        if line["order"] not in (1, 2):
            return None

        if len(self.positions) < 2:
            return None

        prev_x, prev_y = self.positions[-2]
        curr_x, curr_y = self.positions[-1]
        (x1, y1), (x2, y2) = line["points"]

        crossed = line_intersection(prev_x, prev_y, curr_x, curr_y,
                                    x1, y1, x2, y2)

        if not crossed or line_idx in self.crossed_lines:
            return None

        self.crossed_lines.add(line_idx)
        self.cross_sequence.append(line["order"])

        print(f"[TRACK] Pallet {self.id} crossed LINE {line['order']} "
              f"(sequence: {self.cross_sequence})")

        if len(self.cross_sequence) > 2:
            self.cross_sequence = self.cross_sequence[-2:]

        if len(self.cross_sequence) == 2 and not self.counted:
            if self.cross_sequence == [1, 2]:
                self.direction = "INPUT"
                self.counted = True
                print(f"[COUNT] Pallet {self.id} -> INPUT (1 -> 2)")
                return "INPUT"

            if self.cross_sequence == [2, 1]:
                self.direction = "OUTPUT"
                self.counted = True
                print(f"[COUNT] Pallet {self.id} -> OUTPUT (2 -> 1)")
                return "OUTPUT"

        return None


def load_direction_lines(video_width, video_height):
    with open(JSON_FILE_PATH, "r") as fh:
        annotation_data = json.load(fh)

    lines = sorted(annotation_data["lines"], key=lambda x: x["order"])
    lines_pixel = []

    for line in lines:
        points = [(int(nx * video_width), int(ny * video_height))
                  for nx, ny in line["points_norm"]]
        lines_pixel.append({"order": line["order"], "points": points})

    print(f"[INFO] Loaded {len(lines_pixel)} lines "
          "(only Line 1 and Line 2 used for IN/OUT)")

    return lines_pixel


# ============================================================
# DETECTION
# ============================================================

def detect_pallets_and_boxes(frame, model):
    """
    One inference pass; pallets always, boxes only when counting is on.
    """
    results = model(frame, verbose=False)

    pallets, boxes = [], []

    for result in results:
        if result.boxes is None:
            continue

        for box, cls in zip(result.boxes.xyxy.cpu().numpy(),
                            result.boxes.cls.cpu().numpy()):
            class_name = result.names[int(cls)]
            x1, y1, x2, y2 = map(int, box[:4])

            if class_name == PALLET_CLASS:
                pallets.append({
                    "bbox": (x1, y1, x2, y2),
                    "center": ((x1 + x2) // 2, (y1 + y2) // 2),
                })
            elif class_name == BOX_CLASS and USE_REAL_BOX_COUNT:
                boxes.append((x1, y1, x2, y2))

    if boxes:
        boxes = non_max_suppression(boxes, iou_threshold=0.3)

    return pallets, boxes


def count_boxes_on_pallet(pallet_bbox, boxes):
    """
    Boxes to report for this pallet.

    Returns the hardcoded value unless USE_REAL_BOX_COUNT is on, in which
    case detected boxes whose centre falls inside the pallet bbox are
    counted.
    """
    if not USE_REAL_BOX_COUNT:
        return HARDCODED_QUANTITY

    if pallet_bbox is None:
        return len(boxes)

    px1, py1, px2, py2 = pallet_bbox
    count = 0

    for bx1, by1, bx2, by2 in boxes:
        cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            count += 1

    # Never return 0 for a successful scan — the reporter rejects it.
    return count if count > 0 else HARDCODED_QUANTITY


def detect_boxes_for_ocr(frame, model):
    """Detect box regions on the OCR camera, for cropping OCR ROIs."""
    resized = cv2.resize(frame, (640, 640))
    result = model(resized, verbose=False)[0]

    if result.boxes is None:
        return []

    boxes = []
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        class_name = result.names.get(cls_id, str(cls_id))

        if class_name.lower() != BOX_CLASS:
            continue

        boxes.append(tuple(map(int, box.xyxy[0])))

    return non_max_suppression(boxes, iou_threshold=0.3)


# ============================================================
# OCR
# ============================================================

def run_box_ocr(frame, filtered_boxes, scale_x, scale_y, reader):
    ocr_results = []
    frame_h, frame_w = frame.shape[:2]

    for box_index, (bx1, by1, bx2, by2) in enumerate(filtered_boxes):
        x1 = max(0, min(frame_w, int(bx1 * scale_x)))
        y1 = max(0, min(frame_h, int(by1 * scale_y)))
        x2 = max(0, min(frame_w, int(bx2 * scale_x)))
        y2 = max(0, min(frame_h, int(by2 * scale_y)))

        if x2 <= x1 or y2 <= y1:
            continue

        pad_x = int((x2 - x1) * OCR_ROI_PADDING)
        pad_y = int((y2 - y1) * OCR_ROI_PADDING)

        roi_x1 = max(0, x1 - pad_x)
        roi_y1 = max(0, y1 - pad_y)
        roi_x2 = min(frame_w, x2 + pad_x)
        roi_y2 = min(frame_h, y2 + pad_y)

        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

        if roi.size == 0:
            continue

        upscaled = cv2.resize(roi, None, fx=OCR_SCALE, fy=OCR_SCALE,
                              interpolation=cv2.INTER_CUBIC)

        ocr_input = (preprocess_red_clahe(upscaled)
                     if OCR_PREPROCESS_RED_CLAHE else upscaled)

        results = reader.readtext(
            ocr_input, detail=1, paragraph=False,
            text_threshold=0.4, low_text=0.3,
            link_threshold=0.3, mag_ratio=1.5,
        )

        for bbox, text, conf in results:
            if conf < MIN_OCR_CONFIDENCE:
                continue

            points = np.array(bbox, dtype=np.float32) / OCR_SCALE
            points[:, 0] += roi_x1
            points[:, 1] += roi_y1

            ocr_results.append({
                "box_index": box_index,
                "text": text,
                "confidence": float(conf),
                "points": points.astype(np.int32),
            })

    return ocr_results


def draw_ocr_results(frame, ocr_results):
    labels = []

    for result in ocr_results:
        points = result["points"]

        cv2.polylines(frame, [points], isClosed=True,
                      color=(0, 255, 0), thickness=2)

        labels.append((
            f"{result['text']} ({result['confidence'] * 100:.1f}%)",
            (int(points[:, 0].min()), max(int(points[:, 1].min()) - 30, 20)),
        ))

    draw_pil_texts(frame, labels, font_size=24)


# ============================================================
# REPORTING
# ============================================================

def resolve_readings(readings):
    """Map raw OCR strings to a catalogue item, when the matcher is present."""
    if catalogue is None:
        # Without the catalogue there is no way to tell a product name from
        # the pre-printed address block, so nothing is claimed as a product.
        # The raw text travels with the unknown report for inspection.
        return {"name": None, "score": 0.0, "verdict": "reject",
                "reason": "catalogue not loaded",
                "raw_text": " | ".join(readings[:5])}
    return resolve(readings, catalogue)


def flush_ready_events():
    """
    Send pallet events whose OCR window has closed.

    Called every frame from the IN/OUT thread. Events wait briefly so the
    OCR camera has a chance to read the pallet before the report goes out.
    """
    if fastapi_reporter is None:
        return

    for pallet_id, event, result in pending_events.collect_ready(
            resolve_readings):

        quantity = event.get("quantity")
        verdict = result.get("verdict") if result else None

        if verdict in ("accept", "review"):
            item_name = result.get("name")
            confidence = result.get("score", 0) / 100.0
        else:
            item_name = None
            confidence = 0.0

        # A "review" match is probably right but must be confirmed by an
        # operator, so by default it is not written as a successful scan.
        is_success = verdict == "accept" or (
            verdict == "review" and SEND_REVIEW_AS_SUCCESS)

        if result is None:
            failure_reason = "no_ocr_reading"
        elif verdict == "review":
            failure_reason = "ocr_needs_review"
        elif verdict == "ambiguous":
            failure_reason = "ocr_ambiguous"
        else:
            failure_reason = "no_ocr_match"

        try:
            # send_success requires quantity >= 1. Anything else must go
            # through send_unknown, which requires a failure_reason.
            if is_success and item_name and quantity and quantity > 0:
                send_result = fastapi_reporter.send_success(
                    source_scan_type=direction_to_scan_type(
                        event["direction"]),
                    raw_item_name=item_name,
                    quantity=quantity,
                    confidence=confidence,
                    frame=event["frame"],
                )
                print(f"[REPORT] pallet {pallet_id} "
                      f"{event['direction']} {item_name} x{quantity} "
                      f"-> {send_result.get('success')}")
            else:
                send_result = fastapi_reporter.send_unknown(
                    source_scan_type=direction_to_scan_type(
                        event["direction"]),
                    frame=event["frame"],
                    raw_item_name=item_name,
                    quantity=quantity if quantity else None,
                    confidence=confidence,
                    failure_reason=failure_reason,
                )
                print(f"[REPORT] pallet {pallet_id} "
                      f"{event['direction']} UNKNOWN ({failure_reason}"
                      f"{', ' + item_name if item_name else ''}) "
                      f"-> {send_result.get('success')}")

        except Exception as exc:
            print(f"[REPORT ERROR] pallet {pallet_id}: {exc}")


# ============================================================
# MAIN CAMERA THREAD
# ============================================================

def run_pallet_in_out(model, stop_event, frame_queue=None):
    source = MAIN_RTSP_URL if USE_MAIN_RTSP else MAIN_VIDEO_PATH

    print("\n" + "=" * 60)
    print("[THREAD] MAIN CAMERA: PALLET IN/OUT + BOX COUNT")
    print(f"Source: {source}")
    print("=" * 60)

    stream = CameraStream(source, is_live=USE_MAIN_RTSP, name="MAIN")

    try:
        first = stream.wait_for_first_frame()
        if first is None:
            print("[MAIN ERROR] No frame received")
            return

        video_height, video_width = first.shape[:2]
        lines_pixel = load_direction_lines(video_width, video_height)

        out = create_writer(
            get_date_output_path(MAIN_OUTPUT_DIR, "Processed_ch0"),
            stream.fps or 10, video_width, video_height,
        )

        pallet_trackers = {}
        next_pallet_id = 0
        stats = {"input": 0, "output": 0}
        frame_count = 0
        last_frame_id = 0
        detected_pallets = []
        detected_boxes = []

        font = cv2.FONT_HERSHEY_SIMPLEX
        line_colors = {1: (255, 0, 0), 2: (0, 255, 0),
                       3: (0, 255, 255), 4: (0, 0, 255)}

        print("[MAIN] Tracking started.")

        while not stop_event.is_set():
            # Flush even while no new frame arrives, so pending events are
            # still reported if the stream stalls.
            flush_ready_events()

            frame, _, frame_id = stream.read()

            if frame is None or frame_id == last_frame_id:
                # Nothing new yet. Re-processing the same frame would
                # inflate frame_count and write duplicates to the video.
                time.sleep(0.005)
                continue

            last_frame_id = frame_id
            frame_count += 1
            current_time = time.time()

            if frame_count % MAIN_PROCESS_EVERY_N_FRAMES == 0:
                detected_pallets, detected_boxes = detect_pallets_and_boxes(
                    frame, model)

                matched_ids = set()

                for pallet in detected_pallets:
                    cx, cy = pallet["center"]
                    best_match, best_distance = None, TRACKING_MATCH_DISTANCE

                    for tid, tracker in pallet_trackers.items():
                        if tid in matched_ids:
                            continue

                        lx, ly = tracker.last_position
                        distance = np.hypot(cx - lx, cy - ly)

                        if distance < best_distance:
                            best_distance, best_match = distance, tid

                    if best_match is not None:
                        matched_ids.add(best_match)
                        pallet_trackers[best_match].update_position(
                            cx, cy, pallet["bbox"])
                    else:
                        pallet_trackers[next_pallet_id] = PalletTracker(
                            next_pallet_id, cx, cy)
                        pallet_trackers[next_pallet_id].bbox = pallet["bbox"]
                        next_pallet_id += 1

                for tid in list(pallet_trackers.keys()):
                    if (current_time - pallet_trackers[tid].last_seen
                            > TRACKING_TIMEOUT_SECONDS):
                        del pallet_trackers[tid]

                for tid, tracker in pallet_trackers.items():
                    for idx, line in enumerate(lines_pixel):
                        direction = tracker.check_line_crossing(line, idx)

                        if direction not in ("INPUT", "OUTPUT"):
                            continue

                        stats["input" if direction == "INPUT"
                              else "output"] += 1

                        quantity = count_boxes_on_pallet(
                            tracker.bbox, detected_boxes)

                        print(f"[PALLET EVENT] ID={tid} {direction} "
                              f"boxes={quantity}")

                        # Queue rather than report immediately: the OCR
                        # camera may not have read this pallet yet.
                        pending_events.add(tid, direction, frame.copy(),
                                           quantity=quantity)

            # ---------------- drawing ----------------
            for line in lines_pixel:
                p1, p2 = line["points"]
                color = line_colors.get(line["order"], (255, 255, 255))

                cv2.line(frame, p1, p2, color, 3)
                cv2.circle(frame, p1, 6, color, -1)
                cv2.circle(frame, p2, 6, color, -1)

                mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
                cv2.putText(frame, f"LINE {line['order']}",
                            (mid[0] - 30, mid[1] - 10), font, 0.6, color, 2)

            for pallet in detected_pallets:
                x1, y1, x2, y2 = pallet["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            for bx1, by1, bx2, by2 in detected_boxes:
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0, 255, 0), 1)

            for tid, tracker in pallet_trackers.items():
                if not tracker.positions:
                    continue

                x, y = tracker.positions[-1]
                cv2.putText(frame, f"PALLET ID:{tid}", (x - 50, y - 20),
                            font, 0.8, (255, 255, 0), 2)

            cv2.rectangle(frame, (0, video_height - 230),
                          (620, video_height - 10), (255, 255, 255), -1)

            for i, text in enumerate([
                f"INPUT : {stats['input']}",
                f"OUTPUT: {stats['output']}",
                f"NET   : {stats['input'] - stats['output']}",
            ]):
                cv2.putText(frame, text, (10, video_height - 170 + i * 60),
                            font, 1.8, (0, 0, 0), 4)

            status = "LIVE" if stream.connected else "RECONNECTING"
            cv2.putText(frame,
                        f"[MAIN] {status} | pending: {pending_events.count()}",
                        (10, 30), font, 0.7, (0, 255, 255), 2)

            if out is not None:
                out.write(frame)

            if frame_queue is not None:
                put_latest(frame_queue, ("main", frame))

        if out is not None:
            out.release()

        print("\n" + "=" * 60)
        print("PALLET IN/OUT SUMMARY")
        print(f"INPUT  (1 -> 2): {stats['input']}")
        print(f"OUTPUT (2 -> 1): {stats['output']}")
        print(f"NET: {stats['input'] - stats['output']}")
        print("=" * 60)

    except Exception as exc:
        print(f"[MAIN ERROR] {exc}")
        import traceback
        traceback.print_exc()

    finally:
        stream.release()


# ============================================================
# OCR CAMERA THREAD
# ============================================================

def run_ocr(model, reader, stop_event, frame_queue=None):
    source = OCR_RTSP_URL if USE_OCR_RTSP else OCR_VIDEO_PATH

    print("\n" + "=" * 60)
    print("[THREAD] OCR CAMERA")
    print(f"Source: {source}")
    print(f"OCR every {OCR_EVERY_N_FRAMES} frames")
    print("=" * 60)

    stream = CameraStream(source, is_live=USE_OCR_RTSP, name="OCR")

    try:
        first = stream.wait_for_first_frame()
        if first is None:
            print("[OCR ERROR] No frame received")
            return

        video_height, video_width = first.shape[:2]
        print(f"[OCR] Receiving {video_width}x{video_height}")
        # If this is not 3840x2160 on RTSP, you are on the sub-stream.

        out = create_writer(
            get_date_output_path(OCR_OUTPUT_DIR, "Processed_ocr"),
            stream.fps or 10, video_width, video_height,
        )

        scale_x = video_width / 640.0
        scale_y = video_height / 640.0

        last_ocr_results = []
        filtered_boxes = []
        frame_count = 0
        last_frame_id = 0

        while not stop_event.is_set():
            frame, frame_time, frame_id = stream.read()

            if frame is None or frame_id == last_frame_id:
                time.sleep(0.005)
                continue

            last_frame_id = frame_id
            frame_count += 1

            # Detection and OCR both run only on the sampled frames.
            # Previously YOLO ran on every frame in both branches, which
            # was most of the GPU load and defeated the throttle.
            run_now = frame_count % OCR_EVERY_N_FRAMES == 0

            if run_now and MIN_SHARPNESS > 0:
                frame_sharpness = sharpness(frame)
                if frame_sharpness < MIN_SHARPNESS:
                    # At inference a wrong read is worse than no read.
                    print(f"[OCR] frame {frame_count} skipped, "
                          f"sharpness {frame_sharpness:.0f} < {MIN_SHARPNESS}")
                    run_now = False

            if run_now:
                try:
                    filtered_boxes = detect_boxes_for_ocr(frame, model)

                    last_ocr_results = (
                        run_box_ocr(frame, filtered_boxes,
                                    scale_x, scale_y, reader)
                        if filtered_boxes else []
                    )

                    texts = [r["text"] for r in last_ocr_results]

                    if texts:
                        # Deposit for the IN/OUT thread to pick up.
                        ocr_buffer.add(texts, timestamp=frame_time)
                        print(f"[OCR] {len(texts)} texts: "
                              f"{' | '.join(texts[:4])}")

                except Exception as exc:
                    print(f"[OCR WARNING] {exc}")
                    last_ocr_results = []

            for bx1, by1, bx2, by2 in filtered_boxes:
                cv2.rectangle(
                    frame,
                    (int(bx1 * scale_x), int(by1 * scale_y)),
                    (int(bx2 * scale_x), int(by2 * scale_y)),
                    (255, 0, 0), 2,
                )

            if last_ocr_results:
                draw_ocr_results(frame, last_ocr_results)

            status = "LIVE" if stream.connected else "RECONNECTING"
            cv2.putText(frame, f"[OCR] {status} | frame {frame_count}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 255, 255), 2)

            if out is not None:
                out.write(frame)

            if frame_queue is not None:
                put_latest(frame_queue, ("ocr", frame))

        if out is not None:
            out.release()

    except Exception as exc:
        print(f"[OCR ERROR] {exc}")
        import traceback
        traceback.print_exc()

    finally:
        stream.release()


# ============================================================
# DISPLAY THREAD
# ============================================================

def display_frames(frame_queue, stop_event):
    windows = {
        "main": "MAIN - Pallet IN/OUT",
        "ocr": "OCR Camera",
    }

    for name in windows.values():
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, DISPLAY_WIDTH // 2, DISPLAY_HEIGHT // 2)

    latest = {"main": None, "ocr": None}

    print("[DISPLAY] 'q' quit, 'f' fullscreen, 'n' normal")

    while not stop_event.is_set():
        try:
            source, frame = frame_queue.get(timeout=0.1)
            latest[source] = frame
        except Empty:
            pass
        except Exception:
            pass

        for key, frame in latest.items():
            if frame is None:
                continue

            h, w = frame.shape[:2]
            scale = min(DISPLAY_WIDTH / w, DISPLAY_HEIGHT / h) * 0.5
            cv2.imshow(windows[key],
                       cv2.resize(frame, (int(w * scale), int(h * scale))))

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            stop_event.set()
            break
        elif key == ord("f"):
            for name in windows.values():
                cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
        elif key == ord("n"):
            for name in windows.values():
                cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_NORMAL)

    cv2.destroyAllWindows()


# ============================================================
# MAIN
# ============================================================

def warn_if_recordings_unpaired():
    """
    Pallet-to-OCR pairing works on wall-clock time, so two recordings are
    only meaningful together if they were captured at the same moment.
    Files from different days pair every event with unrelated OCR.
    """
    if USE_MAIN_RTSP or USE_OCR_RTSP:
        return

    import re
    date = re.compile(r"\d{4}-\d{2}-\d{2}")
    main_date = date.search(os.path.basename(MAIN_VIDEO_PATH))
    ocr_date = date.search(os.path.basename(OCR_VIDEO_PATH))

    if main_date and ocr_date and main_date.group(0) != ocr_date.group(0):
        print(f"[WARN] MAIN recording is from {main_date.group(0)} but OCR "
              f"recording is from {ocr_date.group(0)}.")
        print("[WARN] Pallet/OCR pairing cannot be validated with these "
              "files; use two recordings made at the same time.")


def main():
    print("\n" + "=" * 60)
    print("WAREHOUSE - PALLET IN/OUT + OCR")
    print("=" * 60)
    print(f"MAIN: {'RTSP' if USE_MAIN_RTSP else 'FILE'}")
    print(f"OCR : {'RTSP' if USE_OCR_RTSP else 'FILE'}")
    print("=" * 60)

    warn_if_recordings_unpaired()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Device: {device}")

    # Two separate model instances, one per thread.
    #
    # Ultralytics models — especially TensorRT engines — are not
    # thread-safe. Sharing one instance across threads does not fail
    # immediately; it corrupts results or crashes at random, often hours
    # in. Two instances cost GPU memory and are the only safe option.
    print(f"[INFO] Loading YOLO (main): {YOLO_MODEL_PATH}")
    model_main = YOLO(YOLO_MODEL_PATH)

    print(f"[INFO] Loading YOLO (ocr): {YOLO_MODEL_PATH}")
    model_ocr = YOLO(YOLO_MODEL_PATH)

    print("[INFO] Loading EasyOCR...")
    reader = easyocr.Reader(["ko", "en"], gpu=(device == "cuda"))

    stop_event = threading.Event()
    frame_queue = Queue(maxsize=10)

    threads = [
        threading.Thread(target=run_pallet_in_out,
                         args=(model_main, stop_event, frame_queue),
                         name="MainCameraThread", daemon=True),
        threading.Thread(target=run_ocr,
                         args=(model_ocr, reader, stop_event, frame_queue),
                         name="OCRThread", daemon=True),
        threading.Thread(target=display_frames,
                         args=(frame_queue, stop_event),
                         name="DisplayThread", daemon=True),
    ]

    for thread in threads:
        thread.start()

    try:
        while any(t.is_alive() for t in threads) and not stop_event.is_set():
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupt received, stopping...")
        stop_event.set()

    finally:
        stop_event.set()

        for thread in threads:
            thread.join(timeout=5.0)

        if fastapi_reporter is not None:
            try:
                fastapi_reporter.close()
            except Exception as exc:
                print(f"[WARNING] Reporter close error: {exc}")

        cv2.destroyAllWindows()

    print("\n[INFO] Stopped.")


if __name__ == "__main__":
    main()
