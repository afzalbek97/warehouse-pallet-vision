#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Box Detection + OCR Pipeline
Optimized for detecting boxes and reading text labels on them

Key features:
- YOLO box detection
- OCR on box regions only
- GPU acceleration
- Korean/English text support
- Cached OCR for performance
"""

from PIL import Image, ImageDraw, ImageFont
import numpy as np
from ultralytics import YOLO
from datetime import datetime
import torch
import cv2
import os
import easyocr
import time
from collections import deque

# ============================================================
# SETTINGS
# ============================================================

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

# ============================================================
# VIDEO PATHS
# ============================================================

VIDEO_PATH = (
    "Prediction_outputs/New_nvr/ocr/Camera_ocr_2026-08-18_4.avi"
)

# Alternative: RTSP stream (configure CAMERA_OCR_URL in .env)
# from camera_config import camera_url
# VIDEO_PATH = camera_url("OCR")

def get_output_filename():
    """Generate unique output filename with date"""
    current_date = datetime.now().strftime("%Y-%m-%d")
    
    base_filename = f"Pred_box_{current_date}.avi"
    output_dir = "Prediction_outputs/nvr/hikvision/OCR/ocr0"
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, base_filename)
    counter = 1
    
    while os.path.exists(output_path):
        output_path = os.path.join(
            output_dir,
            f"Pred_box_{current_date}_{counter}.avi"
        )
        counter += 1
    
    return output_path

OUTPUT_VIDEO_PATH = get_output_filename()

# ============================================================
# YOLO MODEL
# ============================================================

YOLO_MODEL_PATH = "models/Pallet_count_coco_carton_mod_13_July_2026.engine"

# ============================================================
# KOREAN FONT
# ============================================================

# Windows
KOREAN_FONT = r"C:\Windows\Fonts\malgun.ttf"

# Ubuntu alternative:
# KOREAN_FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"

# macOS alternative:
# KOREAN_FONT = "/System/Library/Fonts/PingFang.ttc"

if not os.path.exists(KOREAN_FONT):
    # Try fallback fonts
    fallback_fonts = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc"
    ]
    for font in fallback_fonts:
        if os.path.exists(font):
            KOREAN_FONT = font
            break
    else:
        raise FileNotFoundError(f"Korean font not found: {KOREAN_FONT}")

# ============================================================
# DETECTION SETTINGS
# ============================================================

# Only boxes above this confidence are used
MIN_BOX_CONFIDENCE = 0.40

# NMS threshold for overlapping boxes
BOX_NMS_IOU = 0.30

# ============================================================
# OCR SETTINGS
# ============================================================

MIN_OCR_CONFIDENCE = 0.25

# Expand box ROI
OCR_ROI_PADDING = 0.10  # 10% expansion

# Upscale ROI before OCR
OCR_SCALE = 2.0

# Run OCR every N frames
OCR_EVERY_N_FRAMES = 5

# ============================================================
# DISPLAY SETTINGS
# ============================================================

SHOW_VIDEO = True
DISPLAY_WINDOW_NAME = "Box Detection + OCR"
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720

# ============================================================
# CLASS SETTINGS
# ============================================================

CLASS_NAMES = [
    "box",      # Class 0 - we want this
    "pallet",   # Class 1 - ignore
    "Label",    # Class 2 - ignore
    "Forklift"  # Class 3 - ignore
]

BOX_CLASS_ID = CLASS_NAMES.index("box")  # 0

# ============================================================
# DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ============================================================
# LOAD YOLO
# ============================================================

print("\nLoading YOLO model...")
model = YOLO(YOLO_MODEL_PATH)

# ============================================================
# LOAD EASY OCR
# ============================================================

print("Loading EasyOCR...")
reader = easyocr.Reader(
    ["ko", "en"],
    gpu=(device == "cuda")
)

# ============================================================
# FONT CACHING
# ============================================================

FONT_CACHE = {}

def get_font(font_size):
    """Get cached font for performance"""
    if font_size not in FONT_CACHE:
        FONT_CACHE[font_size] = ImageFont.truetype(KOREAN_FONT, font_size)
    return FONT_CACHE[font_size]

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def draw_text_with_background(
    image,
    text,
    pos,
    font_size=24,
    text_color=(0, 0, 255),
    bg_color=(255, 255, 255),
    padding=5
):
    """
    Draw Korean/English text using PIL.
    OpenCV's putText() doesn't support Korean properly.
    """
    # Convert BGR -> RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_image)
    draw = ImageDraw.Draw(pil_image)
    
    font = get_font(font_size)
    x, y = pos
    
    # Calculate text bounding box
    bbox = draw.textbbox((x, y), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    # Draw background rectangle
    draw.rectangle(
        (
            x - padding,
            y - padding,
            x + text_width + padding,
            y + text_height + padding
        ),
        fill=bg_color
    )
    
    # Draw text (PIL uses RGB)
    pil_text_color = (text_color[2], text_color[1], text_color[0])
    draw.text((x, y), text, font=font, fill=pil_text_color)
    
    # Convert back to BGR
    image[:] = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

def non_max_suppression(detections, iou_threshold=0.3):
    """NMS for box detections"""
    if len(detections) == 0:
        return []
    
    detections = sorted(detections, key=lambda x: x["confidence"], reverse=True)
    keep = []
    
    while detections:
        current = detections.pop(0)
        keep.append(current)
        
        x1, y1, x2, y2 = current["bbox"]
        remaining = []
        
        for detection in detections:
            xx1, yy1, xx2, yy2 = detection["bbox"]
            
            # Calculate IoU
            ix1 = max(x1, xx1)
            iy1 = max(y1, yy1)
            ix2 = min(x2, xx2)
            iy2 = min(y2, yy2)
            
            inter_width = max(0, ix2 - ix1)
            inter_height = max(0, iy2 - iy1)
            inter_area = inter_width * inter_height
            
            box1_area = (x2 - x1) * (y2 - y1)
            box2_area = (xx2 - xx1) * (yy2 - yy1)
            union_area = box1_area + box2_area - inter_area
            
            if union_area <= 0:
                continue
            
            iou = inter_area / union_area
            
            if iou <= iou_threshold:
                remaining.append(detection)
        
        detections = remaining
    
    return keep

# ============================================================
# PERFORMANCE MONITOR
# ============================================================

class PerformanceMonitor:
    def __init__(self, window_size=30):
        self.fps_history = deque(maxlen=window_size)
        self.start_time = time.time()
        self.frame_count = 0
        self.processed_frames = 0
        
    def update(self):
        self.frame_count += 1
        self.processed_frames += 1
        
    def get_avg_fps(self):
        elapsed = time.time() - self.start_time
        if elapsed > 0:
            return self.processed_frames / elapsed
        return 0
    
    def log_status(self, num_boxes, run_ocr):
        progress = (self.frame_count / total_frames * 100) if total_frames > 0 else 0
        fps = self.get_avg_fps()
        print(f"Frame: {self.frame_count}/{total_frames} ({progress:.1f}%) | "
              f"FPS: {fps:.2f} | Boxes: {num_boxes} | OCR: {'YES' if run_ocr else 'Cached'}")

# ============================================================
# OPEN VIDEO
# ============================================================

print("\nOpening video...")
cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

# Get video properties
fps = cap.get(cv2.CAP_PROP_FPS) or 30
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Video FPS: {fps:.2f}")
print(f"Resolution: {frame_width} x {frame_height}")
print(f"Total frames: {total_frames}")
print(f"Duration: {total_frames / fps:.2f} sec")

# ============================================================
# VIDEO WRITER
# ============================================================

print(f"\nOutput video: {OUTPUT_VIDEO_PATH}")

# Try MJPG first, fallback to XVID
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))

if not out.isOpened():
    print("MJPG failed, trying XVID...")
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))

if not out.isOpened():
    raise RuntimeError("Could not create output video")

# ============================================================
# MAIN PROCESSING
# ============================================================

frame_number = 0
last_ocr_results = []
last_ocr_frame = -999999
monitor = PerformanceMonitor()

print("\nStarting processing...\n")

try:
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("\nEnd of video")
            break
        
        frame_number += 1
        monitor.update()
        
        # Rotate if needed (optional)
        # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        
        display_image = frame.copy()
        current_height, current_width = frame.shape[:2]
        
        # ====================================================
        # YOLO DETECTION - BOXES ONLY
        # ====================================================
        
        with torch.inference_mode():
            results = model(
                frame,
                verbose=False,
                device=device,
                imgsz=640,
                classes=[BOX_CLASS_ID],  # Only detect boxes
                conf=MIN_BOX_CONFIDENCE,
                iou=BOX_NMS_IOU
            )
        
        detections = results[0].boxes
        box_detections = []
        
        if len(detections) > 0:
            cls_ids = detections.cls.detach().cpu().numpy().astype(np.int32)
            confs = detections.conf.detach().cpu().numpy()
            boxes = detections.xyxy.detach().cpu().numpy().astype(np.int32)
            
            for i in range(len(detections)):
                if cls_ids[i] != BOX_CLASS_ID:
                    continue
                
                confidence = float(confs[i])
                if confidence < MIN_BOX_CONFIDENCE:
                    continue
                
                x1, y1, x2, y2 = boxes[i]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(current_width, x2)
                y2 = min(current_height, y2)
                
                if x2 <= x1 or y2 <= y1:
                    continue
                
                box_detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": confidence
                })
        
        # Apply NMS
        box_detections = non_max_suppression(box_detections, BOX_NMS_IOU)
        
        # ====================================================
        # OCR PROCESSING (CACHED)
        # ====================================================
        
        run_ocr = (
            frame_number - last_ocr_frame >= OCR_EVERY_N_FRAMES
            and len(box_detections) > 0
        )
        
        if run_ocr:
            current_ocr_results = []
            
            for box_index, box in enumerate(box_detections):
                x1, y1, x2, y2 = box["bbox"]
                
                # ROI with padding
                box_width = x2 - x1
                box_height = y2 - y1
                
                pad_x = int(box_width * OCR_ROI_PADDING)
                pad_y = int(box_height * OCR_ROI_PADDING)
                
                roi_x1 = max(0, x1 - pad_x)
                roi_y1 = max(0, y1 - pad_y)
                roi_x2 = min(current_width, x2 + pad_x)
                roi_y2 = min(current_height, y2 + pad_y)
                
                box_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                
                if box_roi.size == 0:
                    continue
                
                # Upscale for better OCR
                box_roi_upscaled = cv2.resize(
                    box_roi, None,
                    fx=OCR_SCALE,
                    fy=OCR_SCALE,
                    interpolation=cv2.INTER_CUBIC
                )
                
                # EasyOCR
                ocr_results = reader.readtext(
                    box_roi_upscaled,
                    detail=1,
                    paragraph=False,
                    text_threshold=0.4,
                    low_text=0.3,
                    link_threshold=0.3,
                    mag_ratio=1.5
                )
                
                for bbox, text, ocr_conf in ocr_results:
                    if ocr_conf < MIN_OCR_CONFIDENCE:
                        continue
                    
                    # Convert coordinates back to original frame
                    points = np.array(bbox, dtype=np.float32)
                    points /= OCR_SCALE
                    points[:, 0] += roi_x1
                    points[:, 1] += roi_y1
                    points = points.astype(np.int32)
                    
                    current_ocr_results.append({
                        "box_index": box_index,
                        "text": text,
                        "confidence": float(ocr_conf),
                        "points": points
                    })
            
            # Update cache
            last_ocr_results = current_ocr_results
            last_ocr_frame = frame_number
        
        # ====================================================
        # DRAW BOXES
        # ====================================================
        
        for box_index, box in enumerate(box_detections):
            x1, y1, x2, y2 = box["bbox"]
            confidence = box["confidence"]
            
            # Draw box (blue)
            cv2.rectangle(
                display_image,
                (x1, y1),
                (x2, y2),
                (255, 0, 0),
                3
            )
            
            # Draw ROI rectangle (yellow) when OCR runs
            if run_ocr:
                box_width = x2 - x1
                box_height = y2 - y1
                pad_x = int(box_width * OCR_ROI_PADDING)
                pad_y = int(box_height * OCR_ROI_PADDING)
                
                roi_x1 = max(0, x1 - pad_x)
                roi_y1 = max(0, y1 - pad_y)
                roi_x2 = min(current_width, x2 + pad_x)
                roi_y2 = min(current_height, y2 + pad_y)
                
                cv2.rectangle(
                    display_image,
                    (roi_x1, roi_y1),
                    (roi_x2, roi_y2),
                    (0, 255, 255),
                    2
                )
            
            # Box label
            box_label = f"Box {box_index} [{confidence:.2f}]"
            draw_text_with_background(
                display_image,
                box_label,
                (x1, max(y1 - 35, 30)),
                font_size=28,
                text_color=(255, 0, 0),
                bg_color=(255, 255, 255),
                padding=5
            )
        
        # ====================================================
        # DRAW OCR RESULTS
        # ====================================================
        
        for ocr_result in last_ocr_results:
            points = ocr_result["points"]
            text = ocr_result["text"]
            confidence = ocr_result["confidence"]
            
            # OCR bounding box (green)
            cv2.polylines(
                display_image,
                [points],
                isClosed=True,
                color=(0, 255, 0),
                thickness=2
            )
            
            # OCR label
            text_x = int(points[:, 0].min())
            text_y = int(points[:, 1].min())
            ocr_label = f"{text} ({confidence * 100:.1f}%)"
            
            draw_text_with_background(
                display_image,
                ocr_label,
                (text_x, max(text_y - 30, 20)),
                font_size=24,
                text_color=(0, 0, 255),
                bg_color=(255, 255, 255),
                padding=4
            )
        
        # ====================================================
        # OVERLAY INFORMATION
        # ====================================================
        
        # Frame number
        frame_label = f"Frame: {frame_number}/{total_frames}"
        draw_text_with_background(
            display_image,
            frame_label,
            (20, 30),
            font_size=24,
            text_color=(0, 0, 0),
            bg_color=(255, 255, 255),
            padding=5
        )
        
        # FPS
        fps_label = f"FPS: {monitor.get_avg_fps():.1f}"
        draw_text_with_background(
            display_image,
            fps_label,
            (20, 70),
            font_size=24,
            text_color=(0, 0, 0),
            bg_color=(255, 255, 255),
            padding=5
        )
        
        # OCR status
        if run_ocr:
            status = "OCR: RUNNING"
            status_color = (0, 150, 0)
        else:
            status = f"OCR: Cached (every {OCR_EVERY_N_FRAMES} frames)"
            status_color = (100, 100, 0)
        
        draw_text_with_background(
            display_image,
            status,
            (20, 110),
            font_size=22,
            text_color=status_color,
            bg_color=(255, 255, 255),
            padding=5
        )
        
        # Number of boxes
        box_count_label = f"Boxes detected: {len(box_detections)}"
        draw_text_with_background(
            display_image,
            box_count_label,
            (20, 150),
            font_size=22,
            text_color=(0, 0, 255),
            bg_color=(255, 255, 255),
            padding=5
        )
        
        # ====================================================
        # WRITE OUTPUT
        # ====================================================
        
        out.write(display_image)
        
        # ====================================================
        # DISPLAY
        # ====================================================
        
        if SHOW_VIDEO:
            display_frame = cv2.resize(
                display_image,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT),
                interpolation=cv2.INTER_AREA
            )
            cv2.imshow(DISPLAY_WINDOW_NAME, display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\nProcessing stopped by user")
                break
        
        # ====================================================
        # PROGRESS LOGGING
        # ====================================================
        
        if frame_number % 30 == 0:
            monitor.log_status(len(box_detections), run_ocr)

except KeyboardInterrupt:
    print("\nInterrupted by user")

except Exception as e:
    print(f"\nError: {e}")
    import traceback
    traceback.print_exc()

finally:
    # ====================================================
    # CLEANUP
    # ====================================================
    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    
    # Final statistics
    elapsed = time.time() - monitor.start_time
    avg_fps = monitor.processed_frames / elapsed if elapsed > 0 else 0
    
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Processed frames: {monitor.processed_frames}")
    print(f"Elapsed time: {elapsed:.1f}s")
    print(f"Average FPS: {avg_fps:.2f}")
    print(f"Output video: {OUTPUT_VIDEO_PATH}")
    print("=" * 60)