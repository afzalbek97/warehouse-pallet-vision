#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
FAST PALLET DETECTION + KOREAN OCR VIDEO PIPELINE

Main optimizations:

1. TensorRT YOLO engine
2. YOLO only every N frames
3. Reuse previous pallet detections
4. EasyOCR only every N frames
5. Reuse previous OCR results
6. ONE PIL conversion per frame
7. No PIL conversion inside OCR loop
8. Fixed TensorRT input = 640
9. Optional video display
10. Optional video writing
11. Lightweight drawing
12. Correct dimensions after rotation
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "pipeline"))  # shared camera_config
from camera_config import camera_url

# ============================================================
# THREAD SETTINGS
# ============================================================

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

# ============================================================
# IMPORTS
# ============================================================

import cv2
import numpy as np
import torch
import easyocr
import time

from ultralytics import YOLO

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {

    # --------------------------------------------------------
    # VIDEO
    # --------------------------------------------------------

    "video_path":
        camera_url("ELEVATOR_OCR0"),

    # Example file:
    # "video_path":
    #     "data/video.avi",

    "rotate_video": True,

    "rotation":
        cv2.ROTATE_90_CLOCKWISE,


    # --------------------------------------------------------
    # YOLO
    # --------------------------------------------------------

    "model_path":
        "models/Pallet_count_elev_27_July_2026.engine",

    # IMPORTANT:
    # Your TensorRT engine requires 640x640.

    "yolo_imgsz": 640,

    # Run YOLO every N frames.
    #
    # 1 = maximum detection accuracy
    # 2 = much faster
    # 3 = even faster

    "yolo_every_n_frames": 2,

    "pallet_confidence": 0.40,

    "pallet_nms_iou": 0.30,


    # --------------------------------------------------------
    # OCR
    # --------------------------------------------------------

    "ocr_every_n_frames": 30,

    "min_ocr_confidence": 0.25,

    "ocr_roi_padding": 0.10,

    "ocr_scale": 2.0,


    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    "show_video": True,

    "display_width": 1280,

    "display_height": 720,


    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    "save_video": True,

    "output_dir":
        "Prediction_outputs/nvr/hikvision/OCR/ocr0",

    "resize_output": False,

    "output_width": 1280,

    "output_height": 720,
}


# ============================================================
# CLASS SETTINGS
# ============================================================

CLASS_NAMES = [
    "box",
    "pallet",
    "Label",
    "Forklift"
]

PALLET_CLASS_ID = CLASS_NAMES.index("pallet")


# ============================================================
# DEVICE
# ============================================================

device = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print("=" * 60)
print("SYSTEM")
print("=" * 60)

print(
    f"Device: {device}"
)

if device == "cuda":

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "CUDA:",
        torch.version.cuda
    )


# ============================================================
# FONT
# ============================================================

FONT_CACHE = {}

FONT_PATHS = [

    # Windows
    r"C:\Windows\Fonts\malgun.ttf",

    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",

    # Linux alternative
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",

    # macOS
    "/System/Library/Fonts/PingFang.ttc",
]


def find_font():

    for path in FONT_PATHS:

        if os.path.exists(path):

            print(
                f"Korean font: {path}"
            )

            return path

    raise FileNotFoundError(
        "Korean font not found. "
        "Install Noto Sans CJK or provide "
        "a valid Korean font path."
    )


KOREAN_FONT = find_font()


def get_font(size):

    if size not in FONT_CACHE:

        FONT_CACHE[size] = (
            ImageFont.truetype(
                KOREAN_FONT,
                size
            )
        )

    return FONT_CACHE[size]


# ============================================================
# DRAW ALL TEXT USING ONE PIL CONVERSION
# ============================================================

def draw_all_text(
    image,
    text_items
):

    """
    Draw all text in ONE PIL conversion.

    This is much faster than converting
    OpenCV -> PIL for every label.
    """

    if not text_items:

        return image

    rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    pil_image = Image.fromarray(rgb)

    draw = ImageDraw.Draw(
        pil_image
    )

    for item in text_items:

        text = item["text"]

        x, y = item["position"]

        font_size = item.get(
            "font_size",
            20
        )

        text_color = item.get(
            "text_color",
            (255, 0, 0)
        )

        bg_color = item.get(
            "bg_color",
            (255, 255, 255)
        )

        padding = item.get(
            "padding",
            4
        )

        font = get_font(
            font_size
        )

        bbox = draw.textbbox(
            (x, y),
            text,
            font=font
        )

        text_width = (
            bbox[2] -
            bbox[0]
        )

        text_height = (
            bbox[3] -
            bbox[1]
        )

        # PIL RGB
        pil_bg = (
            bg_color[2],
            bg_color[1],
            bg_color[0]
        )

        pil_color = (
            text_color[2],
            text_color[1],
            text_color[0]
        )

        draw.rectangle(
            (
                x - padding,
                y - padding,

                x +
                text_width +
                padding,

                y +
                text_height +
                padding
            ),

            fill=pil_bg
        )

        draw.text(
            (x, y),
            text,
            font=font,
            fill=pil_color
        )

    return cv2.cvtColor(
        np.asarray(pil_image),
        cv2.COLOR_RGB2BGR
    )


# ============================================================
# FAST NMS
# ============================================================

def non_max_suppression(
    detections,
    iou_threshold=0.30
):

    if len(detections) <= 1:

        return detections

    detections = sorted(
        detections,
        key=lambda x:
            x["confidence"],
        reverse=True
    )

    keep = []

    while detections:

        current = detections.pop(0)

        keep.append(
            current
        )

        cx1, cy1, cx2, cy2 = (
            current["bbox"]
        )

        current_area = (
            (cx2 - cx1) *
            (cy2 - cy1)
        )

        remaining = []

        for detection in detections:

            x1, y1, x2, y2 = (
                detection["bbox"]
            )

            ix1 = max(
                cx1,
                x1
            )

            iy1 = max(
                cy1,
                y1
            )

            ix2 = min(
                cx2,
                x2
            )

            iy2 = min(
                cy2,
                y2
            )

            iw = max(
                0,
                ix2 - ix1
            )

            ih = max(
                0,
                iy2 - iy1
            )

            intersection = (
                iw * ih
            )

            detection_area = (
                (x2 - x1) *
                (y2 - y1)
            )

            union = (
                current_area +
                detection_area -
                intersection
            )

            if union <= 0:

                continue

            overlap = (
                intersection /
                union
            )

            if overlap <= iou_threshold:

                remaining.append(
                    detection
                )

        detections = remaining

    return keep


# ============================================================
# OUTPUT FILENAME
# ============================================================

def get_output_filename(
    output_dir
):

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    date = datetime.now().strftime(
        "%Y-%m-%d"
    )

    counter = 0

    while True:

        if counter == 0:

            filename = (
                f"Pred_hikvision_"
                f"{date}.avi"
            )

        else:

            filename = (
                f"Pred_hikvision_"
                f"{date}_{counter}.avi"
            )

        path = os.path.join(
            output_dir,
            filename
        )

        if not os.path.exists(path):

            return path

        counter += 1


# ============================================================
# LOAD YOLO
# ============================================================

print()
print("=" * 60)
print("LOADING YOLO")
print("=" * 60)

model = YOLO(
    CONFIG["model_path"]
)

print(
    "YOLO loaded."
)


# ============================================================
# LOAD OCR
# ============================================================

print()
print("=" * 60)
print("LOADING EASY OCR")
print("=" * 60)

reader = easyocr.Reader(
    ["ko", "en"],
    gpu=(
        device == "cuda"
    )
)

print(
    "EasyOCR loaded."
)


# ============================================================
# OPEN VIDEO
# ============================================================

print()
print("=" * 60)
print("OPENING VIDEO")
print("=" * 60)

cap = cv2.VideoCapture(
    CONFIG["video_path"]
)

if not cap.isOpened():

    raise RuntimeError(
        "Could not open video:\n"
        +
        CONFIG["video_path"]
    )


fps = cap.get(
    cv2.CAP_PROP_FPS
)

if fps <= 0:

    fps = 30


original_width = int(
    cap.get(
        cv2.CAP_PROP_FRAME_WIDTH
    )
)

original_height = int(
    cap.get(
        cv2.CAP_PROP_FRAME_HEIGHT
    )
)

total_frames = int(
    cap.get(
        cv2.CAP_PROP_FRAME_COUNT
    )
)


print(
    f"Input: "
    f"{original_width}x"
    f"{original_height}"
)

print(
    f"FPS: {fps:.2f}"
)

print(
    f"Frames: {total_frames}"
)


# ============================================================
# ROTATED DIMENSIONS
# ============================================================

if CONFIG["rotate_video"]:

    frame_width = original_height

    frame_height = original_width

else:

    frame_width = original_width

    frame_height = original_height


# ============================================================
# OUTPUT
# ============================================================

if CONFIG["resize_output"]:

    output_width = (
        CONFIG["output_width"]
    )

    output_height = (
        CONFIG["output_height"]
    )

else:

    output_width = frame_width

    output_height = frame_height


output_path = get_output_filename(
    CONFIG["output_dir"]
)


out = None


if CONFIG["save_video"]:

    print(
        f"Output: {output_path}"
    )

    # MJPG is simple and reliable.
    fourcc = cv2.VideoWriter_fourcc(
        *"MJPG"
    )

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (
            output_width,
            output_height
        )
    )

    if not out.isOpened():

        print(
            "MJPG failed."
        )

        fourcc = cv2.VideoWriter_fourcc(
            *"XVID"
        )

        out = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (
                output_width,
                output_height
            )
        )

    if not out.isOpened():

        raise RuntimeError(
            "Could not create "
            "VideoWriter."
        )


# ============================================================
# STATE
# ============================================================

frame_number = 0

processed_frames = 0

yolo_frames = 0

ocr_frames = 0

last_pallet_detections = []

last_ocr_results = []


# ============================================================
# TIMING
# ============================================================

start_time = time.perf_counter()

last_report_time = start_time

last_report_frame = 0


# ============================================================
# MAIN LOOP
# ============================================================

print()
print("=" * 60)
print("STARTING PROCESSING")
print("=" * 60)


try:

    while True:

        ret, frame = cap.read()

        if not ret:

            print(
                "End of video."
            )

            break


        frame_number += 1


        # ====================================================
        # ROTATE
        # ====================================================

        if CONFIG["rotate_video"]:

            frame = cv2.rotate(
                frame,
                CONFIG["rotation"]
            )


        current_height, current_width = (
            frame.shape[:2]
        )


        # ====================================================
        # YOLO
        # ====================================================

        run_yolo = (

            last_pallet_detections == []

            or

            frame_number %
            CONFIG["yolo_every_n_frames"]
            == 0
        )


        if run_yolo:

            yolo_frames += 1

            with torch.inference_mode():

                results = model(
                    frame,

                    verbose=False,

                    device=device,

                    # IMPORTANT:
                    # TensorRT engine is 640x640
                    imgsz=CONFIG[
                        "yolo_imgsz"
                    ],

                    classes=[
                        PALLET_CLASS_ID
                    ],

                    conf=CONFIG[
                        "pallet_confidence"
                    ],

                    iou=CONFIG[
                        "pallet_nms_iou"
                    ]
                )


            detections = (
                results[0].boxes
            )

            pallet_detections = []


            if len(detections) > 0:

                cls_ids = (
                    detections.cls
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int32)
                )

                confs = (
                    detections.conf
                    .detach()
                    .cpu()
                    .numpy()
                )

                boxes = (
                    detections.xyxy
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.int32)
                )


                for i in range(
                    len(detections)
                ):

                    if (
                        cls_ids[i]
                        != PALLET_CLASS_ID
                    ):

                        continue


                    confidence = float(
                        confs[i]
                    )


                    if (
                        confidence <
                        CONFIG[
                            "pallet_confidence"
                        ]
                    ):

                        continue


                    x1, y1, x2, y2 = (
                        boxes[i]
                    )


                    # IMPORTANT:
                    # dimensions are from
                    # rotated frame

                    x1 = max(
                        0,
                        x1
                    )

                    y1 = max(
                        0,
                        y1
                    )

                    x2 = min(
                        current_width,
                        x2
                    )

                    y2 = min(
                        current_height,
                        y2
                    )


                    if (
                        x2 <= x1
                        or
                        y2 <= y1
                    ):

                        continue


                    pallet_detections.append(
                        {
                            "bbox":
                                (
                                    x1,
                                    y1,
                                    x2,
                                    y2
                                ),

                            "confidence":
                                confidence
                        }
                    )


            pallet_detections = (
                non_max_suppression(
                    pallet_detections,
                    CONFIG[
                        "pallet_nms_iou"
                    ]
                )
            )


            last_pallet_detections = (
                pallet_detections
            )


        else:

            # Reuse last YOLO result
            pallet_detections = (
                last_pallet_detections
            )


        # ====================================================
        # OCR
        # ====================================================

        run_ocr = (

            len(pallet_detections)
            > 0

            and

            (
                frame_number %
                CONFIG[
                    "ocr_every_n_frames"
                ]
                == 0
            )
        )


        if run_ocr:

            ocr_frames += 1

            current_ocr_results = []


            for (
                pallet_index,
                pallet
            ) in enumerate(
                pallet_detections
            ):

                x1, y1, x2, y2 = (
                    pallet["bbox"]
                )


                pallet_width = (
                    x2 - x1
                )

                pallet_height = (
                    y2 - y1
                )


                pad_x = int(
                    pallet_width *
                    CONFIG[
                        "ocr_roi_padding"
                    ]
                )

                pad_y = int(
                    pallet_height *
                    CONFIG[
                        "ocr_roi_padding"
                    ]
                )


                roi_x1 = max(
                    0,
                    x1 - pad_x
                )

                roi_y1 = max(
                    0,
                    y1 - pad_y
                )

                roi_x2 = min(
                    current_width,
                    x2 + pad_x
                )

                roi_y2 = min(
                    current_height,
                    y2 + pad_y
                )


                roi = frame[
                    roi_y1:roi_y2,
                    roi_x1:roi_x2
                ]


                if roi.size == 0:

                    continue


                # =================================================
                # OCR UPSCALE
                # =================================================

                roi_upscaled = cv2.resize(
                    roi,
                    None,
                    fx=CONFIG[
                        "ocr_scale"
                    ],
                    fy=CONFIG[
                        "ocr_scale"
                    ],
                    interpolation=cv2.INTER_LINEAR
                )


                # =================================================
                # EASY OCR
                # =================================================

                ocr_results = reader.readtext(

                    roi_upscaled,

                    detail=1,

                    paragraph=False,

                    text_threshold=0.3,

                    low_text=0.2,

                    link_threshold=0.3,

                    mag_ratio=1.2
                )


                for (
                    bbox,
                    text,
                    ocr_conf
                ) in ocr_results:


                    if (
                        ocr_conf <
                        CONFIG[
                            "min_ocr_confidence"
                        ]
                    ):

                        continue


                    # ---------------------------------------------
                    # OCR coordinates
                    # ---------------------------------------------

                    points = np.array(
                        bbox,
                        dtype=np.float32
                    )


                    points /= CONFIG[
                        "ocr_scale"
                    ]


                    points[:, 0] += roi_x1

                    points[:, 1] += roi_y1


                    points = points.astype(
                        np.int32
                    )


                    current_ocr_results.append(
                        {
                            "pallet_index":
                                pallet_index,

                            "text":
                                text,

                            "confidence":
                                float(
                                    ocr_conf
                                ),

                            "points":
                                points
                        }
                    )


            last_ocr_results = (
                current_ocr_results
            )


        # ====================================================
        # DISPLAY IMAGE
        # ====================================================

        display_image = frame.copy()


        # ====================================================
        # DRAW PALLET BOXES
        # ====================================================

        text_items = []


        for (
            pallet_index,
            pallet
        ) in enumerate(
            pallet_detections
        ):

            x1, y1, x2, y2 = (
                pallet["bbox"]
            )

            confidence = (
                pallet["confidence"]
            )


            cv2.rectangle(

                display_image,

                (x1, y1),

                (x2, y2),

                (255, 0, 0),

                2
            )


            text_items.append(
                {
                    "text":
                        (
                            f"Pallet "
                            f"{pallet_index} "
                            f"[{confidence:.2f}]"
                        ),

                    "position":
                        (
                            x1,
                            max(
                                y1 - 28,
                                5
                            )
                        ),

                    "font_size":
                        20,

                    "text_color":
                        (
                            255,
                            0,
                            0
                        ),

                    "bg_color":
                        (
                            255,
                            255,
                            255
                        ),

                    "padding":
                        4
                }
            )


        # ====================================================
        # DRAW OCR BOXES
        # ====================================================

        for ocr_result in (
            last_ocr_results
        ):

            points = (
                ocr_result["points"]
            )

            text = (
                ocr_result["text"]
            )

            confidence = (
                ocr_result["confidence"]
            )


            cv2.polylines(

                display_image,

                [points],

                True,

                (0, 255, 0),

                2
            )


            text_x = int(
                points[:, 0].min()
            )

            text_y = int(
                points[:, 1].min()
            )


            text_items.append(
                {
                    "text":
                        (
                            f"{text} "
                            f"({confidence * 100:.0f}%)"
                        ),

                    "position":
                        (
                            text_x,
                            max(
                                text_y - 24,
                                5
                            )
                        ),

                    "font_size":
                        18,

                    "text_color":
                        (
                            0,
                            0,
                            255
                        ),

                    "bg_color":
                        (
                            255,
                            255,
                            255
                        ),

                    "padding":
                        3
                }
            )


        # ====================================================
        # ONE PIL CONVERSION
        # ====================================================

        display_image = draw_all_text(
            display_image,
            text_items
        )


        # ====================================================
        # FPS
        # ====================================================

        processed_frames += 1

        elapsed = (
            time.perf_counter()
            - start_time
        )

        current_fps = (
            processed_frames /
            elapsed
            if elapsed > 0
            else 0
        )


        cv2.putText(

            display_image,

            f"FPS: {current_fps:.1f}",

            (20, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            1.0,

            (0, 0, 255),

            2,

            cv2.LINE_AA
        )


        # ====================================================
        # OUTPUT
        # ====================================================

        if CONFIG["resize_output"]:

            output_frame = cv2.resize(

                display_image,

                (
                    output_width,
                    output_height
                ),

                interpolation=cv2.INTER_LINEAR
            )

        else:

            output_frame = display_image


        if (
            CONFIG["save_video"]
            and
            out is not None
        ):

            out.write(
                output_frame
            )


        # ====================================================
        # DISPLAY
        # ====================================================

        if CONFIG["show_video"]:

            display_frame = cv2.resize(

                display_image,

                (
                    CONFIG[
                        "display_width"
                    ],

                    CONFIG[
                        "display_height"
                    ]
                ),

                interpolation=cv2.INTER_LINEAR
            )


            cv2.imshow(
                "Pallet Detection + OCR",
                display_frame
            )


            key = (
                cv2.waitKey(1)
                & 0xFF
            )


            if key == ord("q"):

                print(
                    "\nStopped by user."
                )

                break


        # ====================================================
        # PERFORMANCE REPORT
        # ====================================================

        if (
            frame_number % 100
            == 0
        ):

            now = time.perf_counter()

            interval_time = (
                now -
                last_report_time
            )

            interval_frames = (
                frame_number -
                last_report_frame
            )

            interval_fps = (
                interval_frames /
                interval_time
                if interval_time > 0
                else 0
            )


            print(
                f"Frame "
                f"{frame_number} | "
                f"FPS "
                f"{interval_fps:.2f} | "
                f"YOLO "
                f"{yolo_frames} | "
                f"OCR "
                f"{ocr_frames} | "
                f"Pallets "
                f"{len(pallet_detections)}"
            )


            last_report_time = now

            last_report_frame = (
                frame_number
            )


finally:

    cap.release()


    if out is not None:

        out.release()


    cv2.destroyAllWindows()


# ============================================================
# FINAL STATISTICS
# ============================================================

elapsed = (
    time.perf_counter()
    - start_time
)

average_fps = (
    processed_frames /
    elapsed
    if elapsed > 0
    else 0
)


print()
print("=" * 60)
print("PROCESSING COMPLETE")
print("=" * 60)

print(
    f"Frames read: "
    f"{frame_number}"
)

print(
    f"Frames processed: "
    f"{processed_frames}"
)

print(
    f"YOLO runs: "
    f"{yolo_frames}"
)

print(
    f"OCR runs: "
    f"{ocr_frames}"
)

print(
    f"Elapsed: "
    f"{elapsed:.2f} sec"
)

print(
    f"Average FPS: "
    f"{average_fps:.2f}"
)

if CONFIG["save_video"]:

    print(
        f"Output: "
        f"{output_path}"
    )

print("=" * 60)