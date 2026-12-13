"""
Offline OCR test against a saved recording.

Answers the question the project actually depends on and which has never
been measured: does OCR read the product labels well enough for the
catalogue matcher to identify them?

No cameras, no threads, no FastAPI. Just a video file in, a report out.

Usage:
    python tools/ocr_replay_test.py data/recordings/ocr.avi
    python tools/ocr_replay_test.py video.avi --every 30 --max-frames 200
    python tools/ocr_replay_test.py video.avi --save-crops   # dump OCR ROIs for inspection
"""

import os
import cv2
import json
import argparse
import numpy as np
from collections import Counter
from datetime import datetime

from ultralytics import YOLO
import easyocr

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
from product_matcher import ProductCatalogue, resolve, filter_relevant


YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "models/pallet_box_detector.engine")
PRODUCTS_JSON = os.environ.get("PRODUCTS_JSON", "config/products.json")

MIN_OCR_CONFIDENCE = 0.25
OCR_ROI_PADDING = 0.10
OCR_SCALE = 2.0
# Detector classes whose boxes are sent to OCR (comma-separated, case-insensitive).
# Default "box"; a label-detecting model can pass e.g. "a_label,q_label_a4".
ROI_CLASSES = {c.strip().lower() for c in
               os.environ.get("OCR_ROI_CLASSES", "box").split(",") if c.strip()}

CROP_DIR = "ocr_test_crops"


def preprocess_red_clahe(bgr):
    """
    Red channel plus CLAHE.

    Brown cardboard is bright in red while black ink stays dark, giving
    better contrast than BGR2GRAY, which averages the brown toward the ink.
    White labels work in red too, so one path covers both surfaces.
    """
    red = bgr[:, :, 2]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(red)


def sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def detect_boxes(frame, model):
    resized = cv2.resize(frame, (640, 640))
    result = model(resized, verbose=False)[0]

    if result.boxes is None:
        return []

    boxes = []
    for box in result.boxes:
        cls_id = int(box.cls[0].item())
        if result.names.get(cls_id, "").lower() not in ROI_CLASSES:
            continue
        boxes.append(tuple(map(int, box.xyxy[0])))

    return boxes


def ocr_frame(frame, boxes, reader, scale_x, scale_y,
              preprocess=False, save_crops=False, tag=""):
    """Run OCR over each detected box ROI. Returns list of (text, conf)."""
    out = []
    frame_h, frame_w = frame.shape[:2]

    for index, (bx1, by1, bx2, by2) in enumerate(boxes):
        x1 = max(0, min(frame_w, int(bx1 * scale_x)))
        y1 = max(0, min(frame_h, int(by1 * scale_y)))
        x2 = max(0, min(frame_w, int(bx2 * scale_x)))
        y2 = max(0, min(frame_h, int(by2 * scale_y)))

        if x2 <= x1 or y2 <= y1:
            continue

        pad_x = int((x2 - x1) * OCR_ROI_PADDING)
        pad_y = int((y2 - y1) * OCR_ROI_PADDING)

        roi = frame[max(0, y1 - pad_y):min(frame_h, y2 + pad_y),
                    max(0, x1 - pad_x):min(frame_w, x2 + pad_x)]

        if roi.size == 0:
            continue

        upscaled = cv2.resize(roi, None, fx=OCR_SCALE, fy=OCR_SCALE,
                              interpolation=cv2.INTER_CUBIC)

        ocr_input = preprocess_red_clahe(upscaled) if preprocess else upscaled

        if save_crops:
            os.makedirs(CROP_DIR, exist_ok=True)
            cv2.imwrite(f"{CROP_DIR}/{tag}_roi{index}.jpg", ocr_input)

        results = reader.readtext(
            ocr_input, detail=1, paragraph=False,
            text_threshold=0.4, low_text=0.3,
            link_threshold=0.3, mag_ratio=1.5,
        )

        for _, text, conf in results:
            if conf >= MIN_OCR_CONFIDENCE:
                out.append((text, float(conf)))

    return out


def ocr_whole_frame(frame, reader, preprocess=False,
                    save_crops=False, tag=""):
    """
    OCR the entire frame.

    Used when YOLO finds no boxes. Without this the pipeline reports "no
    text" for a frame that plainly contains a readable label, because OCR
    is only ever given regions YOLO nominated — a detection miss looks
    identical to an OCR failure.
    """
    ocr_input = preprocess_red_clahe(frame) if preprocess else frame

    if save_crops:
        os.makedirs(CROP_DIR, exist_ok=True)
        cv2.imwrite(f"{CROP_DIR}/{tag}_fullframe.jpg", ocr_input)

    results = reader.readtext(
        ocr_input, detail=1, paragraph=False,
        text_threshold=0.4, low_text=0.3,
        link_threshold=0.3, mag_ratio=1.5,
    )

    return [(text, float(conf)) for _, text, conf in results
            if conf >= MIN_OCR_CONFIDENCE]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--every", type=int, default=30,
                        help="Process every Nth frame")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many processed frames (0 = all)")
    parser.add_argument("--preprocess", action="store_true",
                        help="Apply red-channel + CLAHE before OCR")
    parser.add_argument("--save-crops", action="store_true",
                        help="Write OCR ROIs to disk for visual inspection")
    parser.add_argument("--report", default="ocr_test_report.json")
    parser.add_argument("--start", type=float, default=0.0,
                        help="Skip to this many seconds before processing")
    parser.add_argument("--full-frame", action="store_true",
                        help="OCR the whole frame instead of YOLO box ROIs")
    parser.add_argument("--no-fallback", action="store_true",
                        help="Disable whole-frame OCR when YOLO finds nothing")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"[ERROR] Not found: {args.video}")
        return

    catalogue = None
    if os.path.exists(PRODUCTS_JSON):
        catalogue = ProductCatalogue.from_json(PRODUCTS_JSON)
        print(f"[INFO] Catalogue: {len(catalogue.items)} items")
    else:
        print(f"[WARN] {PRODUCTS_JSON} missing — matching will be skipped")

    print(f"[INFO] Loading YOLO: {YOLO_MODEL_PATH}")
    model = YOLO(YOLO_MODEL_PATH)

    print("[INFO] Loading EasyOCR...")
    reader = easyocr.Reader(["ko", "en"], gpu=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[ERROR] Could not open {args.video}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = total / fps if fps else 0

    print(f"[INFO] {args.video}: {width}x{height}, {total} frames, "
          f"{fps:.1f} fps, {duration:.0f}s")
    print(f"[INFO] Processing every {args.every}th frame")

    if args.start > 0:
        skip_to = int(args.start * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, skip_to)
        print(f"[INFO] Starting at {args.start:.0f}s (frame {skip_to})")

    if args.full_frame:
        print("[INFO] Whole-frame OCR (YOLO box detection skipped)")

    print()

    scale_x, scale_y = width / 640.0, height / 640.0

    frame_index = int(args.start * fps) if args.start > 0 else 0
    processed = 0
    frames_with_boxes = 0
    frames_with_text = 0
    fallback_used = 0
    last_frame_seen = frame_index

    all_texts = []
    per_frame = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_index += 1
        last_frame_seen = frame_index

        if frame_index % args.every != 0:
            continue

        processed += 1
        if args.max_frames and processed > args.max_frames:
            break

        boxes = [] if args.full_frame else detect_boxes(frame, model)

        if boxes:
            frames_with_boxes += 1
            texts = ocr_frame(frame, boxes, reader, scale_x, scale_y,
                              preprocess=args.preprocess,
                              save_crops=args.save_crops,
                              tag=f"f{frame_index:06d}")
        elif args.full_frame or not args.no_fallback:
            # YOLO found nothing. Read the whole frame rather than
            # reporting no text — a detection miss and an OCR failure look
            # identical otherwise, and they need different fixes.
            texts = ocr_whole_frame(frame, reader,
                                    preprocess=args.preprocess,
                                    save_crops=args.save_crops,
                                    tag=f"f{frame_index:06d}")
            if texts and not args.full_frame:
                fallback_used += 1
        else:
            texts = []

        if texts:
            frames_with_text += 1
            all_texts.extend(t for t, _ in texts)

        per_frame.append({
            "frame": frame_index,
            "time_sec": round(frame_index / fps, 1),
            "sharpness": round(sharpness(frame), 1),
            "boxes": len(boxes),
            "texts": [t for t, _ in texts],
        })

        if texts:
            preview = " | ".join(t for t, _ in texts[:5])
            marker = "" if boxes else "  [full-frame]"
            print(f"  {frame_index / fps:6.1f}s  boxes={len(boxes):2d}  "
                  f"{preview[:60]}{marker}")

    cap.release()

    # ---------------- report ----------------

    print("\n" + "=" * 66)
    print("OCR TEST REPORT")
    print("=" * 66)

    covered = last_frame_seen / fps if fps else 0
    print(f"Video length          : {duration:.0f}s ({total} frames)")
    print(f"Actually read up to   : {covered:.0f}s (frame {last_frame_seen})")

    if total and last_frame_seen < total * 0.9:
        print("  ^ WARNING: the file ended early. The reader stopped well")
        print("    before the end, so later footage was never examined.")
        print("    Try re-encoding:  ffmpeg -i in.avi -c:v libx264 out.mp4")

    print(f"Frames processed      : {processed}")
    print(f"Frames with boxes     : {frames_with_boxes} "
          f"({100 * frames_with_boxes / max(processed, 1):.0f}%)")
    print(f"Frames with any text  : {frames_with_text} "
          f"({100 * frames_with_text / max(processed, 1):.0f}%)")

    if fallback_used:
        print(f"Text found ONLY by whole-frame fallback: {fallback_used} frames")
        print("  ^ YOLO missed boxes the label was actually on. The OCR is")
        print("    working; the box detector is what needs attention.")

    print(f"Total text fragments  : {len(all_texts)}")

    if not all_texts:
        print("\nNo text recognised at all.")
        print("Check: is the label in frame, is focus correct, is the")
        print("image bright enough? Rerun with --save-crops and look at")
        print(f"{CROP_DIR}/ to see exactly what OCR was given.")
        return

    print("\nMost frequent fragments:")
    for text, count in Counter(all_texts).most_common(15):
        print(f"  {count:4d}x  {text}")

    if catalogue is not None:
        candidates, dropped = filter_relevant(all_texts, catalogue)

        print(f"\nAfter filtering: {len(candidates)} candidates, "
              f"{len(dropped)} dropped as static or irrelevant")

        if candidates:
            print("\nCandidates:")
            for text, count in Counter(candidates).most_common(10):
                print(f"  {count:4d}x  {text}")

        result = resolve(all_texts, catalogue)

        print("\n" + "-" * 66)
        print(f"VERDICT : {result['verdict']}")
        print(f"CODE    : {result.get('code')}")
        print(f"NAME    : {result.get('name')}")
        print(f"SCORE   : {result.get('score')}")
        if result.get("alternatives"):
            print(f"ALT     : {result['alternatives']}")
        print("-" * 66)

        if result["verdict"] == "reject":
            print("\nNothing matched the catalogue. Either the label was not")
            print("readable, or it is not one of the known products.")
            print("Compare the fragments above against the product catalogue.")

    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump({
            "video": args.video,
            "generated": datetime.now().isoformat(),
            "resolution": [width, height],
            "frames_processed": processed,
            "frames_with_boxes": frames_with_boxes,
            "frames_with_text": frames_with_text,
            "per_frame": per_frame,
        }, fh, ensure_ascii=False, indent=2)

    print(f"\nDetail written to {args.report}")


if __name__ == "__main__":
    main()
