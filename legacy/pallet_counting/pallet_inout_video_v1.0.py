import cv2
import os
import torch
import numpy as np
import random
from collections import Counter
from sklearn.cluster import DBSCAN
from ultralytics import YOLO
import matplotlib.pyplot as plt

# Use GPU if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Load YOLO model
model = YOLO('models/Pallet_count_label_coco_carton_mod_02_Sep_2025.pt')

# Define class names
CLASS_NAMES = ["box", "pallet","Label"]  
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

# Open video file
video_path = 'InOut/input_videos/InOut_long_video.mp4' 
cap = cv2.VideoCapture(video_path)

# Optional: save output
save_output = True
output_path = "InOut/output_videos/output_video.avi"
if save_output:
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    fps = cap.get(cv2.CAP_PROP_FPS)
    out = cv2.VideoWriter(output_path, fourcc, fps, (640, 640))

frame_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    # Optional: skip frames (e.g., process every 5th frame)
    if frame_count % 1 != 0:
        continue

    image = cv2.resize(frame, (640, 640))
    results = model(image, verbose=False)[0]
    detections = results.boxes

    boxes = []
    for box in detections:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls_id == BOX_CLASS_ID:
            boxes.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))

    overlay = image.copy()
    alpha = 0.1

    for (bx1, by1, bx2, by2), (cx, cy) in boxes:
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1)
        cv2.rectangle(image, (bx1, by1), (bx2, by2), (255, 0, 0), 3)
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        cv2.circle(image, (cx, cy), 5, (0, 0, 255), -1)

        
    cv2.imshow("Pallet Box Count", image)

    # Save to video if enabled
    if save_output:
        out.write(image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
if save_output:
    out.release()
cv2.destroyAllWindows()
