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
model = YOLO('models/yolo26n_Pallet_count_img_01_Aug_2025.pt')#Pallet_count_coco_carton_mod_24_Aug_2025

# Define class names
CLASS_NAMES = ["box", "pallet"]  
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
#video_path = '260123_warehouse_AI_video/01.mp4'# 'InOut_video_7.mp4'#Dataset/In_Out_Pallet/Video_10 'Dataset/Videos/IMG_1577.MOV'#  # 
video_path = '260123_warehouse_AI_video/Warehouse/video_1.mp4'
cap = cv2.VideoCapture(video_path)

# Optional: save output
save_output = True
output_path = "output_video.avi"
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
    pallets = []

    for box in detections:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls_id == BOX_CLASS_ID:
            boxes.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))
        elif cls_id == PALLET_CLASS_ID:
            pallets.append((x1, y1, x2, y2))

    if len(pallets) == 0:
        pallets = [(0, 0, 2048, 2048)]

    filtered_pallets = non_max_suppression(pallets, iou_threshold=0.3)

    Pallet_num = 0
    for px1, py1, px2, py2 in filtered_pallets:
        pallet_boxes = []
        filtered_boxes = []

        overlay = image.copy()
        alpha = 0.1

        for (bx1, by1, bx2, by2), (cx, cy) in boxes:
            if px1 <= cx <= px2 and py1 <= cy <= py2:
                overlap = any(iou((bx1, by1, bx2, by2), fb) > 0.3 for fb in filtered_boxes)
                if not overlap:
                    filtered_boxes.append((bx1, by1, bx2, by2))
                    pallet_boxes.append((cx, cy))
                    color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1)
                    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                    cv2.circle(image, (cx, cy), 5, (0, 0, 255), -1)

        filtered_boxes = non_max_suppression(filtered_boxes, iou_threshold=0.3)
        pallet_boxes = [((bx1 + bx2) // 2, (by1 + by2) // 2) for (bx1, by1, bx2, by2) in filtered_boxes]

        centers = np.array(pallet_boxes)
        total_boxes = len(centers)
        if total_boxes == 0:
            continue

        x_coords = centers[:, 0].reshape(-1, 1)
        db = DBSCAN(eps=25, min_samples=2).fit(x_coords)
        labels = db.labels_
        label_counts = Counter(labels)
        valid_labels = [label for label, count in label_counts.items() if label != -1 and count >= 3]
        num_groups = len(valid_labels)

        groups = []
        for label in sorted(set(labels)):
            if label == -1:
                continue
            group = centers[labels == label]
            groups.append(group)

        group_sizes = [len(g) for g in groups]
        if not group_sizes:
            continue

        most_common_length, count = Counter(group_sizes).most_common(1)[0]
        rows = most_common_length
        cols = num_groups

        x_val = int((cols + 1) / 2)
        y_val = (cols + 1) - x_val
        calculated_total = rows * (x_val * y_val)

        if cols >= 2:
            draw_text_with_background(image, f"Index:{Pallet_num},Row:{rows},col:{cols}", (px1, py1 + 20))
            draw_text_with_background(image, f"Boxes: {calculated_total}", (px1, py1 + 50))
            cv2.rectangle(image, (px1, py1), (px2, py2), (255, 0, 0), 3)
            Pallet_num += 1

    # Display the frame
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
