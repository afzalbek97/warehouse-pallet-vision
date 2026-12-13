from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import warnings
import logging
import random
import torch
import sys
import cv2
import os

# Check GPU availability
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# Load YOLOv10/11 model
model = YOLO('models/Pallet_count_label_coco_carton_mod_02_Sep_2025.pt') # Package_and_label_detection_01_Sep_2025 Pallet_count_label_coco_carton_mod_02_Sep_2025

# Define class names
CLASS_NAMES =  ['0', '1', 'Box', 'Box_broken', 'Boxes', 'Cardboard', 'Cardboards', 'Open_package', 'Package', 'Parcel', 'Tekscan box', 'backpack', 'bench', 'bicycle', 'box', 'boxes', 'brownbox', 'car', 'cardboard', 'damaged box', 'flyer', 'food box', 'good-parcel', 'handbag', 'label', 'motorbike', 'motorcycle', 'opened_box', 'other', 'p1', 'package', 'packagetrack_idkeyframe', 'parcel', 'person', 'present_box', 'refrigerator', 'suitcase', 'truck']
CLASS_NAMES = ["box", "pallet", "Label"]

# Load an image
#img_path = "Dataset/images/IMG_1673.HEIC_compressed.JPEG"  # Test_img_ocr jpg Change to your image path
img_path = 'Test_img_ocr/08.jpg'  # Use your image path
print('img_path:', img_path)
image = cv2.imread(img_path)
image = cv2.resize(image, (640, 640))

# Run inference
results = model(image)[0]
detections = results.boxes

# Draw detections
for box in detections:
    x1, y1, x2, y2 = map(int, box.xyxy[0])  # Bounding box coordinates
    conf = float(box.conf[0])               # Confidence score
    cls_id = int(box.cls[0])                # Class ID

    #print(f"cls_id:{cls_id}")
    # Get class name
    class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"Class {cls_id}"
    if class_name == "Label" and conf >=0.6:#
        # Set color and label
        color = (0, 255, 0)  # Green box
        label = f"{class_name} {conf:.2f}"

        print(f"conf:{conf:.2f}")
        # Draw rectangle and label on image
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

# Convert BGR to RGB for plotting
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Show image with detections
plt.figure(figsize=(10, 10))
plt.imshow(image_rgb)
plt.axis('off')
plt.title("Detections")
plt.show()
'''
# Optionally save output
output_path = "output/Com_detected.jpg"
os.makedirs(os.path.dirname(output_path), exist_ok=True)
cv2.imwrite(output_path, image)
print(f"Saved detected image to: {output_path}")
'''