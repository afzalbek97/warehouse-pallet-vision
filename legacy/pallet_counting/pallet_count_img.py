import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter
from sklearn.cluster import DBSCAN

# -*- coding: utf-8 -*-

'''
If you got error please run :
iconv -f ISO-8859-1 -t UTF-8 Pallet_count.py -o tmp.py && mv tmp.py Pallet_count.py
'''
######################################################################################################################
# iconv -f ISO-8859-1 -t UTF-8 Pallet_count.py -o tmp.py && mv tmp.py Pallet_count.py&&clear&&python Pallet_count.py #
######################################################################################################################

from sklearn.cluster   import DBSCAN, AgglomerativeClustering,KMeans
from sklearn.neighbors import KernelDensity
from sklearn.mixture   import GaussianMixture
from scipy.signal  import find_peaks
from scipy.spatial import distance
from ultralytics   import   YOLO
import matplotlib.pyplot as plt
import numpy as np
import warnings
import logging
import random
import torch
import sys
import cv2
import os

os.environ["OMP_NUM_THREADS"] = "1"

# Check GPU availability
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# Load YOLOv10/11 model
model = YOLO('models/Pallet_count_coco_carton_mod_24_Aug_2025.pt')

# Define class names
CLASS_NAMES = ["box", "pallet"]  
BOX_CLASS_ID = CLASS_NAMES.index("box")
PALLET_CLASS_ID = CLASS_NAMES.index("pallet")

# Load an image
img_path = "Test_img/g01.png" # 00002111 Com 103 Com1 0000781 0000501
print('img_path:',img_path)
image = cv2.imread(img_path) #  net33 0000211 1031 net1902 000053 0000501 jpg JPEG
image = cv2.resize(image, (640, 640))

# Run inference
results = model(image, verbose=False)[0]
detections = results.boxes
# Separate detections
boxes = []; pallets = []

for box in detections:
    cls_id = int(box.cls[0].item())
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    if cls_id == BOX_CLASS_ID     : boxes.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))  # (bbox, center)
    elif cls_id == PALLET_CLASS_ID: pallets.append((x1, y1, x2, y2))

if len(pallets)==0 :
    pallets= [(0, 0, 2048, 2048)]

def count_lines(coords, axis=0, threshold=30):
    coords = sorted(coords, key=lambda c: c[axis])
    lines = []
    current_line = [coords[0][axis]]
    for c in coords[1:]:
        if abs(c[axis] - current_line[-1]) <= threshold:
            current_line.append(c[axis])
        else:
            lines.append(np.mean(current_line))
            current_line = [c[axis]]
    lines.append(np.mean(current_line))
    return len(lines)

def iou(box1, box2):
    """Compute Intersection over Union of two boxes"""
    x1 , y1 , x2 , y2  = box1
    xx1, yy1, xx2, yy2 = box2
    xi1 = max(x1, xx1);    yi1 = max(y1, yy1)
    xi2 = min(x2, xx2);    yi2 = min(y2, yy2)
    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    box1_area = (x2  - x1 ) * (y2  - y1 )
    box2_area = (xx2 - xx1) * (yy2 - yy1)
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def non_max_suppression(bboxes, iou_threshold=0.5):
    """Remove overlapping boxes"""
    bboxes = np.array(bboxes, dtype=float)
    keep = []
    while len(bboxes) > 0:
        current = bboxes[0]
        keep.append(current)
        rest = bboxes[1:]
        new_rest = []
        for box in rest:
            if iou(current.tolist(), box.tolist()) <= iou_threshold:
                new_rest.append(box)
        bboxes = np.array(new_rest)
    return [b.astype(int) for b in keep]

def draw_text_with_background(image, text, pos, font=cv2.FONT_HERSHEY_DUPLEX, font_scale=0.7, text_color=(0, 0, 255), bg_color=(255, 255, 255), thickness=1, padding=5):
    (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    # Draw background rectangle
    cv2.rectangle(image, (x - padding, y - text_height - padding), (x + text_width + padding, y + padding), bg_color, -1)
    # Draw the text over it
    cv2.putText(image, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)

# Process each pallet
filtered_pallets =  non_max_suppression(pallets, iou_threshold=0.3) # pallets#
Pallet_num = 0
for px1, py1, px2, py2 in filtered_pallets:
    pallet_boxes   = [];    filtered_boxes = []
    # Filter boxes that are within this pallet
    overlay = image.copy()
    alpha = 0.1  # Transparency factor (0.0 = fully transparent, 1.0 = fully opaque)
    for (bx1, by1, bx2, by2), (cx, cy) in boxes:
        if px1 <= cx <= px2 and py1 <= cy <= py2:
            # Check overlap with existing filtered boxes
            overlap = False
            for fb in filtered_boxes:
                if iou((bx1, by1, bx2, by2), fb) > 0.3:  # Lower threshold for better filtering
                    overlap = True
                    break
            if not overlap:
                filtered_boxes.append((bx1, by1, bx2, by2))
                pallet_boxes.append((cx, cy))
                color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
                cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, thickness=-1)

                # Step 3: Blend the overlay with the original image using alpha blending
                cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                cv2.circle(image, (cx, cy), radius=5, color=(0,0,255), thickness=-1)  # red dot
                #cv2.rectangle(image, (bx1, by1), (bx2, by2), color,  thickness=-1)

    # Apply non-max suppression to remove remaining duplicates
    filtered_boxes = non_max_suppression(filtered_boxes, iou_threshold=0.3)
    # Recalculate centers after NMS
    pallet_boxes = []
    for (bx1, by1, bx2, by2) in filtered_boxes:
        center = ((bx1 + bx2) // 2, (by1 + by2) // 2)
        pallet_boxes.append(center)
    
    total_boxes = len(pallet_boxes)
    centers = np.array(pallet_boxes)
    # ----------------------------------------------------------------------------    
    # Step 1: Cluster using DBSCAN on x-values
    x_coords = centers[:, 0].reshape(-1, 1)

    # DBSCAN: eps is the max distance between x-values in same group
    db = DBSCAN(eps=25, min_samples=2).fit(x_coords)
    labels = db.labels_

    # -1 in DBSCAN means noise (unclustered)
    # Count how many points are in each cluster
    label_counts = Counter(labels)

    # Remove noise label (-1) and any group with fewer than 3 points
    valid_labels = [label for label, count in label_counts.items() if label != -1 and count >= 3]

    # Now count valid groups
    num_groups = len(valid_labels)

    # Group the points by cluster
    groups = []
    for label in sorted(set(labels)):
        if label == -1:
            continue  # skip noise
        group = centers[labels == label]
        groups.append(group)

    # Plot each group
    plt.figure(figsize=(8, 6))
    random.seed(42)

    for i, group in enumerate(groups):
        color = np.random.rand(3,)
        plt.scatter(group[:, 0], group[:, 1], color=color, label=f'Group {i+1}', s=80)

    # Optionally show noise points
    noise = centers[labels == -1]
    if len(noise) > 0:
        plt.scatter(noise[:, 0], noise[:, 1], color='gray', label='Noise', s=80, marker='x')

    # Statistics
    group_sizes = [len(g) for g in groups]
    most_common_length, count = Counter(group_sizes).most_common(1)[0]

    print(f'----------------- Pallet_num:{Pallet_num} -----------------')
    print(f"Estimated number of vertical-ish groups: {num_groups}")
    print(f"Most common group size: {most_common_length} (appears {count} times)")
    rows = most_common_length
    cols = num_groups

    x_val = int( (cols+1) / 2)
    y_val = (cols + 1) - x_val
    calculated_total = (rows * (x_val * y_val) )
    if cols>=2:
        print(f'Detected: {total_boxes} boxes')
        print(f'Arrangement: {rows} rows, {cols} cols') 
        print(f'Configuration: rows:{rows}, H:{x_val}, D:{y_val}')
        print(f'Calculated total: {calculated_total} boxes')
        
        # Draw pallet rectangle and info
        color = (255, 0, 0)# (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        cv2.rectangle(image, (px1, py1), (px2, py2), color, 3)#
        #cv2.putText(image, f"Index:{Pallet_num},Row:{rows},col:{cols}", (px1, py1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)
        #cv2.putText(image, f"Boxes: {calculated_total}", (px1, py1 + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 1)

        draw_text_with_background(image, f"Index:{Pallet_num},Row:{rows},col:{cols}", (px1, py1 + 20))
        draw_text_with_background(image, f"Boxes: {calculated_total}", (px1, py1 + 50))
        # Final touches
        plt.xlabel('X'); plt.ylabel('Y')
        plt.title(f'Pallet_num:{Pallet_num} :: rows:{rows} :: cols:{cols}')
        plt.gca().invert_yaxis(); plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()
        Pallet_num+=1
        
# Display result
cv2.imshow("Pallet Box Count", image)
cv2.waitKey(0)
cv2.destroyAllWindows()