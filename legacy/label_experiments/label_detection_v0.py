from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import cv2
import torch

# Load model
model = YOLO('models/Pallet_count_label_coco_carton_mod_02_Sep_2025.pt')

# Define class names
CLASS_NAMES = ["box", "pallet", "Label"]
LABEL_CLASS_ID = CLASS_NAMES.index("Label")

# Load image
img_path = "Test_img/09.jpg"
image = cv2.imread(img_path)
image = cv2.resize(image, (640, 640))

# Run inference
results = model(image)[0]
detections = results.boxes

# Step 1: Extract Label detections
boxes = []
for box in detections:
    cls_id = int(box.cls[0].item())
    conf = float(box.conf[0].item())
    if cls_id == LABEL_CLASS_ID:
        print(f'conf:{conf}')
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        boxes.append([x1, y1, x2, y2, conf])

print(f"Label detections before NMS: {len(boxes)}")
# Step 2: Convert to tensors for torchvision NMS
import torchvision.ops as ops
if boxes:
    boxes_np = np.array(boxes)
    boxes_tensor = torch.tensor(boxes_np[:, :4], dtype=torch.float32)
    scores_tensor = torch.tensor(boxes_np[:, 4], dtype=torch.float32)

    # Apply NMS (IoU threshold 0.3 to aggressively remove overlaps)
    keep_indices = ops.nms(boxes_tensor, scores_tensor, iou_threshold=0.3)

    # Get filtered boxes
    filtered_boxes = boxes_np[keep_indices.numpy()].astype(int)
else:
    filtered_boxes = []

# Step 3: Draw filtered Label boxes
for x1, y1, x2, y2, Conf_ in filtered_boxes:
    print(f'Conf_:{Conf_}')
    cv2.rectangle(image, (x1, y1), (x2, y2), color=(0, 255, 0), thickness=2)
    cv2.putText(image, f"Label:{Conf_}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.5, color=(0, 255, 0), thickness=2)

# Step 4: Show result
plt.figure(figsize=(8, 8))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Filtered 'Label' Detections")
plt.axis("off")
plt.show()




# Optionally save output
output_path = "Com_detected.jpg"
cv2.imwrite(output_path, image)
print(f"Saved detected image to: {output_path}")
''''''