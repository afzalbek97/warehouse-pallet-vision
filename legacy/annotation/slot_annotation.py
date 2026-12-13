import cv2
import os
import json
import numpy as np
from datetime import datetime

#---------------------------------
video_name = 'video_07'# ch1_0 ch0_0

last_date = datetime.now().strftime("%d%m%Y")#time.strftime("%d-%m-%Y", time.localtime())

file_name = 'video_' + video_name


# CONFIG
image_path = 'Dataset/In_Out_Pallet/inout_model_img.jpg'  # your image path

output_path = 'Annotated_slots/' + file_name + '.json'
display_width = 1280  # width for resized display

# Load original image
original_img = cv2.imread(image_path)
if original_img is None:
    raise FileNotFoundError(f"Image not found: {image_path}")

original_height, original_width = original_img.shape[:2]
scale = display_width / original_width
display_height = int(original_height * scale)

# Resize for display
resized_img = cv2.resize(original_img, (display_width, display_height)) # original_img# 
img_copy = resized_img.copy()

# Globals
slots = []  # List of saved slots (each is a list of 4 points)
current_slot = []

def draw_all_slots():
    global img_copy
    img_copy = resized_img.copy()
    for slot in slots:
        draw_points(img_copy, slot, color=(255, 0, 0))
    if current_slot:
        draw_points(img_copy, current_slot, color=(0, 255, 0))

def draw_points(img, points, color=(0, 255, 0)):
    for point in points:
        cv2.circle(img, point, 5, color, -1)
    if len(points) == 4:
        cv2.polylines(img, [np.array(points)], isClosed=True, color=color, thickness=2)

def mouse_callback(event, x, y, flags, param):
    global current_slot

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(current_slot) < 4:
            current_slot.append((x, y))
            draw_all_slots()

        if len(current_slot) == 4:
            print(f"[INFO] Slot {len(slots)+1} marked: {current_slot}")
            slots.append(current_slot)
            current_slot = []
            draw_all_slots()

def save_annotations(slots, output_path, display_shape, original_shape):
    output = []

    for slot in slots:
        raw_points = []
        for (x, y) in slot:
            # Convert to original image resolution
            orig_x = int(x / display_shape[1] * original_shape[1])
            orig_y = int(y / display_shape[0] * original_shape[0])
            raw_points.append([orig_x, orig_y])
        output.append({"points": raw_points})

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=4)

    print(f"[INFO] Annotations saved to '{output_path}' in raw pixel format.")


# Setup OpenCV window
cv2.namedWindow("Annotator")
cv2.setMouseCallback("Annotator", mouse_callback)

print("""
🎯 Instructions:
- Click 4 points per parking slot (auto-saves after 4 clicks).
- Press 'r' → Undo last saved slot.
- Press 's' → Save all annotations to file.
- Press 'q' → Quit without saving.
""")

while True:
    cv2.imshow("Annotator", img_copy)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        if slots:
            removed = slots.pop()
            print(f"[INFO] Removed last slot: {removed}")
            draw_all_slots()
        else:
            print("[INFO] No slots to remove.")

    elif key == ord('s'):
        save_annotations(slots, output_path, resized_img.shape, original_img.shape)
        break

    elif key == ord('q'):
        print("[INFO] Exiting without saving.")
        break

cv2.destroyAllWindows()
