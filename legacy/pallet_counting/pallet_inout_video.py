from ultralytics import YOLO
from queue import Queue
import numpy as np
import threading
import random
import time
import json
import cv2


# Paths
#video_path = "<camera stream URL from .env>"
json_file_path  = 'Annotated_slots/video_video_07.json' # video_25092025_video_07
yolo_model_path = 'models/Pallet_count_label_coco_carton_mod_02_Sep_2025.pt'
video_path      = 'InOut/input_videos/InOut_long_video.mp4' 
output_path     = "InOut/output_videos/output_video.avi"

CLASS_NAMES     = ["box", "pallet","Label"]  
BOX_CLASS_ID    = CLASS_NAMES.index("box")

# Load YOLO model
model = YOLO(yolo_model_path)

# Load parking slots from JSON
with open(json_file_path, 'r') as file:
    parking_data = json.load(file)

# Open video file
cap = cv2.VideoCapture(video_path)

# Optional: save output
# Load video or IP camera
#cap = cv2.VideoCapture("worker_3.mp4")  # Place_1_group  Data/04 or use IP stream URL

# Get video properties for output
frame_width  = 720  # Match your resize dimensions
frame_height = 720
fps = cap.get(cv2.CAP_PROP_FPS)

# Initialize video writer with correct dimensions
output_path = "output_worker_3.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'mp4v' for better compatibility
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

frame_count = 0

# Newest-frame buffer used by capture_frames (it was referenced but never
# defined, so starting the reader thread raised NameError).
frame_queue = Queue(maxsize=2)

# Function to read frames asynchronously
def capture_frames():
    while True:
        ret, frame = cap.read()
        if ret:
            if frame_queue.full():
                frame_queue.get()  # Discard the oldest frame if the queue is full
            frame_queue.put(frame)
        else:
            break

# Start a thread for capturing frames

# Function to perform object detection and get car bounding boxes using YOLOv5
def detect_pallet(frame):
    results = model(frame, verbose=False)  # Run inference
    boxes_ = []
    # ------------------
    detections = results[0].boxes
    for box in detections:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        if cls_id == BOX_CLASS_ID:
            boxes_.append(((x1, y1, x2, y2), ((x1 + x2) // 2, (y1 + y2) // 2)))

    overlay = frame.copy()
    alpha = 0.1

    for (bx1, by1, bx2, by2), (cx, cy) in boxes_:
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        cv2.rectangle(overlay, (bx1, by1), (bx2, by2), color, -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 0, 0), 3)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
    # ----------------
    boxes = []
    class_names = []
    for result in results:
        for box, cls in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy()):
            class_name = result.names[int(cls)]
            if (class_name == "Box"): 
            #if (int(cls) == 3 or int(cls) == 4 or int(cls) == 5 or int(cls) == 6):  # class 2 is "car" in COCO
                boxes.append(box)
                class_names.append(class_name)
    return boxes
    
# Function to check if a car's bounding box overlaps with a parking slot
def is_parking_slot_occupied(car_box, slot_points):
    car_center_x = (car_box[0] + car_box[2]) // 2
    car_center_y = (car_box[1] + car_box[3]) // 2
    slot_polygon = np.array(slot_points, dtype=np.int32)
    result = cv2.pointPolygonTest(slot_polygon, (car_center_x, car_center_y), False)
    return result >= 0  # If the result is non-negative, the point is inside the polygon

# Initialize status tracking for each parking slot
slot_statuses = []
for _ in parking_data:
    slot_statuses.append({
        "current_status": None,
        "last_confirmed_status": None,
        "status_change_time": None
    })

STATUS_CHANGE_DELAY = 0.5
font = cv2.FONT_HERSHEY_SIMPLEX
inout_dir = ['Input', 'Output_1', 'Output_2']
# Main loop
input_palletes = 0
output_palletes_exit_1 = 0
output_palletes_exit_2 = 0
while (1):
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        current_timestamp = time.time()
        # Detect cars in the current frame using YOLOv5
        boxes = detect_pallet(frame)

        # Mark parking slots
        new_status_mat = []
        new_input = 0; new_out_1 = 0; new_out_2 = 0;
        for idx, slot_data in enumerate(parking_data):
            slot_points = slot_data["points"]
            slot_state = slot_statuses[idx]
            currently_occupied = False
            # Check if any detected car is in this parking slot
            for box in boxes:
                if is_parking_slot_occupied(box[:4], slot_points):
                    currently_occupied = True
                    break

            new_status = "On" if currently_occupied else "Off"
            if slot_state["status_change_time"] is None:
                pass
            else :
                if slot_state["current_status"] == 'Off' and new_status == 'On' and ((current_timestamp - slot_state["status_change_time"]) >= STATUS_CHANGE_DELAY):
                    if   idx==0 :  new_input = 1
                    else        :  new_input = 0

                    if   idx==1 :  new_out_1 = 1
                    else        :  new_out_1 = 0

                    if   idx==2 :  new_out_2 = 1
                    else        :  new_out_2 = 0

            #print(f'idx:{idx}\ncurrent_status:{slot_state["current_status"]}\nnew_status:{new_status}\nnew_input:{new_input}\nnew_out_1:{new_out_1}\nnew_out_2:{new_out_2}\n----------------')
                
            # Check if the new status is different from current status
            if slot_state["current_status"] != new_status:
                if slot_state["status_change_time"] is None:
                    slot_state["status_change_time"] = current_timestamp
                elif current_timestamp - slot_state["status_change_time"] >= STATUS_CHANGE_DELAY:
                    slot_state["last_confirmed_status"] = new_status
                    slot_state["current_status"] = new_status
                    slot_state["status_change_time"] = None

            else:
                slot_state["status_change_time"] = None
                slot_state["last_confirmed_status"] = new_status

            # -------- Drawing code --------
            confirmed_status = slot_state["last_confirmed_status"]
            if confirmed_status == "On":             color = (0, 255, 0)             
            else                       :             color = (0, 0, 255)
                
            # Draw the  slot polygon
            slot_polygon = np.array(slot_points, dtype=np.int32)
            cv2.polylines(frame, [slot_polygon], isClosed=True, color=color, thickness=2)

            # Calculate bounding box of the polygon for placing text
            x_coords = [point[0] for point in slot_points]
            y_coords = [point[1] for point in slot_points]
            x_min, x_max = min(x_coords), max(x_coords)
            y_min, y_max = min(y_coords), max(y_coords)

            # Draw slot number (top-right corner of bounding box)
            direction = inout_dir[idx]
            #cv2.putText(frame, f"{direction}", (x_max - 40, y_min + 30), font, 1, (0, 0, 0), 1)

            # Draw status text (center of bounding box)
            status_text = confirmed_status if confirmed_status else "Detecting..."
            text_size, _ = cv2.getTextSize(status_text, font, 1, 2)
            text_x = (x_min + x_max - text_size[0]) // 2
            text_y = (y_min + y_max + text_size[1]) // 2
            #cv2.putText(frame, status_text, (text_x, text_y), font, 2, color, 2)
            new_status_mat.append(status_text)
            # --------------------------
            # Write the frame to the output video
            #out.write(frame)
            # Display the resulting frame
            frame = cv2.resize(frame, (960, 640))#960, 640 # 640, 430
        
        #print(f'idx:{idx}\ncurrent_status:{slot_state["current_status"]}\nnew_status:{new_status}\nnew_input:{new_input}\nnew_out_1:{new_out_1}\nnew_out_2:{new_out_2}\n----------------')

        #print ('idx_on:',idx_on)
        if   new_input == 1 : input_palletes         += 1
        elif new_out_1 == 1 : output_palletes_exit_1 += 1
        elif new_out_2 == 1 : output_palletes_exit_2 += 1
        else          : pass

        cv2.putText(frame, f"Input   : {input_palletes}"        , (0,  30), font, 1, (0, 0, 0), 1)
        cv2.putText(frame, f"out (1) : {output_palletes_exit_1}", (0,  70), font, 1, (0, 0, 0), 1)
        cv2.putText(frame, f"out (2) : {output_palletes_exit_2}", (0, 110), font, 1, (0, 0, 0), 1)

        cv2.imshow("Pallet_InOut", frame)

        out.write(frame)
    
        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
# Clean up
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"[INFO] Processed video saved to '{output_path}'")
