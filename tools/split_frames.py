import cv2
import os
from pathlib import Path

# Set the path to the folder containing your .MOV files
video_folder = "Dataset/In_Out_Pallet"  #Demo_video Change this to the actual path

# Create an output folder to save frames
output_root = os.path.join(video_folder, "Extracted_Frames")
os.makedirs(output_root, exist_ok=True)

# Loop through all .MOV files in the folder
for video_file in Path(video_folder).glob("*.mp4"):
    video_name = video_file.stem
    output_folder = os.path.join(output_root, video_name)
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(str(video_file))

    frame_count = 0
    success, frame = cap.read()

    while success:
        frame_filename = os.path.join(output_folder, f"{video_name}_frame_{frame_count:04d}.jpg")
        cv2.imwrite(frame_filename, frame)

        frame_count += 1
        success, frame = cap.read()

    cap.release()
    print(f"Extracted {frame_count} frames from {video_name}")

print("✅ All videos processed.")
