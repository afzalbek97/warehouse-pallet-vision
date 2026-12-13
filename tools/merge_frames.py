import cv2
import os
from pathlib import Path

# Path to the folder containing frames
frames_folder = "Dataset/In_Out_Pallet/Extracted_Frames/All"  # Change this

# Path for the output video
output_video_path = "InOut_video_7.mp4"

# Frame rate for the output video
fps = 10  # Adjust this as needed

# Get list of all image files in the folder, sorted in order
image_files = sorted([f for f in Path(frames_folder).glob("*.jpg")])

if not image_files:
    raise ValueError("No image frames found in the folder!")

# Read the first frame to get the dimensions
first_frame = cv2.imread(str(image_files[0]))
height, width, _ = first_frame.shape

# Define the video codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # For .mp4 output
video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

# Write each frame into the video
for img_file in image_files:
    frame = cv2.imread(str(img_file))
    video_writer.write(frame)

video_writer.release()
print(f"✅ Video saved as: {output_video_path}")
