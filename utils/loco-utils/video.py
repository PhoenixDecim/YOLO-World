import cv2
import glob
import os
import re

image_folder = "/home/phoenixdecim/isaac_sim/isaac-sim-standalone-5.0.0-linux-x86_64/_out_sdrec"
output_video = "/home/phoenixdecim/Documents/output_video.mp4"
fps = 60

# Grab all PNG/JPG/JPEG files
image_paths = glob.glob(os.path.join(image_folder, "*.png")) \
             + glob.glob(os.path.join(image_folder, "*.jpg")) \
             + glob.glob(os.path.join(image_folder, "*.jpeg"))

# Sort numerically based on digits in filename
def extract_number(path):
    # Example: frame_000123.png -> 123
    match = re.search(r"(\d+)", os.path.basename(path))
    return int(match.group(1)) if match else -1

image_paths.sort(key=extract_number)

if not image_paths:
    raise ValueError("No images found in the folder!")

# Read first frame for size
first_frame = cv2.imread(image_paths[0])
if first_frame is None:
    raise ValueError(f"Failed to read first frame: {image_paths[0]}")

height, width, _ = first_frame.shape

# Set up video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Write frames in perfect numeric order
for path in image_paths:
    frame = cv2.imread(path)
    if frame is None:
        print(f"Skipping unreadable frame: {path}")
        continue
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height))
    video.write(frame)

video.release()
print(f"Video saved as {output_video}")
