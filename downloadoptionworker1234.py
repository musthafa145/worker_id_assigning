import cv2
import os
from ultralytics import YOLO
import numpy as np
from collections import defaultdict

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Replace with your model file path

# Initialize video capture
input_video_path = "C:/Users/91977/Desktop/workeridassigning/istockphoto-1934788995-640_adpp_is.mp4"
cap = cv2.VideoCapture(input_video_path)

# Check if video is opened
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# Output directory and video file name
output_directory = "C:/Users/91977/Desktop/Output_Videos/"
# Ensure the output directory exists
os.makedirs(output_directory, exist_ok=True)

output_path = os.path.join(output_directory, "output_video.mp4")  # Using .mp4 extension

# Initialize VideoWriter to write the processed video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # mp4v codec for .mp4 format
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# Check if VideoWriter is initialized
if not out.isOpened():
    print("Error: Could not open video writer.")
    exit()

print(f"Video will be saved to: {output_path}")

worker_id_counter = 1  # Initial worker ID counter
worker_centroids = defaultdict(int)  # To store worker centroids and assign unique IDs
tracked_workers = []  # List to store tracked workers

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Perform detection with YOLOv8
    results = model(frame)

    # List to keep track of current frame's workers
    current_workers = []

    # Iterate through the results directly as a list of detections
    for result in results:
        # Extracting bounding boxes from result.boxes
        for box in result.boxes:
            # Extract the bounding box and confidence
            x_center, y_center, width, height = box.xywh[0]  # Get the bounding box information
            confidence = box.conf[0]  # Get the confidence score for this detection
            class_id = box.cls[0]  # Get the class ID

            # Assuming class_id 0 corresponds to workers (you can adjust based on your class labels)
            if class_id == 0 and confidence > 0.5:  # You can adjust the confidence threshold
                # Get the bounding box coordinates
                x1, y1, x2, y2 = int(x_center - width / 2), int(y_center - height / 2), int(x_center + width / 2), int(y_center + height / 2)
                
                # Calculate centroid of the bounding box
                centroid = (int((x1 + x2) / 2), int((y1 + y2) / 2))

                # Track existing workers by centroid proximity
                assigned_id = None
                for worker in tracked_workers:
                    # Calculate distance between centroids (Euclidean distance)
                    dist = np.linalg.norm(np.array(worker['centroid']) - np.array(centroid))
                    if dist < 50:  # You can adjust this threshold based on worker proximity
                        assigned_id = worker['id']
                        break
                
                if assigned_id is None:
                    # Assign a new worker ID if no match is found
                    assigned_id = worker_id_counter
                    worker_id_counter += 1
                    tracked_workers.append({'id': assigned_id, 'centroid': centroid})

                # Draw bounding box and worker ID label
                label = f"Worker {assigned_id} ({confidence:.2f})"
                color = (0, 255, 0)  # Green for worker bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Write the frame to the output video
    out.write(frame)

    # Display the frame (optional, can be removed in production)
    cv2.imshow("Video", frame)
    
    # Press 'q' to exit (optional, can be removed in production)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()

print("Video processing is complete!")
