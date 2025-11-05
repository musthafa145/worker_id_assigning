import cv2
from ultralytics import YOLO
import numpy as np
from filterpy.kalman import KalmanFilter

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Set up video capture
video_path = "C:/Users/91977/Desktop/workeridassigning/istockphoto-1934788995-640_adpp_is.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Kalman Filter setup for tracking workers
worker_tracks = {}  # Store Kalman Filters for each worker
worker_ids = {}  # Mapping of worker positions to their IDs
max_id = 0  # Variable to keep track of the next available worker ID

# Create VideoWriter to save output
output_path = "C:/Users/91977/Desktop/Output_Videos/output_video.mp4"
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, 30.0, (640, 480))

# Function to initialize Kalman Filter for each new worker
def initialize_kalman(x, y):
    kf = KalmanFilter(dim_x=4, dim_z=2)
    kf.x = np.array([x, y, 0, 0])  # initial state (position and velocity)
    kf.P *= 1000.  # initial uncertainty
    kf.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])  # transition matrix
    kf.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])  # measurement matrix
    kf.R = np.array([[10, 0], [0, 10]])  # measurement uncertainty
    kf.Q = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])  # process noise
    return kf

# Function to track worker across frames using Euclidean distance
def track_worker(worker_id, box, track_kf, frame):
    x1, y1, x2, y2 = box  # Get box coordinates (xyxy format)
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)  # center of the bounding box
    predicted = track_kf.predict()  # predict the next position
    
    if predicted is not None:
        predicted_x, predicted_y = predicted[0], predicted[1]
        # Calculate the distance between the predicted position and the new position
        distance = np.sqrt((predicted_x - cx) ** 2 + (predicted_y - cy) ** 2)

        if distance < 50:  # Adjust the threshold as necessary
            track_kf.update(np.array([cx, cy]))  # update the Kalman filter
            # Draw the box and ID on the frame
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Worker {worker_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        else:
            return False
    return True

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Detect objects (workers in this case) using YOLOv8
    results = model(frame)  # Perform inference on the frame

    # Process results
    boxes = results[0].boxes.xyxy.numpy()  # Get the boxes as a numpy array in xyxy format
    class_ids = results[0].boxes.cls.numpy()  # Get the class IDs as a numpy array
    confidences = results[0].boxes.conf.numpy()  # Get the confidence levels as a numpy array

    detected_worker_ids = set()  # Keep track of detected worker IDs in the current frame
    new_worker_detected = False  # Flag to check if a new worker is detected

    # For each detected bounding box
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box  # Get box coordinates (xyxy format)
        x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)

        if class_ids[i] == 0:  # This assumes '0' is the class for workers, change as per your labels
            detected = False
            worker_id_assigned = False

            # Track closest worker to the current detection (Euclidean distance based)
            closest_worker_id = None
            min_distance = float('inf')

            for worker_id, track in worker_tracks.items():
                if worker_id in detected_worker_ids:
                    continue  # Skip this worker if already detected in this frame
                predicted = track.predict()
                if predicted is not None:
                    predicted_x, predicted_y = predicted[0], predicted[1]
                    distance = np.sqrt((predicted_x - x) ** 2 + (predicted_y - y) ** 2)

                    if distance < min_distance:
                        closest_worker_id = worker_id
                        min_distance = distance

            if closest_worker_id is not None and min_distance < 50:
                # Update the closest worker's Kalman filter
                if track_worker(closest_worker_id, box, worker_tracks[closest_worker_id], frame):
                    detected_worker_ids.add(closest_worker_id)  # Mark this worker as detected
                    worker_id_assigned = True
            else:
                # If no close worker found, assign a new worker ID and initialize Kalman filter
                worker_id = max_id + 1
                worker_tracks[worker_id] = initialize_kalman(x, y)  # Initialize Kalman filter for this worker
                max_id = worker_id  # Update max ID
                detected_worker_ids.add(worker_id)  # Mark this worker as detected
                new_worker_detected = True

            # Draw the bounding box and worker ID on the frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"Worker {worker_id}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Write the frame to the output video
    out.write(frame)

    # Display the frame
    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the capture and writer
cap.release()
out.release()
cv2.destroyAllWindows()
