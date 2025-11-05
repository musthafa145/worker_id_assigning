import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import time

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Initialize SORT tracker
tracker = Sort()

# Load video
video_path = r"C:\Users\91977\Desktop\workeridassigning\istockphoto-1934788995-640_adpp_is.mp4"
cap = cv2.VideoCapture(video_path)

# Dictionary to store worker entry and exit times
worker_times = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break  # Exit when video ends

    # Detect people using YOLOv8
    results = model(frame)
    detections = []

    for result in results:
        for box in result.boxes.data:
            x1, y1, x2, y2, score, class_id = box.tolist()

            # Only detect "person" class (YOLOv8 class 0)
            if int(class_id) == 0 and score > 0.5:
                detections.append([x1, y1, x2, y2, score])

    # Convert detections to NumPy array
    detections = np.array(detections)

    # Update tracker
    tracked_objects = tracker.update(detections)

    # Track entry/exit for each worker
    for obj in tracked_objects:
        x1, y1, x2, y2, worker_id = obj.astype(int)
        
        # Worker entry logging
        if worker_id not in worker_times:
            worker_times[worker_id] = {"entry": time.time(), "exit": None}
        
        # Display worker's bounding box and ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Worker {worker_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
    # If worker leaves (out of frame)
    for worker_id in list(worker_times.keys()):
        if worker_id not in [int(obj[4]) for obj in tracked_objects]:
            worker_times[worker_id]["exit"] = time.time()

    # Show the video
    cv2.imshow("Worker Detection & Tracking", frame)
    
    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# Output worker times
for worker_id, times in worker_times.items():
    entry_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(times["entry"]))
    exit_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(times["exit"])) if times["exit"] else "Still Present"
    print(f"Worker {worker_id}: Entry - {entry_time}, Exit - {exit_time}")
