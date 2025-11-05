import cv2
import numpy as np
from ultralytics import YOLO
from sort import Sort
import time

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Make sure this file is present

# Initialize SORT tracker
tracker = Sort()

# Open webcam (try 0, 1, or 2 if needed)
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Optional: Set webcam resolution
cap.set(3, 640)  # Width
cap.set(4, 480)  # Height

# Dictionary to store worker entry and exit times
worker_times = {}

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Warning: Frame not received. Retrying...")
        continue  # Instead of breaking immediately, retry

    # Resize for performance (optional)
    small_frame = cv2.resize(frame, (640, 480))

    # Detect people using YOLOv8
    results = model(small_frame, verbose=False)
    detections = []

    for result in results:
        for box in result.boxes.data:
            x1, y1, x2, y2, score, class_id = box.tolist()

            if int(class_id) == 0 and score > 0.5:  # Person class
                detections.append([x1, y1, x2, y2, score])

    # Convert detections to NumPy array
    detections = np.array(detections) if len(detections) > 0 else np.empty((0, 5))

    # Update tracker
    tracked_objects = tracker.update(detections)

    # Track entry/exit
    for obj in tracked_objects:
        x1, y1, x2, y2, worker_id = obj.astype(int)

        if worker_id not in worker_times:
            worker_times[worker_id] = {"entry": time.time(), "exit": None}

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Worker {worker_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Check for exit
    current_ids = [int(obj[4]) for obj in tracked_objects]
    for worker_id in list(worker_times.keys()):
        if worker_id not in current_ids:
            if worker_times[worker_id]["exit"] is None:
                worker_times[worker_id]["exit"] = time.time()

    # Show the video
    cv2.imshow("Worker Detection & Tracking", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()

# Output worker entry/exit times
print("\n--- Worker Timings ---")
for worker_id, times in worker_times.items():
    entry_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(times["entry"]))
    exit_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(times["exit"])) if times["exit"] else "Still Present"
    print(f"Worker {worker_id}: Entry - {entry_time}, Exit - {exit_time}")
