import cv2
from src.video import read_video
from src.vehicle_detector import VehicleDetector
from src.tracker import VehicleTracker

video_path = "data/sample_video1.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    cap.release()
    raise IOError("Unable to open input video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cap.release()

if fps <= 0 or width <= 0 or height <= 0:
    raise ValueError("Invalid video properties")

detector = VehicleDetector(
    "weights/yolo11n.pt",
    confidence=0.2
)

tracker = VehicleTracker(fps)

writer = cv2.VideoWriter(
    "outputs/tracked_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width,height)
)

if not writer.isOpened():
    raise IOError("Unable to open Video Writer!")

try:
    for idx, ts, frame in read_video(video_path):

        detections = detector.detect(frame)
        
        tracked = tracker.update(detections)
        if idx % 30 == 0:
            print(f"Frame: {idx}, Time: {ts:.2f}s, Tracks: {len(tracked)}")

        for detection in detections:
            x1, y1, x2, y2 = map(int, detection["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 5)

        for detection in tracked:
            x1, y1, x2, y2 = map(int, detection["bbox"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID: {detection['track_id']} {detection['class_name']} {detection['confidence']:.2f}"
            cv2.putText(frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        writer.write(frame)

finally:
    writer.release()