import cv2

from src.video import read_video
from src.tracker import VehicleTracker
from src.vehicle_roi import extract_roi
from src.aggregator import VehicleAggregator


def run_pipeline(video_path, vehicle_detector, plate_detector,
                 ocr, collect_annotations=False):

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise IOError("Unable to open the video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    if fps <= 0:
        raise ValueError("Invalid video FPS!")

    tracker = VehicleTracker(fps)
    aggregator = VehicleAggregator()
    frame_annotations = {}

    for idx, ts, frame in read_video(video_path):

        detections = vehicle_detector.detect(frame)
        tracked = tracker.update(detections)

        if collect_annotations:
            frame_annotations[idx] = []

        for vehicle in tracked:

            best_plate = None
            ocr_results = []

            vehicle_roi = extract_roi(frame, vehicle["bbox"])

            if vehicle_roi is not None:

                plates = plate_detector.detect(vehicle_roi)

                if plates:
                    best_plate = max(
                        plates,
                        key=lambda p: p["confidence"]
                    )

                    plate_roi = extract_roi(
                        vehicle_roi,
                        best_plate["bbox"]
                    )

                    if plate_roi is not None:
                        ocr_results = ocr.read(plate_roi)

            aggregator.update(
                frame_idx=idx,
                timestamp=ts,
                vehicle=vehicle,
                plate_detection=best_plate,
                ocr_results=ocr_results
            )

            if collect_annotations:
                frame_annotations[idx].append(
                    {
                        "track_id": vehicle["track_id"],
                        "bbox": vehicle["bbox"],
                        "plate_bbox_roi": (
                            best_plate["bbox"]
                            if best_plate is not None else None
                        )
                    }
                )

        if idx % 30 == 0:
            print(f"Frame: {idx}, Time: {ts:.2f}s, Tracks: {len(tracked)}")

    return aggregator.get_records(), frame_annotations