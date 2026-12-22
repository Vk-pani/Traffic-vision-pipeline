import cv2

from src.video import read_video
from src.tracker import VehicleTracker
from src.vehicle_roi import extract_roi
from src.aggregator import VehicleAggregator


def run_pipeline(video_path, vehicle_detector, plate_detector,
                 ocr, collect_annotations=False, plate_interval=5):

    if plate_interval < 1:
        raise ValueError("Invalid plate interval")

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
    last_plate_frame = {}

    for idx, ts, frame in read_video(video_path):

        detections = vehicle_detector.detect(frame)
        tracked = tracker.update(detections)

        if collect_annotations:
            frame_annotations[idx] = []

        for vehicle in tracked:

            best_plate = None
            ocr_results = []
            track_id = vehicle["track_id"]

            if idx - last_plate_frame.get(
                track_id, -plate_interval
            ) >= plate_interval:

                last_plate_frame[track_id] = idx

                vehicle_roi = extract_roi(
                    frame, vehicle["bbox"]
                )

                if vehicle_roi is not None:

                    plates = plate_detector.detect(vehicle_roi)

                    if plates:

                        best_plate = max(
                            plates,
                            key=lambda p: p["confidence"]
                        )
                        px1, py1, px2, py2 = best_plate["bbox"]

                        pad_x = (px2 - px1) * 0.10
                        pad_y = (py2 - py1) * 0.20

                        plate_roi = extract_roi(
                            vehicle_roi,
                            [
                                px1 - pad_x,
                                py1 - pad_y,
                                px2 + pad_x,
                                py2 + pad_y
                            ]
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

                frame_annotations[idx].append({
                    "track_id": track_id,
                    "bbox": vehicle["bbox"],
                    "plate_bbox_roi": (
                        best_plate["bbox"]
                        if best_plate is not None else None
                    )
                })

        if idx % 30 == 0:
            print(f"Frame: {idx}, Time: {ts:.2f}s, Tracks: {len(tracked)}")

    return aggregator.get_records(), frame_annotations