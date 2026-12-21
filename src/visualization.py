import cv2
from pathlib import Path
from src.video import read_video


def save_annotated_video(video_path, vehicles, track_to_vehicle,
                         frame_annotations,
                         output_path="outputs/annotated_video.mp4"):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if Path(video_path).resolve() == output_path.resolve():
        raise ValueError("Input and output video paths must be different")

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise IOError("Unable to open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("Invalid video properties")

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        writer.release()
        raise IOError("Unable to open video writer")

    vehicle_lookup = {
        vehicle["vehicle_id"]: vehicle
        for vehicle in vehicles
    }

    try:

        for idx, ts, frame in read_video(video_path):

            annotations = frame_annotations.get(idx, [])

            for annotation in annotations:

                track_id = annotation["track_id"]
                vehicle_id = track_to_vehicle[track_id]

                vehicle = vehicle_lookup[vehicle_id]

                x1, y1, x2, y2 = map(
                    int, annotation["bbox"]
                )

                x1 = max(0, min(x1, width))
                x2 = max(0, min(x2, width))
                y1 = max(0, min(y1, height))
                y2 = max(0, min(y2, height))

                if x1 >= x2 or y1 >= y2:
                    continue

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                plate_text = vehicle["plate_text"] or "Unknown"

                label = (
                    f"ID: {vehicle_id} "
                    f"{vehicle['vehicle_class']} "
                    f"| {plate_text}"
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                plate_bbox = annotation["plate_bbox_roi"]

                if plate_bbox is not None:

                    px1, py1, px2, py2 = map(int, plate_bbox)

                    roi_width = x2 - x1
                    roi_height = y2 - y1

                    px1 = max(0, min(px1, roi_width))
                    px2 = max(0, min(px2, roi_width))
                    py1 = max(0, min(py1, roi_height))
                    py2 = max(0, min(py2, roi_height))

                    if px1 < px2 and py1 < py2:

                        cv2.rectangle(
                            frame,
                            (x1 + px1, y1 + py1),
                            (x1 + px2, y1 + py2),
                            (0, 255, 255),
                            2
                        )

            writer.write(frame)

    finally:
        writer.release()

    print(f"Annotated video saved to: {output_path}")

    return output_path