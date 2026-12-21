import cv2
from pathlib import Path

from src.vehicle_detector import VehicleDetector
from src.vehicle_roi import extract_roi
from src.plate_detector import PlateDetector


vehicle_detector = VehicleDetector(
    "weights/yolo11n.pt",
    confidence=0.2
)

plate_detector = PlateDetector(
    "weights/plate_yolov8s.pt",
    confidence=0.25
)

for frame_idx in range(1,5):
    frame = cv2.imread(f"data/vehicle_frame_{frame_idx:02d}.jpg")
    if frame is None:
        raise IOError("Unable to read input image")
    
    output_dir = Path(f"outputs/plate_detection/frame_{frame_idx:02d}")
    output_dir.mkdir(parents=True, exist_ok=True)

    vehicles = vehicle_detector.detect(frame)

    total_plates = 0

    for i, vehicle in enumerate(vehicles):
        vehicle_roi = extract_roi(frame, vehicle['bbox'])

        if vehicle_roi is None:
            continue

        plates = plate_detector.detect(vehicle_roi)
        total_plates += len(plates)

        annotated = vehicle_roi.copy()

        for j, plate in enumerate(plates):
            plate_roi = extract_roi(vehicle_roi,plate['bbox'])

            if plate_roi is not None:
                cv2.imwrite(
                    str(output_dir / f"vehicle_{i}_plate_{j}.jpg"),
                    plate_roi
                )

            x1,y1,x2,y2 = map(int,plate["bbox"])

            cv2.rectangle(
                annotated, (x1,y1), (x2,y2), (0,255,0), 2
            )

            label = f"Plate {plate['confidence']:.2f}"

            cv2.putText(
                annotated, label, (x1,max(15,y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2
            )

        cv2.imwrite(
            str(output_dir / f"vehicle_{i}.jpg"),
            annotated
        )

        print(f"Vehicle {i}: {vehicle['class_name']}, "
        f"Plates detected: {len(plates)}")

    print(f"\nFrame: {frame_idx}")
    print(f"Total vehicles: {len(vehicles)}")
    print(f"Total plates: {total_plates}")