import argparse
import time
import torch
from pathlib import Path

from src.vehicle_detector import VehicleDetector
from src.plate_detector import PlateDetector
from src.ocr import PlateOCR
from src.pipeline import run_pipeline
from src.vehicle_identity import reconcile_vehicles
from src.export import export_results
from src.visualization import save_annotated_video


def main():

    parser = argparse.ArgumentParser(
        description="Traffic Vision Pipeline"
    )

    parser.add_argument("--video", required=True)

    parser.add_argument(
        "--vehicle-weights",
        default="weights/yolo11n.pt"
    )

    parser.add_argument(
        "--plate-weights",
        default="weights/plate_yolov8s.pt"
    )

    parser.add_argument(
        "--output-dir",
        default="outputs"
    )

    parser.add_argument(
        "--vehicle-confidence",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--plate-confidence",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--save-video",
        action="store_true"
    )

    parser.add_argument(
        "--save-counts",
        action="store_true"
    )

    args = parser.parse_args()

    start_time = time.perf_counter()

    gpu = torch.cuda.is_available()

    print(f"OCR device: {'GPU' if gpu else 'CPU'}")
    print("Initializing models...")

    vehicle_detector = VehicleDetector(
        args.vehicle_weights,
        confidence=args.vehicle_confidence
    )

    plate_detector = PlateDetector(
        args.plate_weights,
        confidence=args.plate_confidence
    )

    ocr = PlateOCR(gpu=gpu)

    print("\nProcessing video...")

    records, frame_annotations = run_pipeline(
        video_path=args.video,
        vehicle_detector=vehicle_detector,
        plate_detector=plate_detector,
        ocr=ocr,
        collect_annotations=args.save_video
    )

    print(f"\nOriginal track count: {len(records)}")

    print("Tracks with plate detections:", sum(
        bool(r["plate_observations"])
        for r in records
    ))

    print("Tracks with OCR text:", sum(
        any(obs["ocr_results"]
            for obs in r["plate_observations"])
        for r in records
    ))

    print("Tracks observed for 5 frames or fewer:", sum(
        r["frame_count"] <= 5
        for r in records
    ))

    vehicles, track_to_vehicle = reconcile_vehicles(records)

    print(f"Reconciled vehicle count: {len(vehicles)}")
    print(f"Tracks merged: {len(records) - len(vehicles)}")

    export_results(
        vehicles,
        output_dir=args.output_dir,
        save_counts=args.save_counts
    )

    if args.save_video:

        save_annotated_video(
            video_path=args.video,
            vehicles=vehicles,
            track_to_vehicle=track_to_vehicle,
            frame_annotations=frame_annotations,
            output_path=Path(args.output_dir) / "annotated_video.mp4"
        )

    elapsed_time = time.perf_counter() - start_time

    print(f"\nTotal execution time: {elapsed_time:.2f} seconds")


if __name__ == "__main__":
    main()