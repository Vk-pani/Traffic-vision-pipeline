import cv2
from pathlib import Path
from src.ocr import PlateOCR
import csv

ocr = PlateOCR(gpu=False)

input_dir = Path("outputs/plate_detection")

plate_paths = sorted(input_dir.rglob("*_plate_*.jpg"))

print(f"Total plate crops: {len(plate_paths)}")

records = []

for path in plate_paths:
    plate_roi = cv2.imread(str(path))

    if plate_roi is None:
        continue

    results = ocr.read(plate_roi)

    print(f"\nPlate: {path}")

    if not results:
        print("No text recognized")

        records.append({
            "image_path": str(path),
            "text": "",
            "confidence": "",
            "status": "no_text"
        })
        continue

    for result in results:
        records.append({
            "image_path": str(path),
            "text": result["text"],
            "confidence": result["confidence"],
            "status": "recognized"
        })
        print(
            f"Text: {result['text']}, "
            f"Confidence: {result['confidence']:.4f}"
        )


with open("outputs/ocr_results.csv", "w",
          newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["image_path", "text", "confidence", "status"]
    )

    writer.writeheader()
    writer.writerows(records)