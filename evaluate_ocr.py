import cv2
import csv
import re
import random
import sys

from pathlib import Path
from src.vehicle_roi import extract_roi


output_dir = Path("outputs/ocr_evaluation")
dataset = Path("data/evaluation/plates/test")


def prepare():

    output_dir.mkdir(parents=True, exist_ok=True)

    annotation_path = output_dir / "ground_truth.csv"

    if annotation_path.exists():
        raise IOError("Ground truth file already exists")

    candidates = []

    for image in sorted((dataset / "images").iterdir()):

        if image.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label_path = dataset / "labels" / f"{image.stem}.txt"

        if not label_path.exists():
            continue

        for line in label_path.read_text().splitlines():

            if line.strip():
                candidates.append((image, line))

    selected = random.Random(42).sample(
        candidates, min(20, len(candidates))
    )

    rows = []

    for idx, (image, label) in enumerate(selected):

        frame = cv2.imread(str(image))

        if frame is None:
            continue

        h, w = frame.shape[:2]

        values = list(map(float, label.split()))

        if len(values) == 5:

            _, xc, yc, bw, bh = values

            bbox = [
                (xc - bw / 2) * w,
                (yc - bh / 2) * h,
                (xc + bw / 2) * w,
                (yc + bh / 2) * h
            ]

        elif len(values) >= 7 and (len(values) - 1) % 2 == 0:

            coordinates = values[1:]

            xs = coordinates[0::2]
            ys = coordinates[1::2]

            bbox = [
                min(xs) * w,
                min(ys) * h,
                max(xs) * w,
                max(ys) * h
            ]

        else:
            raise ValueError(f"Unsupported annotation: {label}")

        roi = extract_roi(frame, bbox)

        if roi is None:
            continue

        filename = f"plate_{idx + 1:03d}.png"

        if cv2.imwrite(str(output_dir / filename), roi):
            rows.append([filename, "", ""])

    with open(annotation_path, "w", newline="") as f:

        writer = csv.writer(f)
        writer.writerow(["image", "ground_truth", "status"])
        writer.writerows(rows)

    print(f"Prepared {len(rows)} plate crops")


def normalize(text):

    return re.sub(r"[^A-Z0-9]", "", text.upper())


def edit_distance(a, b):

    previous = list(range(len(b) + 1))

    for i, ca in enumerate(a, 1):

        current = [i]

        for j, cb in enumerate(b, 1):

            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))

        previous = current

    return previous[-1]


def evaluate():

    import torch
    from src.ocr import PlateOCR

    ocr = PlateOCR(gpu=torch.cuda.is_available())

    total = 0
    correct = 0
    recognized = 0
    errors = 0
    characters = 0
    unreadable = 0

    predictions = []

    with open(output_dir / "ground_truth.csv") as f:

        for row in csv.DictReader(f):

            status = row["status"].strip().lower()

            if status == "unreadable":
                unreadable += 1
                continue

            gt = normalize(row["ground_truth"])

            if status != "readable" or not gt:
                raise ValueError("Incomplete manual annotation")

            roi = cv2.imread(str(output_dir / row["image"]))

            results = ocr.read(roi)

            pred = ""

            if results:

                best = max(
                    results,
                    key=lambda r: r["confidence"]
                )

                pred = normalize(best["text"])

            total += 1
            correct += int(pred == gt)
            recognized += int(bool(pred))

            distance = edit_distance(gt, pred)

            errors += distance
            characters += len(gt)

            predictions.append({
                "image": row["image"],
                "ground_truth": gt,
                "prediction": pred,
                "exact_match": int(gt == pred),
                "edit_distance": distance
            })

    if total == 0:
        raise ValueError("No readable annotated plates")

    metrics = {
        "readable_plates": total,
        "unreadable_plates": unreadable,
        "exact_match_accuracy": round(correct / total, 4),
        "character_error_rate": round(errors / characters, 4),
        "recognition_rate": round(recognized / total, 4)
    }

    with open(output_dir / "ocr_metrics.csv", "w", newline="") as f:

        writer = csv.DictWriter(f, fieldnames=metrics.keys())
        writer.writeheader()
        writer.writerow(metrics)

    with open(output_dir / "ocr_predictions.csv", "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=predictions[0].keys()
        )

        writer.writeheader()
        writer.writerows(predictions)

    print(metrics)


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise ValueError("Specify prepare or evaluate")

    if sys.argv[1] == "prepare":
        prepare()

    elif sys.argv[1] == "evaluate":
        evaluate()

    else:
        raise ValueError("Invalid mode")