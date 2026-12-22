import csv
import yaml
import torch
import shutil
import tempfile
from pathlib import Path

from ultralytics import YOLO


def evaluate_detector(model_path, dataset_path, name, plate=False):

    dataset_path = Path(dataset_path)
    model = YOLO(model_path)

    with open(dataset_path / "data.yaml", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    names = data["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))

    model_names = {
        label.lower(): int(idx)
        for idx, label in model.names.items()
    }

    class_mapping = {}

    for idx, label in names.items():

        if plate:
            class_mapping[int(idx)] = 0
        else:
            class_mapping[int(idx)] = model_names[
                label.strip().lower()
            ]

    image_dir = dataset_path / "test" / "images"
    label_dir = dataset_path / "test" / "labels"

    images = sorted([
        path for path in image_dir.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]
    ])

    if not images:
        raise ValueError(f"No test images found in {image_dir}")

    with tempfile.TemporaryDirectory() as temp_dir:

        root = Path(temp_dir)

        target_images = root / "test" / "images"
        target_labels = root / "test" / "labels"

        target_images.mkdir(parents=True)
        target_labels.mkdir(parents=True)

        for image in images:

            shutil.copy2(image, target_images / image.name)

            label_path = label_dir / f"{image.stem}.txt"
            new_labels = []

            if label_path.exists():

                for line in label_path.read_text().splitlines():

                    if not line.strip():
                        continue

                    parts = line.split()
                    parts[0] = str(class_mapping[int(parts[0])])

                    new_labels.append(" ".join(parts))

            (target_labels / f"{image.stem}.txt").write_text(
                "\n".join(new_labels)
            )

        config = {
            "path": str(root.resolve()),
            "train": "test/images",
            "val": "test/images",
            "test": "test/images",
            "names": model.names
        }

        config_path = root / "data.yaml"

        with open(config_path, "w") as f:
            yaml.safe_dump(config, f)

        metrics = model.val(
            data=str(config_path),
            split="test",
            classes=sorted(set(class_mapping.values())),
            imgsz=640,
            batch=4,
            conf=0.001,
            device=0 if torch.cuda.is_available() else "cpu",
            workers=0,
            plots=False,
            project="outputs/evaluation",
            name=name
        )

        return {
            "model": name,
            "test_images": len(images),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4)
        }


def main():

    results = []

    results.append(
        evaluate_detector(
            "weights/yolo11n.pt",
            "data/evaluation/vehicles",
            "vehicle_detection"
        )
    )

    results.append(
        evaluate_detector(
            "weights/plate_yolov8s.pt",
            "data/evaluation/plates",
            "plate_detection",
            plate=True
        )
    )

    output_path = Path("outputs/evaluation_metrics.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    for result in results:
        print(result)

    print(f"\nEvaluation results saved to: {output_path}")


if __name__ == "__main__":
    main()