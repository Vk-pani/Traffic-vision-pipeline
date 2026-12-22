import csv
import shutil
import tempfile
import yaml
import torch

from pathlib import Path
from ultralytics import YOLO


def compare_models():

    dataset = Path("data/evaluation/vehicles")
    output_dir = Path("outputs/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = 0 if torch.cuda.is_available() else "cpu"

    with open(dataset / "data.yaml") as f:
        config = yaml.safe_load(f)

    names = config["names"]

    if isinstance(names, list):
        names = dict(enumerate(names))

    coco_classes = {
        "car": 2,
        "motorcycle": 3,
        "bus": 5,
        "truck": 7
    }

    mapping = {
        int(cls_id): coco_classes[name.lower()]
        for cls_id, name in names.items()
    }

    models = [
        "weights/yolo11n.pt",
        "weights/yolo11s.pt"
    ]

    results = []

    with tempfile.TemporaryDirectory() as temp:

        temp = Path(temp)

        images_dir = temp / "images"
        labels_dir = temp / "labels"

        images_dir.mkdir()
        labels_dir.mkdir()

        images = [
            p for p in (dataset / "valid/images").iterdir()
            if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ]

        if not images:
            raise ValueError("No validation images found")

        for image in images:

            shutil.copy2(image, images_dir / image.name)

            label_path = dataset / "valid/labels" / f"{image.stem}.txt"

            rows = []

            if label_path.exists():

                for line in label_path.read_text().splitlines():

                    parts = line.split()

                    if not parts:
                        continue

                    parts[0] = str(mapping[int(parts[0])])
                    rows.append(" ".join(parts))

            (labels_dir / f"{image.stem}.txt").write_text(
                "\n".join(rows)
            )

        model_names = YOLO(models[0]).names

        data = {
            "path": str(temp.resolve()),
            "train": "images",
            "val": "images",
            "names": model_names
        }

        yaml_path = temp / "data.yaml"

        with open(yaml_path, "w") as f:
            yaml.safe_dump(data, f)

        for model_path in models:

            model = YOLO(model_path)

            print(f"\nEvaluating {model_path}")

            metrics = model.val(
                data=str(yaml_path),
                split="val",
                classes=[2, 3, 5, 7],
                imgsz=640,
                conf=0.001,
                batch=4,
                device=device,
                workers=0,
                plots=False,
                project=str(output_dir),
                name=Path(model_path).stem
            )

            results.append({
                "model": Path(model_path).stem,
                "validation_images": len(images),
                "precision": round(metrics.box.mp, 4),
                "recall": round(metrics.box.mr, 4),
                "mAP50": round(metrics.box.map50, 4),
                "mAP50-95": round(metrics.box.map, 4),
                "inference_ms": round(
                    metrics.speed["inference"], 2
                )
            })

    output_path = output_dir / "vehicle_model_comparison.csv"

    with open(output_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f, fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    for result in results:
        print(result)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    compare_models()