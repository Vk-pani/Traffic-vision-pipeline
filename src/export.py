import csv
from pathlib import Path


def export_results(vehicles, output_dir="outputs", save_counts=True):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results_path = output_dir / "results.csv"
    counts_path = None

    class_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0
    }

    rows = []

    for vehicle in vehicles:

        vehicle_class = vehicle["vehicle_class"]

        if vehicle_class not in class_counts:
            raise ValueError(f"Invalid vehicle class: {vehicle_class}")

        class_counts[vehicle_class] += 1

        rows.append({
            "vehicle_class": vehicle_class,
            "plate_text": vehicle["plate_text"] or "",
            "first_seen_seconds": round(
                vehicle["first_seen_seconds"], 3
            )
        })

    with open(results_path, "w", newline="", encoding="utf-8") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "vehicle_class",
                "plate_text",
                "first_seen_seconds"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    if save_counts:

        counts_path = output_dir / "vehicle_count.csv"

        with open(counts_path, "w", newline="", encoding="utf-8") as f:

            writer = csv.DictWriter(
                f,
                fieldnames=["vehicle_class", "count"]
            )

            writer.writeheader()

            for vehicle_class, count in class_counts.items():
                writer.writerow({
                    "vehicle_class": vehicle_class,
                    "count": count
                })

    print(f"\nTotal unique vehicle estimates: {len(vehicles)}")

    for vehicle_class, count in class_counts.items():
        print(f"{vehicle_class}: {count}")

    print(f"\nResults saved to: {results_path}")

    if counts_path is not None:
        print(f"Vehicle counts saved to: {counts_path}")

    return results_path, counts_path