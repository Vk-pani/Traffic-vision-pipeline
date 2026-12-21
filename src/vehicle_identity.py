import re


def normalize_plate(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def select_plate(record):
    votes = {}

    for observation in record["plate_observations"]:

        candidates = []

        for result in observation["ocr_results"]:

            text = normalize_plate(result["text"])
            confidence = result["confidence"]

            if confidence < 0.6:
                continue

            if not 5 <= len(text) <= 12:
                continue

            if not any(c.isalpha() for c in text):
                continue

            if not any(c.isdigit() for c in text):
                continue

            candidates.append({
                "text": text,
                "confidence": confidence
            })

        if not candidates:
            continue

        best = max(
            candidates,
            key=lambda c: c["confidence"]
        )

        text = best["text"]
        confidence = best["confidence"]

        if text not in votes:
            votes[text] = {
                "count": 0,
                "score": 0.0
            }

        votes[text]["count"] += 1
        votes[text]["score"] += confidence

    if not votes:
        return "", 0

    best_text = max(
        votes,
        key=lambda text: (
            votes[text]["count"],
            votes[text]["score"]
        )
    )

    return best_text, votes[best_text]["count"]


def summarize_track(record):

    vehicle_class = max(
        record["class_counts"],
        key=record["class_counts"].get
    )

    plate_text, plate_support = select_plate(record)

    return {
        "track_id": record["track_id"],
        "vehicle_class": vehicle_class,
        "plate_text": plate_text,
        "plate_support": plate_support,
        "first_seen_seconds": record["first_seen"],
        "last_seen_seconds": record["last_seen"],
        "frame_count": record["frame_count"]
    }


def reconcile_vehicles(records):

    tracks = [
        summarize_track(record)
        for record in records
    ]

    tracks.sort(key=lambda t: t["first_seen_seconds"])

    vehicles = []
    track_to_vehicle = {}

    for track in tracks:

        matches = []

        if track["plate_text"] and track["plate_support"] >= 2:

            for vehicle in vehicles:

                if (
                    vehicle["plate_text"] == track["plate_text"]
                    and vehicle["vehicle_class"] == track["vehicle_class"]
                    and vehicle["plate_support"] >= 2
                    and vehicle["last_seen_seconds"]
                    < track["first_seen_seconds"]
                ):
                    matches.append(vehicle)

        if len(matches) == 1:

            matched = matches[0]

            matched["first_seen_seconds"] = min(
                matched["first_seen_seconds"],
                track["first_seen_seconds"]
            )

            matched["last_seen_seconds"] = max(
                matched["last_seen_seconds"],
                track["last_seen_seconds"]
            )

            matched["frame_count"] += track["frame_count"]
            matched["plate_support"] += track["plate_support"]
            matched["source_track_ids"].append(track["track_id"])

            track_to_vehicle[track["track_id"]] = matched["vehicle_id"]

        else:

            vehicle_id = len(vehicles) + 1

            vehicles.append({
                "vehicle_id": vehicle_id,
                "vehicle_class": track["vehicle_class"],
                "plate_text": track["plate_text"],
                "plate_support": track["plate_support"],
                "first_seen_seconds": track["first_seen_seconds"],
                "last_seen_seconds": track["last_seen_seconds"],
                "frame_count": track["frame_count"],
                "source_track_ids": [track["track_id"]]
            })

            track_to_vehicle[track["track_id"]] = vehicle_id

    return vehicles, track_to_vehicle