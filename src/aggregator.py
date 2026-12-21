class VehicleAggregator:
    def __init__(self):
        self.records = {}

    def update(self, frame_idx, timestamp, vehicle,
               plate_detection=None, ocr_results=None):
        track_id = vehicle['track_id']
        class_name = vehicle["class_name"]
        confidence = vehicle["confidence"]
        if track_id not in self.records:
            self.records[track_id] = {
                "track_id": track_id,
                "first_seen": timestamp,
                "last_seen": timestamp,
                "frame_count": 0,
                "class_counts": {},
                "confidence_sum": 0.0,
                "plate_observations": []
            }
        
        record = self.records[track_id]

        record["last_seen"] = timestamp
        record["frame_count"] += 1
        record["confidence_sum"] += confidence
        record["class_counts"][class_name] = (
            record["class_counts"].get(class_name, 0) + 1
        )
        if plate_detection is not None:
            record["plate_observations"].append({
                "frame_idx": frame_idx,
                "timestamp": timestamp,
                "plate_confidence": plate_detection["confidence"],
                "ocr_results": ocr_results or []
            })
            
    def get_records(self):
        return list(self.records.values())