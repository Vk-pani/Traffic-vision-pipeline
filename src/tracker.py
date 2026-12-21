import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

class VehicleTracker:
    def __init__(self,fps):
        self.tracker = ByteTrackTracker(
            frame_rate=fps,
            track_activation_threshold=0.25,
            high_conf_det_threshold=0.25,
            minimum_consecutive_frames=2,
            lost_track_buffer=60
        )

    def update(self, detections):

        boxes = []
        confidences = []
        ids = []
        for d in detections:
            boxes.append(d['bbox'])
            confidences.append(d['confidence'])
            ids.append(d['class_id'])

        boxes = np.array(
            boxes,
            dtype=np.float32
        ).reshape(-1,4)
        confidences = np.array(
            confidences,
            dtype=np.float32
        )
        ids = np.array(
            ids,
            dtype=np.int32
        )

        class_names = {
            d["class_id"]: d["class_name"]
            for d in detections
        }

        tracker_input = sv.Detections(
            xyxy = boxes,
            confidence = confidences,
            class_id = ids
        )

        tracked = self.tracker.update(tracker_input)
        if len(tracked) == 0 or tracked.tracker_id is None:
            return []
        out = []
        for tid, bbox, conf, cls_id in zip(tracked.tracker_id,tracked.xyxy, tracked.confidence, tracked.class_id):
            if tid == -1:
                continue
            out.append(
                {
                    "track_id":int(tid),
                    "bbox":bbox.tolist(),
                    "class_id":int(cls_id.item()),
                    "class_name":class_names[int(cls_id.item())],
                    "confidence":conf.item()
                }
            )

        return out

if __name__ == "__main__":
    tracker = VehicleTracker(fps=30)

    for i in range(5):
        detections = [
            {
                "bbox": [100 + i*5, 100, 200 + i*5, 180],
                "class_id": 2,
                "class_name": "car",
                "confidence": 0.95
            }
        ]

        tracked = tracker.update(detections)
        print(f"Frame {i+1}: {tracked}")

    print("Empty frame:", tracker.update([]))