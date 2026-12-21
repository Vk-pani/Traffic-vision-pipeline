from ultralytics import YOLO

class PlateDetector:
    def __init__(self,model_path, confidence=0.25):
        self.model = YOLO(str(model_path))
        self.confidence = confidence

    def detect(self,vehicle_roi):
        if vehicle_roi is None or vehicle_roi.size == 0:
            raise ValueError("Invalid vehicle ROI")
        results = self.model.predict(
            vehicle_roi,
            conf = self.confidence,
            verbose=False
        )

        result = results[0]
        out = []

        for bbox, conf in zip(
            result.boxes.xyxy,
            result.boxes.conf
        ):
            out.append(
                {
                    "bbox": bbox.tolist(),
                    "confidence": conf.item()
                }
            )

        return out