import cv2
from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, model_path, confidence=0.25):

        self.model = YOLO(str(model_path))
        self.confidence = confidence

    def detect(self,frame):
        if frame is None:
            raise ValueError("Unable to find the Image")
        results = self.model.predict(
            frame,
            conf=self.confidence,
            classes=[2,3,5,7],
            verbose = False
        )

        out = []
        result = results[0]
        for bbox, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            out.append(
                {
                    "bbox":bbox.tolist(),
                    "class_id":int(cls.item()),
                    "class_name":result.names[int(cls.item())],
                    "confidence":conf.item()
                }
            )

        return out

if __name__=='__main__':
    detector = VehicleDetector("weights/yolo11n.pt")
    frame = cv2.imread("data/frame_003.jpg")

    detections = detector.detect(frame)
    print(detections)
    for detection in detections:
        x1, y1, x2, y2 = map(int, detection["bbox"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        cv2.putText(frame, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
    cv2.imwrite("outputs/detected_frame_03.jpg", frame)