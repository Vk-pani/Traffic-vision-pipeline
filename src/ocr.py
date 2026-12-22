import easyocr
import cv2

class PlateOCR:
    def __init__(self, gpu=False):
        self.reader = easyocr.Reader(['en'], gpu=gpu)

    def read(self, plate_roi):

        if plate_roi is None or plate_roi.size == 0:
            raise ValueError("Invalid Plate ROI")

        gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape[:2]

        scale = min(4.0, max(1.0, 64 / h))

        gray = cv2.resize(
            gray,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC
        )

        allowlist = (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "abcdefghijklmnopqrstuvwxyz"
            "0123456789"
        )

        results = []

        if w / h >= 2.4:

            results = self.reader.recognize(
                gray,
                detail=1,
                paragraph=False,
                allowlist=allowlist
            )

        reliable = any(
            confidence >= 0.6
            and 5 <= len(text) <= 12
            and any(c.isalpha() for c in text)
            and any(c.isdigit() for c in text)
            for bbox, text, confidence in results
        )

        if not reliable:

            results = self.reader.readtext(
                gray,
                detail=1,
                paragraph=False,
                allowlist=allowlist
            )

        out = []

        sx = gray.shape[1] / w
        sy = gray.shape[0] / h

        for bbox, text, conf in results:

            out.append({
                "bbox": [
                    [float(x) / sx, float(y) / sy]
                    for x, y in bbox
                ],
                "text": str(text),
                "confidence": float(conf)
            })

        return out