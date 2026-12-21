import easyocr

class PlateOCR:
    def __init__(self, gpu=False):
        self.reader = easyocr.Reader(['en'], gpu=gpu)

    def read(self,plate_roi):
        if plate_roi is None or plate_roi.size == 0:
            raise ValueError("Invalid Plate ROI")

        results = self.reader.readtext(
            plate_roi,
            detail=1,
            paragraph=False
        )

        out = []

        for bbox, text, conf in results:
            out.append({
                "bbox": bbox,
                "text":str(text),
                "confidence":float(conf)
            })

        return out