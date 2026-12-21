def extract_roi(frame,bbox):
    if frame is None or frame.size == 0:
        return None
    h,w = frame.shape[:2]
    x1,y1,x2,y2 = map(int,bbox)
        
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    if x1>=x2 or y1>=y2:
        return None

    roi = frame[y1:y2,x1:x2]

    return roi
