import cv2

def read_video(video_path):
    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise IOError(f"Unable to open the video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps<=0:
            raise ValueError("Invalid video FPS")

        frame_idx = 0

        while True:
            success, frame = cap.read()

            if not success:
                break

            ts = frame_idx/fps

            yield frame_idx, ts, frame

            frame_idx += 1

    finally:
        cap.release()
