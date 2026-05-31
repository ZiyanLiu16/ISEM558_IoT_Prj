import cv2


class CameraStream:
    def __init__(self, index: int, width: int, height: int) -> None:
        self.capture = cv2.VideoCapture(index)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def frames(self, max_frames: int | None = None):
        count = 0
        while max_frames is None or count < max_frames:
            ok, frame = self.capture.read()
            if not ok:
                break
            count += 1
            yield frame

    def close(self) -> None:
        self.capture.release()
