import cv2
from ultralytics.utils import ASSETS

from .camera import CameraStream
from .config import AppConfig


def iter_frames(config: AppConfig):
    if config.source == "sample":
        frame = cv2.imread(str(ASSETS / "bus.jpg"))
        for _ in range(config.max_frames or 1):
            yield frame
        return

    camera = CameraStream(config.camera_index, config.width, config.height)
    try:
        yield from camera.frames(config.max_frames)
    finally:
        camera.close()
