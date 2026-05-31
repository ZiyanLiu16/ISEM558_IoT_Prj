from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    source: str = "camera"
    model: str = "yolov8n.pt"
    targets: tuple[str, ...] = ("person",)
    camera_index: int = 0
    width: int = 640
    height: int = 480
    imgsz: int = 320
    conf: float = 0.35
    device: str = "auto"
    display: bool = True
    max_frames: int | None = None
    source_check_path: str | None = None
    source_check_frames: int = 6
