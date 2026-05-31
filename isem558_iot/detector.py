import time
import os
from pathlib import Path
from dataclasses import dataclass

cache_root = Path("/private/tmp/isem558_iot_cache")
cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))

import torch
from ultralytics import YOLO


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    xyxy: tuple[int, int, int, int]


class YoloDetector:
    def __init__(self, model_path: str, imgsz: int, conf: float, device: str = "auto") -> None:
        self.model = YOLO(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.device = self._select_device(device)

    def detect(self, frame, targets: tuple[str, ...]) -> tuple[list[Detection], float]:
        start = time.perf_counter()
        result = self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )[0]
        latency_ms = (time.perf_counter() - start) * 1000
        return self._to_detections(result, targets), latency_ms

    def _to_detections(self, result, targets: tuple[str, ...]) -> list[Detection]:
        detections: list[Detection] = []
        target_set = set(targets)
        names = result.names

        for box in result.boxes:
            class_id = int(box.cls[0])
            label = names[class_id]
            if target_set and label not in target_set:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                Detection(
                    label=label,
                    confidence=float(box.conf[0]),
                    xyxy=(int(x1), int(y1), int(x2), int(y2)),
                )
            )

        return detections

    def _select_device(self, device: str) -> str:
        if device != "auto":
            return device
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
