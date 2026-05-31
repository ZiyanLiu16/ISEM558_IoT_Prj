from .config import AppConfig
from .detector import YoloDetector
from .display import close_windows, draw_detections, show_frame
from .source_check import SourceCheck
from .sources import iter_frames


def run(config: AppConfig) -> int:
    detector = YoloDetector(config.model, config.imgsz, config.conf, config.device)
    source_check = SourceCheck(config.source_check_path, config.source_check_frames)
    processed = 0
    latencies: list[float] = []

    for frame in iter_frames(config):
        source_check.add(frame)
        detections, latency_ms = detector.detect(frame, config.targets)
        processed += 1
        latencies.append(latency_ms)
        print(f"frame={processed} detections={len(detections)} inference_ms={latency_ms:.1f} device={detector.device}")

        if config.display:
            output = draw_detections(frame, detections, latency_ms)
            if not show_frame("ISEM558 YOLO Camera Detection", output):
                break

    if config.display:
        close_windows()

    source_check.save()

    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        print(f"summary frames={processed} avg_inference_ms={avg_latency:.1f}")
    else:
        print("summary frames=0; no camera frames were read")

    return 0 if processed else 1
