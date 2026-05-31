import argparse

from .app import run
from .config import AppConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-latency MacBook camera YOLO detection demo.")
    parser.add_argument("--source", choices=("camera", "sample"), default="camera")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--targets", nargs="+", default=["person"])
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--save-source-check")
    parser.add_argument("--source-check-frames", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = AppConfig(
        source=args.source,
        model=args.model,
        targets=tuple(args.targets),
        camera_index=args.camera_index,
        width=args.width,
        height=args.height,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        display=not args.no_display,
        max_frames=args.max_frames,
        source_check_path=args.save_source_check,
        source_check_frames=args.source_check_frames,
    )
    raise SystemExit(run(config))
