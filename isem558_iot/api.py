import argparse
import json
import threading
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
from ultralytics.utils import ASSETS

from .camera import CameraStream
from .config import AppConfig
from .detector import Detection, YoloDetector
from .display import draw_detections


INDEX_HTML = b"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ISEM558 Human Detection</title>
  <style>
    body {
      margin: 0;
      min-height: 100vh;
      display: grid;
      place-items: center;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #f6f7f9;
      color: #111827;
    }
    main {
      text-align: center;
      padding: 32px;
    }
    #status {
      font-size: clamp(36px, 7vw, 84px);
      font-weight: 750;
      letter-spacing: 0;
      margin: 0 0 16px;
    }
    #meta {
      font-size: 18px;
      color: #4b5563;
      margin: 0;
    }
    .yes { color: #047857; }
    .no { color: #b91c1c; }
    .wait { color: #4b5563; }
  </style>
</head>
<body>
  <main>
    <p id="status" class="wait">Waiting...</p>
    <p id="meta">Connecting to detector</p>
  </main>
  <script>
    const statusEl = document.getElementById("status");
    const metaEl = document.getElementById("meta");

    async function refresh() {
      try {
        const response = await fetch("/detections", { cache: "no-store" });
        const data = await response.json();
        const detected = Boolean(data.human_detected);
        statusEl.textContent = detected ? "Person detected" : "No person detected";
        statusEl.className = detected ? "yes" : "no";
        metaEl.textContent = `frame ${data.frame_id} | detections ${data.detections.length} | ${data.inference_ms.toFixed(1)} ms`;
      } catch (error) {
        statusEl.textContent = "Detector unavailable";
        statusEl.className = "wait";
        metaEl.textContent = "Retrying";
      }
    }

    refresh();
    setInterval(refresh, 500);
  </script>
</body>
</html>
"""


class InferenceState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.frame_id = 0
        self.updated_at = 0.0
        self.human_detected = False
        self.detections: list[Detection] = []
        self.inference_ms = 0.0
        self.device = ""
        self.jpeg: bytes | None = None

    def update(self, detections: list[Detection], inference_ms: float, device: str, jpeg: bytes) -> None:
        with self.lock:
            self.frame_id += 1
            self.updated_at = time.time()
            self.human_detected = any(detection.label == "person" for detection in detections)
            self.detections = detections
            self.inference_ms = inference_ms
            self.device = device
            self.jpeg = jpeg

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "frame_id": self.frame_id,
                "updated_at": self.updated_at,
                "human_detected": self.human_detected,
                "detections": [asdict(detection) for detection in self.detections],
                "inference_ms": self.inference_ms,
                "device": self.device,
            }

    def latest_jpeg(self) -> bytes | None:
        with self.lock:
            return self.jpeg


class InferenceWorker:
    def __init__(self, config: AppConfig, state: InferenceState, sample_delay: float) -> None:
        self.config = config
        self.state = state
        self.sample_delay = sample_delay
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2)

    def run(self) -> None:
        detector = YoloDetector(self.config.model, self.config.imgsz, self.config.conf, self.config.device)
        self.state.device = detector.device

        if self.config.source == "sample":
            frame = cv2.imread(str(ASSETS / "bus.jpg"))
            while not self.stop_event.is_set():
                self.process_frame(detector, frame)
                time.sleep(self.sample_delay)
            return

        camera = CameraStream(self.config.camera_index, self.config.width, self.config.height)
        try:
            for frame in camera.frames():
                if self.stop_event.is_set():
                    break
                self.process_frame(detector, frame)
        finally:
            camera.close()

    def process_frame(self, detector: YoloDetector, frame) -> None:
        detections, inference_ms = detector.detect(frame, self.config.targets)
        annotated = draw_detections(frame, detections, inference_ms)
        ok, encoded = cv2.imencode(".jpg", annotated)
        if ok:
            self.state.update(detections, inference_ms, detector.device, encoded.tobytes())


def make_handler(state: InferenceState):
    class ApiHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.write_html(INDEX_HTML)
            elif path == "/health":
                self.write_json({"ok": True})
            elif path == "/detections":
                self.write_json(state.snapshot())
            elif path == "/snapshot.jpg":
                self.write_jpeg()
            elif path == "/stream.mjpg":
                self.write_stream()
            else:
                self.send_response(404)
                self.end_headers()

        def write_html(self, body: bytes) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def write_json(self, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def write_jpeg(self) -> None:
            jpeg = state.latest_jpeg()
            if not jpeg:
                self.send_response(503)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)

        def write_stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_frame_id = -1
            while True:
                snapshot = state.snapshot()
                jpeg = state.latest_jpeg()
                if jpeg and snapshot["frame_id"] != last_frame_id:
                    last_frame_id = snapshot["frame_id"]
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n\r\n")
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                time.sleep(0.03)

        def log_message(self, format: str, *args) -> None:
            return

    return ApiHandler


def serve(config: AppConfig, host: str, port: int, sample_delay: float) -> None:
    state = InferenceState()
    worker = InferenceWorker(config, state, sample_delay)
    worker.start()

    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"api_url=http://{host}:{port}")
    print(f"detections_endpoint=http://{host}:{port}/detections")
    print(f"stream_endpoint=http://{host}:{port}/stream.mjpg")
    try:
        server.serve_forever()
    finally:
        worker.stop()
        server.server_close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="REST API server for YOLO camera detections.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--source", choices=("camera", "sample"), default="camera")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--targets", nargs="+", default=["person"])
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--sample-delay", type=float, default=0.2)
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
        display=False,
    )
    serve(config, args.host, args.port, args.sample_delay)


if __name__ == "__main__":
    main()
