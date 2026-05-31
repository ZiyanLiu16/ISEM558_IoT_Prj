# ISEM558 IoT Camera Detection

Basic IoT homework demo that uses the MacBook camera, runs lightweight YOLO person detection locally, and exposes the latest result through a small REST-style API and webpage.

## 1. Setup

Use the project conda environment:

```bash
conda activate isem558
pip install -r requirements.txt
```

Run commands from the project root:

```bash
cd ISEM558_IoT_Prj
```

## 2. Quick Smoke Test

This verifies YOLO inference without opening the camera:

```bash
python -m isem558_iot --source sample --no-display --max-frames 10
```

Expected result: the command prints frame counts, person detections, inference latency, and `device=mps` when Apple Silicon acceleration is available.

## 3. Run Camera Detection Window

Start live MacBook camera detection:

```bash
python -m isem558_iot --source camera
```

Press `q` in the video window to quit.

## 4. Run API Server

Start the camera-backed API server:

```bash
python -m isem558_iot.api --source camera --host 127.0.0.1 --port 8000
```

Open the live status webpage:

```bash
open http://127.0.0.1:8000/
```

The webpage updates every 500 ms and shows whether a person is currently detected.

## 5. API Endpoints

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Latest detection JSON:

```bash
curl http://127.0.0.1:8000/detections
```

Example response:

```json
{
  "frame_id": 310,
  "updated_at": 1780248543.679158,
  "human_detected": true,
  "detections": [
    {
      "label": "person",
      "confidence": 0.85,
      "xyxy": [46, 394, 232, 903]
    }
  ],
  "inference_ms": 9.5,
  "device": "mps"
}
```

Annotated image snapshot:

```bash
open http://127.0.0.1:8000/snapshot.jpg
```

Annotated MJPEG stream:

```bash
open http://127.0.0.1:8000/stream.mjpg
```

## 6. Source Check

Save a contact sheet from the real frames entering YOLO:

```bash
python -m isem558_iot --source camera --max-frames 6 --no-display --save-source-check camera_source_check.jpg
```

Open the generated image:

```bash
open camera_source_check.jpg
```

## Notes

- Default model: `yolov8n.pt`.
- Default target: `person`.
- Default camera index: `0`, usually the MacBook camera.
- If macOS blocks camera access, enable Camera permission for the terminal/app used to run Python.
