import cv2

from .detector import Detection


def draw_detections(frame, detections: list[Detection], latency_ms: float):
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.xyxy
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 180, 80), 2)
        text = f"{detection.label} {detection.confidence:.2f}"
        cv2.putText(output, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 80), 2)

    cv2.putText(output, f"inference {latency_ms:.1f} ms", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 220, 255), 2)
    return output


def show_frame(window_name: str, frame) -> bool:
    cv2.imshow(window_name, frame)
    return cv2.waitKey(1) & 0xFF != ord("q")


def close_windows() -> None:
    cv2.destroyAllWindows()
