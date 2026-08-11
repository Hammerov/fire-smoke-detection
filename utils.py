"""
utils.py
Shared helpers used by main.py: drawing detections, FPS tracking, alert logging.
"""
import time

import cv2

COLORS = {
    "fire": (0, 0, 255),      # red (BGR)
    "smoke": (180, 180, 180), # gray
}
DEFAULT_COLOR = (0, 255, 0)


def draw_detections(frame, detections):
    """Draw bounding boxes + labels for each detection in place, returns frame."""
    for det in detections:
        x, y, w, h = det["box"]
        label = det["label"]
        conf = det["confidence"]
        color = COLORS.get(label, DEFAULT_COLOR)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{label.upper()} {conf:.2f}"
        cv2.putText(
            frame, text, (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )
    return frame


class FPSCounter:
    """Simple rolling FPS counter, updates once per second."""

    def __init__(self):
        self._start = time.time()
        self._frames = 0
        self.fps = 0.0

    def tick(self):
        self._frames += 1
        elapsed = time.time() - self._start
        if elapsed >= 1.0:
            self.fps = self._frames / elapsed
            self._frames = 0
            self._start = time.time()
        return self.fps


def log_alert(detections, source_label="stream"):
    """Print a console alert when fire/smoke is detected."""
    if not detections:
        return
    labels = sorted({d["label"] for d in detections})
    print(
        f"[ALERT] {', '.join(l.upper() for l in labels)} detected in "
        f"{source_label} ({len(detections)} region(s))"
    )
