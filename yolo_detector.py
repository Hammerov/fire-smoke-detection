"""
yolo_detector.py
Deep-learning fire/smoke detection using a YOLOv8 model (Ultralytics).

Important
---------
Stock COCO-pretrained weights (e.g. yolov8n.pt) do NOT include fire/smoke
classes -- you need a model trained on a fire/smoke dataset. See README.md
for where to get pretrained fire/smoke weights or how to train your own.
"""
from ultralytics import YOLO


class YoloFireSmokeDetector:
    def __init__(self, weights_path="yolov8n_fire.pt", conf_threshold=0.35, device=None):
        self.model = YOLO(weights_path)
        self.conf_threshold = conf_threshold
        self.device = device

    def detect(self, frame):
        """
        Run detection on a single BGR frame (numpy array, as read by OpenCV).

        Returns
        -------
        list[dict]: each item is
            {"label": str, "box": (x, y, w, h), "confidence": float}
        """
        results = self.model.predict(
            frame, conf=self.conf_threshold, device=self.device, verbose=False
        )[0]

        detections = []
        names = results.names
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = str(names.get(cls_id, cls_id)).lower()
            detections.append(
                {
                    "label": label,
                    "box": (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                    "confidence": round(conf, 2),
                }
            )
        return detections
