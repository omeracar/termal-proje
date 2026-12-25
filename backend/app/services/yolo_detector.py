"""YOLO-based person detector for thermal images.

The default COCO weights are an RGB-domain baseline, not a thermal-trained model.
Fine-tune with the annotation workflow before relying on detections in field use.
"""
import os
from typing import Any, Dict, List

import cv2
import numpy as np


class YoloPersonDetector:
    def __init__(self):
        self.model = None
        self.model_name = os.getenv("YOLO_MODEL", "yolo11n.pt")
        self.confidence = float(os.getenv("YOLO_CONFIDENCE", "0.25"))
        self.iou = float(os.getenv("YOLO_IOU", "0.45"))
        self.image_size = int(os.getenv("YOLO_IMAGE_SIZE", "640"))

    def _load(self):
        if self.model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "YOLO seçildi ancak ultralytics kurulu değil. "
                    "backend/requirements.txt dosyasını kurun."
                ) from exc
            self.model = YOLO(self.model_name)
        return self.model

    def detect(self, gray: np.ndarray) -> List[Dict[str, Any]]:
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("YOLO dedektörü 8-bit tek kanallı görüntü bekler")

        # Ultralytics modeli üç kanallı giriş bekler. Termal yoğunluk haritası
        # üç kanala kopyalanır; bu işlem RGB bilgi üretmez.
        thermal_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        model = self._load()
        predictions = model.predict(
            source=thermal_bgr,
            conf=self.confidence,
            iou=self.iou,
            imgsz=self.image_size,
            classes=[0],  # COCO class 0 = person
            verbose=False,
        )

        detections: List[Dict[str, Any]] = []
        if not predictions:
            return detections
        height, width = gray.shape
        for item in predictions[0].boxes or []:
            x1, y1, x2, y2 = item.xyxy[0].cpu().numpy().tolist()
            x1 = max(0, min(width - 1, int(round(x1))))
            y1 = max(0, min(height - 1, int(round(y1))))
            x2 = max(x1 + 1, min(width, int(round(x2))))
            y2 = max(y1 + 1, min(height, int(round(y2))))
            confidence = float(item.conf[0].cpu().item())
            detections.append({
                "x": x1, "y": y1, "w": x2 - x1, "h": y2 - y1,
                "score": round(confidence, 4),
                "confidence": round(confidence, 4),
                "candidate_type": "yolo_person",
                "class_id": 0,
                "class_name": "person",
            })
        return sorted(detections, key=lambda row: row["score"], reverse=True)
