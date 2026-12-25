"""Thermal image preprocessing and configurable person detection (YOLO/classical)."""
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from app.services.classical_detector import ClassicalPersonDetector
from app.services.yolo_detector import YoloPersonDetector


def to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an input image to a single-channel 8-bit analysis image."""
    if image is None or image.size == 0:
        raise ValueError("Boş görüntü")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Desteklenmeyen görüntü boyutu: {image.shape}")
    if gray.dtype == np.uint8:
        return gray
    values = gray.astype(np.float32)
    low, high = np.percentile(values, (1, 99))
    if high <= low:
        return np.zeros(gray.shape, dtype=np.uint8)
    return np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)


def to_bgr8(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(to_gray(image), cv2.COLOR_GRAY2BGR)


class ImageProcessingService:
    def __init__(self):
        self.classical_detector = ClassicalPersonDetector()
        self.yolo_detector = YoloPersonDetector()
        self.requested_backend = os.getenv("DETECTOR_BACKEND", "yolo").strip().lower()
        self.active_backend = self.requested_backend
        self.backend_warning = None

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = to_gray(image)
        denoised = cv2.medianBlur(gray, 3)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(denoised)

    def detect_people(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], str]:
        gray = to_gray(image)
        if self.requested_backend == "classical":
            boxes = self.classical_detector.detect(gray)
            self.active_backend = "classical"
            method = "classical-multilevel-contours"
        else:
            try:
                boxes = self.yolo_detector.detect(gray)
                self.active_backend = "yolo"
                method = f"YOLO ({self.yolo_detector.model_name})"
                self.backend_warning = None
            except Exception as exc:
                # Keep the API usable when weights or the optional runtime are unavailable.
                boxes = self.classical_detector.detect(gray)
                self.active_backend = "classical-fallback"
                self.backend_warning = f"YOLO kullanılamadı; klasik dedektöre geçildi: {exc}"
                method = "classical-fallback"

        candidates: List[Dict[str, Any]] = []
        for box in boxes:
            x, y, w, h = (int(box[k]) for k in ("x", "y", "w", "h"))
            roi = gray[y:y + h, x:x + w]
            candidate = {
                "x": x, "y": y, "w": w, "h": h,
                "score": round(float(box["score"]), 4),
                "area_px": int(w * h),
                "aspect_ratio": round(h / float(max(w, 1)), 3),
                "mean_intensity": round(float(np.mean(roi)), 2),
                "candidate_type": box.get("candidate_type", "thermal_geometric_candidate"),
            }
            if "confidence" in box:
                candidate["confidence"] = box["confidence"]
                candidate["class_name"] = "person"
            candidates.append(candidate)
        candidates.sort(key=lambda item: item["score"], reverse=True)
        return candidates, method

    def draw_detections(self, image: np.ndarray, candidates: List[Dict[str, Any]]) -> np.ndarray:
        result = to_bgr8(image).copy()
        for index, item in enumerate(candidates, start=1):
            x, y, w, h = (int(item[k]) for k in ("x", "y", "w", "h"))
            label = (f"Person {item['confidence']:.2f}" if "confidence" in item
                     else f"Aday {index}")
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(result, label, (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 0), 2, cv2.LINE_AA)
        cv2.putText(result, f"Tespit: {len(candidates)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 0), 2, cv2.LINE_AA)
        return result
