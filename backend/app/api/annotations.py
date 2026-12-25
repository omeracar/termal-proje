"""Manual bounding-box annotation collection for YOLO training."""
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

router = APIRouter(prefix="/api/v1", tags=["Annotations"])
MAX_IMAGE_BYTES = 25 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def _dataset_root() -> Path:
    configured = os.getenv("YOLO_DATASET_DIR", "data/yolo_dataset")
    root = Path(configured)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[3] / root
    return root



@router.post("/annotations/preview")
async def annotation_preview(file: UploadFile = File(...)):
    """Return a normalized PNG preview; also supports TIFF files browsers cannot display."""
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Desteklenmeyen görüntü uzantısı")
    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="En büyük görüntü boyutu 25 MB")
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=400, detail="Görüntü çözülemedi")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise HTTPException(status_code=400, detail="Desteklenmeyen görüntü biçimi")
    if gray.dtype != np.uint8:
        values = gray.astype(np.float32)
        low, high = np.percentile(values, (1, 99))
        gray = (np.zeros(gray.shape, dtype=np.uint8) if high <= low else
                np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8))
    ok, encoded = cv2.imencode(".png", gray)
    if not ok:
        raise HTTPException(status_code=422, detail="Önizleme görüntüsü hazırlanamadı")
    return Response(content=encoded.tobytes(), media_type="image/png")


@router.post("/annotations")
async def save_annotation(file: UploadFile = File(...), boxes: str = Form(...),
                          reviewed: bool = Form(True), group_id: str = Form("")):
    """Save one reviewed image and its person boxes in YOLO txt format.

    Each input box is pixel-space {x, y, w, h}. Empty boxes are valid reviewed
    negatives and produce an empty label file.
    """
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Desteklenmeyen görüntü uzantısı")

    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="En büyük görüntü boyutu 25 MB")
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=400, detail="Görüntü çözülemedi")
    height, width = image.shape[:2]
    # Match the 8-bit grayscale preprocessing used by inference.
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise HTTPException(status_code=400, detail="Desteklenmeyen görüntü biçimi")
    if gray.dtype != np.uint8:
        values = gray.astype(np.float32)
        low, high = np.percentile(values, (1, 99))
        gray = (np.zeros(gray.shape, dtype=np.uint8) if high <= low else
                np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8))
    ok, normalized_png = cv2.imencode(".png", gray)
    if not ok:
        raise HTTPException(status_code=422, detail="Eğitim görüntüsü hazırlanamadı")

    try:
        parsed: List[Dict[str, Any]] = json.loads(boxes)
        if not isinstance(parsed, list):
            raise ValueError("boxes bir liste olmalı")
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail="Kutular geçerli JSON listesi olmalı") from exc

    lines = []
    for box in parsed:
        try:
            x, y, w, h = (float(box[key]) for key in ("x", "y", "w", "h"))
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="Her kutu x, y, w, h içermeli") from exc
        if not np.isfinite([x, y, w, h]).all() or w <= 0 or h <= 0:
            raise HTTPException(status_code=422, detail="Kutu koordinatları geçersiz")
        if x < 0 or y < 0 or x + w > width or y + h > height:
            raise HTTPException(status_code=422, detail="Kutular görüntü sınırları içinde olmalı")
        center_x = (x + w / 2) / width
        center_y = (y + h / 2) / height
        lines.append(f"0 {center_x:.6f} {center_y:.6f} {w / width:.6f} {h / height:.6f}")

    if not reviewed:
        raise HTTPException(status_code=422, detail="Yalnızca gözden geçirilmiş görüntüler kaydedilebilir")

    group_id = group_id.strip()
    if group_id and (len(group_id) > 64 or not re.fullmatch(r"[A-Za-z0-9_-]+", group_id)):
        raise HTTPException(status_code=422, detail="Grup kimliği 64 karakteri aşmamalı; yalnızca harf, sayı, _ ve - kullanılmalı")

    root = _dataset_root()
    image_dir = root / "images" / "all"
    label_dir = root / "labels" / "all"
    group_dir = root / "groups" / "all"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    group_dir.mkdir(parents=True, exist_ok=True)
    sample_id = uuid.uuid4().hex
    image_path = image_dir / f"{sample_id}.png"
    label_path = label_dir / f"{sample_id}.txt"
    group_path = group_dir / f"{sample_id}.txt"
    image_path.write_bytes(normalized_png.tobytes())
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    group_path.write_text(group_id or sample_id, encoding="utf-8")

    return {
        "id": sample_id,
        "filename": file.filename,
        "image_width": width,
        "image_height": height,
        "person_boxes": len(parsed),
        "negative_image": len(parsed) == 0,
        "group_id": group_id or sample_id,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "message": "Etiket kaydedildi; YOLO eğitim kümesine eklendi.",
    }


@router.get("/annotations/status")
def annotation_status():
    root = _dataset_root()
    images = root / "images" / "all"
    labels = root / "labels" / "all"
    image_files = [p for p in images.glob("*") if p.is_file()] if images.exists() else []
    label_files = list(labels.glob("*.txt")) if labels.exists() else []
    groups = root / "groups" / "all"
    group_ids = set()
    for image_path in image_files:
        group_path = groups / f"{image_path.stem}.txt"
        group_ids.add(group_path.read_text(encoding="utf-8").strip() if group_path.exists() else image_path.stem)
    group_count = len(group_ids)
    return {
        "image_count": len(image_files),
        "label_count": len(label_files),
        "group_count": group_count,
        "dataset_dir": str(root),
        "training_ready": len(image_files) >= 2 and len(label_files) == len(image_files) and group_count >= 2,
        "note": "Eğitim için daha geniş ve çeşitli bir termal görüntü kümesi önerilir.",
    }
