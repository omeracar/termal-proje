import base64
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import AnalysisRecord
from app.services.image_processing import ImageProcessingService
from app.services.temperature_analysis import TemperatureAnalysisService
from app.services.video_analysis import ThermalVideoAnalysisService
from app.services.visualization import build_heatmap
from app.services.vital_signs import with_finding

router = APIRouter(prefix="/api/v1", tags=["Analyze"])
processor = ImageProcessingService()
temperature_service = TemperatureAnalysisService()
video_processor = ThermalVideoAnalysisService()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MAX_IMAGE_BYTES = 25 * 1024 * 1024
MAX_VIDEO_BYTES = 200 * 1024 * 1024


def _temperature_map(image: np.ndarray, raw_offset: Optional[float], raw_scale: Optional[float]):
    """16 bit tek kanallı görüntüden °C haritası üretir: °C = (ham − raw_offset) / raw_scale.

    Formül kameraya özgüdür ve kullanıcı tarafından verilmelidir (örn. Optris/LCAS: 1000 ve 10).
    İkisi de verilmezse None döner (DN ile çalışılır).
    """
    if raw_offset is None and raw_scale is None:
        return None
    if raw_offset is None or raw_scale is None:
        raise ValueError("raw_offset ve raw_scale birlikte verilmelidir")
    if raw_scale == 0:
        raise ValueError("raw_scale sıfır olamaz")
    if image.ndim != 2 or image.dtype != np.uint16:
        raise ValueError("Radyometrik dönüşüm için tek kanallı 16 bit (uint16) TIFF/PNG gerekir")
    return (image.astype(np.float64) - raw_offset) / raw_scale


def _run_analysis(image: np.ndarray, temp_map: Optional[np.ndarray] = None):
    candidates, method = processor.detect_people(image)
    annotated = processor.draw_detections(image, candidates)
    measurements = []
    for item in candidates:
        stats = temperature_service.analyze_region(image, item, temperature_map_c=temp_map)
        stats["background_comparison"] = temperature_service.compare_with_surroundings(
            image, item, temperature_map_c=temp_map)
        stats["distribution"] = temperature_service.region_distribution(image, item, temperature_map_c=temp_map)
        measurements.append(stats)
    ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
    ok_heat, heat_encoded = cv2.imencode(".jpg", build_heatmap(image, candidates),
                                         [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok or not ok_heat:
        raise RuntimeError("Sonuç görüntüsü kodlanamadı")
    return candidates, method, measurements, encoded, heat_encoded


def _save_record(db: Session, **values) -> AnalysisRecord:
    record = AnalysisRecord(**values)
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@router.post("/analyze")
async def analyze_image(file: UploadFile = File(...), raw_offset: Optional[float] = Form(None),
                        raw_scale: Optional[float] = Form(None), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Görüntü analizi için JPG, PNG, TIFF veya BMP kullanın")
    contents = await file.read(MAX_IMAGE_BYTES + 1)
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="En büyük görüntü yükleme boyutu 25 MB")
    image = cv2.imdecode(np.frombuffer(contents, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise HTTPException(status_code=400, detail="Görüntü çözülemedi")
    try:
        temp_map = _temperature_map(image, raw_offset, raw_scale)
        candidates, method, measurements, encoded, heat_encoded = await run_in_threadpool(
            _run_analysis, image, temp_map)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    vital = with_finding({"status": "insufficient_data",
                          "message": "Tek bir görüntüyle zamansal solunum sinyali analizi yapılamaz."})
    result_data = {
        "image_shape": list(image.shape), "method": method,
        "detection_semantics": "model_person_detections_requiring_thermal_validation",
        "detection_warning": processor.backend_warning or ("YOLO COCO başlangıç ağırlıkları termal görüntüler için özel eğitilmemiştir; sonuçları doğrulayın." if processor.active_backend == "yolo" else None),
        "candidates": candidates, "temperature_analysis": measurements,
        "temperature_unit": "degC" if temp_map is not None else "DN",
        "temperature_warning": (
            f"°C değerleri kullanıcının verdiği formülle hesaplandı: (ham − {raw_offset:g}) / {raw_scale:g}. "
            "Formülün kamera için doğru olduğundan kullanıcı sorumludur; sistem kalibrasyonu doğrulamaz."
            if temp_map is not None else
            "Piksel seviyeleri DN cinsindendir, °C değildir. Fiziksel sıcaklık için raw_offset ve raw_scale ile 16 bit radyometrik görüntü yükleyin."),
        "vital_signs": vital,
    }
    try:
        record = _save_record(
            db, analysis_type="image", original_filename=(file.filename or "upload")[:255],
            candidate_count=len(candidates),
            summary={
                "candidate_region_count": len(candidates),
                "image_dimensions": " × ".join(str(v) for v in image.shape),
                "processing_method": method,
                "temperature_unit": "degC (kullanıcı formülü)" if temp_map is not None else "DN (raw pixel intensity)",
                "vital_signal_status": vital["status"],
            },
            result_data=result_data,
        )
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Analiz tamamlandı ancak veritabanına kaydedilemedi. PostgreSQL ayarlarını kontrol edin.") from exc

    annotated_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    heatmap_b64 = base64.b64encode(heat_encoded.tobytes()).decode("ascii")
    return {
        "analysis_id": record.id, "message": "Analiz tamamlandı ve kaydedildi",
        "original_filename": file.filename, **result_data,
        "person_count": None, "candidate_count": len(candidates),
        "temperature_analysis": measurements, "vital_signs": vital,
        "annotated_image": f"data:image/jpeg;base64,{annotated_b64}",
        "heatmap_image": f"data:image/jpeg;base64,{heatmap_b64}",
        "heatmap_note": "Renkler görece piksel yoğunluğunu gösterir (koyu = düşük, açık sarı = yüksek); kalibre edilmiş °C değildir.",
        "num_candidates": len(candidates),
    }


@router.post("/analyze-video")
async def analyze_video(file: UploadFile = File(...), db: Session = Depends(get_db)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Video analizi için MP4, AVI, MOV veya MKV kullanın")
    contents = await file.read(MAX_VIDEO_BYTES + 1)
    if len(contents) > MAX_VIDEO_BYTES:
        raise HTTPException(status_code=413, detail="En büyük video yükleme boyutu 200 MB")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            temp_file.write(contents)
            temp_path = temp_file.name
        result = await run_in_threadpool(video_processor.analyze, temp_path)
        previews = result.pop("preview_frames", [])  # büyük görüntüler veritabanına yazılmaz
        duration = float(result["video"]["duration_s"])
        record = _save_record(
            db, analysis_type="video", original_filename=(file.filename or "upload")[:255],
            candidate_count=int(result.get("track_count", 0)),
            duration_seconds=int(duration),
            summary={
                "duration_seconds": duration,
                "source_fps": result["video"]["source_fps"],
                "sampled_frames": result["video"]["sampled_frames"],
                "candidate_track_count": result["track_count"],
                "tracking_method": result["tracking_method"],
                "signal_unit": "DN (raw grayscale intensity)",
            },
            result_data=result,
        )
        return {"analysis_id": record.id, "message": "Video analizi tamamlandı ve kaydedildi",
                "original_filename": file.filename, **result,
                "preview_frames": previews}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Video analizi kaydedilemedi. PostgreSQL ayarlarını kontrol edin.") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            os.unlink(temp_path)
