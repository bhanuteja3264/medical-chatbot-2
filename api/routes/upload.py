"""
File upload routes for multimodal medical data.

Handles image, audio, and wearable sensor data uploads.
All endpoints require authentication.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

import structlog
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends
from typing import Optional

from api.schemas import FileUploadResponse
from api.dependencies import get_current_user

logger = structlog.get_logger(__name__)
router = APIRouter(prefix="/upload", tags=["upload"])

# Upload size limits
_MAX_IMAGE_SIZE = 20 * 1024 * 1024   # 20 MB
_MAX_AUDIO_SIZE = 50 * 1024 * 1024   # 50 MB
_MAX_WEARABLE_SIZE = 10 * 1024 * 1024  # 10 MB
_MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB

_UPLOAD_DIR = Path("data/uploads")
_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# POST /upload/image – medical image upload (X-ray, CT, pathology)
# ---------------------------------------------------------------------------

@router.post("/image", response_model=FileUploadResponse)
async def upload_image(
    file: UploadFile = File(...),
    patient_id: str = Form(default=""),
    context: str = Form(default=""),
    user: dict = Depends(get_current_user),
):
    """Upload a medical image for analysis.

    Supports JPEG, PNG, DICOM formats. The image is processed through
    the multimodal pipeline for findings extraction.
    """
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, DICOM)")

    content = await file.read()
    if len(content) > _MAX_IMAGE_SIZE:
        raise HTTPException(status_code=413, detail="Image too large (max 20 MB)")

    # Save file
    ext = Path(file.filename or "image.jpg").suffix or ".jpg"
    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = _UPLOAD_DIR / "images" / saved_name
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.write_bytes(content)

    # Process through multimodal pipeline
    analysis = {}
    try:
        from multimodal.image_processor import ImageProcessor
        processor = ImageProcessor()
        analysis = processor.process(str(saved_path))
        if hasattr(analysis, "__dict__"):
            analysis = analysis.__dict__
    except Exception as exc:
        logger.warning("image_processing_fallback", error=str(exc))
        analysis = {
            "status": "uploaded",
            "file": saved_name,
            "note": "Image saved; automated analysis unavailable",
        }

    logger.info("image_uploaded", filename=file.filename, size=len(content), patient_id=patient_id)

    return FileUploadResponse(
        filename=file.filename or saved_name,
        content_type=file.content_type or "image/unknown",
        analysis=analysis,
        status="processed",
    )


# ---------------------------------------------------------------------------
# POST /upload/audio – voice note / symptom description upload
# ---------------------------------------------------------------------------

@router.post("/audio", response_model=FileUploadResponse)
async def upload_audio(
    file: UploadFile = File(...),
    patient_id: str = Form(default=""),
    context: str = Form(default=""),
    user: dict = Depends(get_current_user),
):
    """Upload an audio file for transcription and analysis.

    Supports WAV, MP3, OGG formats. Audio is transcribed and symptoms extracted.
    """
    content = await file.read()
    if len(content) > _MAX_AUDIO_SIZE:
        raise HTTPException(status_code=413, detail="Audio too large (max 50 MB)")

    # Save file
    ext = Path(file.filename or "audio.wav").suffix or ".wav"
    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = _UPLOAD_DIR / "audio" / saved_name
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.write_bytes(content)

    # Process through audio pipeline
    analysis = {}
    try:
        from multimodal.audio_processor import AudioProcessor
        processor = AudioProcessor()
        analysis = processor.process(str(saved_path))
        if hasattr(analysis, "__dict__"):
            analysis = analysis.__dict__
    except Exception as exc:
        logger.warning("audio_processing_fallback", error=str(exc))
        analysis = {
            "status": "uploaded",
            "file": saved_name,
            "note": "Audio saved; automated transcription unavailable",
        }

    logger.info("audio_uploaded", filename=file.filename, size=len(content), patient_id=patient_id)

    return FileUploadResponse(
        filename=file.filename or saved_name,
        content_type=file.content_type or "audio/unknown",
        analysis=analysis,
        status="processed",
    )


# ---------------------------------------------------------------------------
# POST /upload/wearable – wearable sensor data (HRV, EDA, etc.)
# ---------------------------------------------------------------------------

@router.post("/wearable", response_model=FileUploadResponse)
async def upload_wearable(
    file: UploadFile = File(...),
    patient_id: str = Form(default=""),
    data_type: str = Form(default="hrv", description="hrv | eda | mixed"),
    user: dict = Depends(get_current_user),
):
    """Upload wearable sensor data for analysis.

    Supports CSV and JSON formats containing HRV (RR intervals) or EDA data.
    """
    content = await file.read()
    if len(content) > _MAX_WEARABLE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")

    ext = Path(file.filename or "data.csv").suffix.lower()
    if ext not in (".csv", ".json"):
        raise HTTPException(status_code=400, detail="Wearable data must be CSV or JSON")

    # Save file
    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = _UPLOAD_DIR / "wearable" / saved_name
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.write_bytes(content)

    # Process through wearable sensor pipeline
    analysis = {}
    try:
        from multimodal.wearable_processor import WearableSensorProcessor
        processor = WearableSensorProcessor()

        if data_type == "hrv":
            if ext == ".csv":
                rr_intervals = processor.load_rr_from_csv(str(saved_path))
            else:
                rr_intervals = processor.load_from_json(str(saved_path), key="rr_intervals")
            hrv_result = processor.analyze_hrv(rr_intervals)
            analysis = hrv_result.__dict__ if hasattr(hrv_result, "__dict__") else hrv_result
        elif data_type == "eda":
            if ext == ".csv":
                eda_values = processor.load_eda_from_csv(str(saved_path))
            else:
                eda_values = processor.load_from_json(str(saved_path), key="eda_values")
            eda_result = processor.analyze_eda(eda_values)
            analysis = eda_result.__dict__ if hasattr(eda_result, "__dict__") else eda_result
        else:
            # Mixed: try both
            try:
                if ext == ".json":
                    with open(saved_path) as f:
                        raw = json.load(f)
                    if "rr_intervals" in raw:
                        hrv = processor.analyze_hrv(raw["rr_intervals"])
                        analysis["hrv"] = hrv.__dict__ if hasattr(hrv, "__dict__") else hrv
                    if "eda_values" in raw:
                        eda = processor.analyze_eda(raw["eda_values"])
                        analysis["eda"] = eda.__dict__ if hasattr(eda, "__dict__") else eda
                else:
                    analysis = {"note": "Use JSON format for mixed data types"}
            except Exception:
                analysis = {"note": "Could not parse mixed data"}

    except Exception as exc:
        logger.warning("wearable_processing_fallback", error=str(exc))
        analysis = {
            "status": "uploaded",
            "file": saved_name,
            "data_type": data_type,
            "note": "Wearable data saved; automated analysis unavailable",
        }

    logger.info("wearable_uploaded", filename=file.filename, data_type=data_type, patient_id=patient_id)

    return FileUploadResponse(
        filename=file.filename or saved_name,
        content_type=file.content_type or "application/octet-stream",
        analysis=analysis,
        status="processed",
    )


# ---------------------------------------------------------------------------
# POST /upload/video – medical video upload (endoscopy, ultrasound, etc.)
# ---------------------------------------------------------------------------

@router.post("/video", response_model=FileUploadResponse)
async def upload_video(
    file: UploadFile = File(...),
    patient_id: str = Form(default=""),
    context: str = Form(default=""),
    user: dict = Depends(get_current_user),
):
    """Upload a medical video for analysis.

    Supports MP4, WEBM, MOV, AVI formats. Key frames are extracted
    and processed through the multimodal pipeline.
    """
    allowed_types = ("video/mp4", "video/webm", "video/quicktime", "video/x-msvideo", "video/avi")
    if file.content_type and not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="File must be a video (MP4, WEBM, MOV, AVI)")

    content = await file.read()
    if len(content) > _MAX_VIDEO_SIZE:
        raise HTTPException(status_code=413, detail="Video too large (max 100 MB)")

    # Save file
    ext = Path(file.filename or "video.mp4").suffix or ".mp4"
    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = _UPLOAD_DIR / "video" / saved_name
    saved_path.parent.mkdir(parents=True, exist_ok=True)
    saved_path.write_bytes(content)

    # Process video (extract key frames, analyze)
    analysis = {}
    try:
        from multimodal.video_processor import VideoProcessor
        processor = VideoProcessor()
        analysis = processor.process(str(saved_path))
        if hasattr(analysis, "__dict__"):
            analysis = analysis.__dict__
    except Exception as exc:
        logger.warning("video_processing_fallback", error=str(exc))
        analysis = {
            "status": "uploaded",
            "file": saved_name,
            "note": "Video saved; automated analysis unavailable. Key frames can be reviewed manually.",
            "size_mb": round(len(content) / (1024 * 1024), 2),
        }

    logger.info("video_uploaded", filename=file.filename, size=len(content), patient_id=patient_id)

    return FileUploadResponse(
        filename=file.filename or saved_name,
        content_type=file.content_type or "video/unknown",
        analysis=analysis,
        status="processed",
    )
