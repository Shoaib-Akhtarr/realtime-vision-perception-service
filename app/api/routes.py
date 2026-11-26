from fastapi import APIRouter, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import time
from app.vision.detector import detector

router = APIRouter()

class DetectionResponse(BaseModel):
    inference_time_ms: float
    total_detections: int
    detections: List[Dict[str, Any]]

class SegmentationResponse(BaseModel):
    inference_time_ms: float
    mask_metadata: Dict[str, Any]

@router.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "Real-Time Vision & Perception Service",
        "cuda_available": False,
        "runtime": "CPU / ONNX / PyTorch Engine"
    }

@router.post("/api/v1/detect", response_model=DetectionResponse)
def detect_objects():
    """Performs real-time object detection and spatial coordinate extraction."""
    start = time.perf_counter()
    detections = detector.detect()
    elapsed = (time.perf_counter() - start) * 1000
    return DetectionResponse(
        inference_time_ms=round(elapsed, 2),
        total_detections=len(detections),
        detections=detections
    )

@router.post("/api/v1/track")
def track_objects():
    """Tracks detected objects across continuous video frames with temporal ID persistence."""
    start = time.perf_counter()
    detections = detector.detect()
    tracks = detector.update_tracks(detections)
    elapsed = (time.perf_counter() - start) * 1000
    return {
        "inference_time_ms": round(elapsed, 2),
        "active_tracks": len(tracks),
        "tracks": tracks
    }

@router.post("/api/v1/segment", response_model=SegmentationResponse)
def segment_frame():
    """Computes semantic segmentation pixel masks."""
    start = time.perf_counter()
    mask = detector.segment_mask()
    elapsed = (time.perf_counter() - start) * 1000
    return SegmentationResponse(
        inference_time_ms=round(elapsed, 2),
        mask_metadata=mask
    )
