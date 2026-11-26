from app.vision.detector import PerceptionDetector

def test_detector_inference():
    det = PerceptionDetector()
    results = det.detect(1920, 1080)
    assert len(results) > 0
    assert "class_name" in results[0]
    assert "bbox" in results[0]
    assert "spatial_coordinates" in results[0]

def test_temporal_tracking():
    det = PerceptionDetector()
    detections = det.detect()
    tracks = det.update_tracks(detections)
    assert len(tracks) == len(detections)
    assert "track_id" in tracks[0]

def test_segmentation_mask():
    det = PerceptionDetector()
    mask = det.segment_mask(640, 480)
    assert mask["mask_shape"] == [480, 640]
    assert "drivable_surface" in mask["pixel_coverage"]
