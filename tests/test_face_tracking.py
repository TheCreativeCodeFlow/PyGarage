"""Automated tests for PyGarage Face Tracking Experiment."""

import numpy as np
import pytest
from pathlib import Path

from experiments.face_tracking.config import (
    AppConfig,
    CameraConfig,
    TrackerConfig,
    VisualizerConfig,
    DEFAULT_MODEL_PATH,
)
from experiments.face_tracking.face_tracker import FaceTracker, FaceTrackingResult
from experiments.face_tracking.utils import (
    FPSCounter,
    denormalize_coordinate,
    ensure_model_file,
)
from experiments.face_tracking.visualizer import Visualizer


def test_config_defaults():
    """Verify default configuration objects initialize with sane values."""
    app_cfg = AppConfig()
    assert app_cfg.camera.camera_id == 0
    assert app_cfg.camera.target_width == 1280
    assert app_cfg.camera.target_height == 720
    assert app_cfg.camera.mirror is True
    assert app_cfg.tracker.num_faces == 1
    assert app_cfg.visualizer.initial_show_dots is True
    assert app_cfg.visualizer.initial_show_mesh is False
    assert app_cfg.visualizer.initial_show_hud is True


def test_fps_counter():
    """Verify FPS counter updates and returns reasonable metrics."""
    counter = FPSCounter(window_size=5)
    assert counter.fps == 0.0

    # Simulate 5 frames
    for _ in range(5):
        fps = counter.update()

    assert isinstance(fps, float)
    assert counter.fps >= 0.0


def test_denormalize_coordinate():
    """Verify landmark coordinate denormalization and boundary clamping."""
    width, height = 640, 480

    # Center point
    cx, cy = denormalize_coordinate(0.5, 0.5, width, height)
    assert cx == 320
    assert cy == 240

    # Top-left corner
    x0, y0 = denormalize_coordinate(0.0, 0.0, width, height)
    assert x0 == 0
    assert y0 == 0

    # Bottom-right corner
    x1, y1 = denormalize_coordinate(1.0, 1.0, width, height)
    assert x1 == 639
    assert y1 == 479

    # Out of bounds clamping (negative & overflow)
    clamped_neg_x, clamped_neg_y = denormalize_coordinate(-0.5, -0.2, width, height)
    assert clamped_neg_x == 0
    assert clamped_neg_y == 0

    clamped_pos_x, clamped_pos_y = denormalize_coordinate(1.5, 2.0, width, height)
    assert clamped_pos_x == 639
    assert clamped_pos_y == 479


def test_ensure_model_file():
    """Verify model file resolution succeeds on existing model."""
    path = ensure_model_file(DEFAULT_MODEL_PATH)
    assert path.exists()
    assert path.stat().st_size > 0


def test_face_tracker_pipeline():
    """Verify FaceTracker initialization and frame processing on synthetic frames."""
    tracker = FaceTracker(TrackerConfig())
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Frame 1: Blank frame (no face)
    res1 = tracker.process_frame(dummy_frame)
    assert isinstance(res1, FaceTrackingResult)
    assert res1.detected is False
    assert res1.num_faces == 0
    assert res1.total_landmarks_per_face == 0

    # Frame 2: Sequential frame (tests monotonic timestamp handling)
    res2 = tracker.process_frame(dummy_frame)
    assert res2.detected is False

    # Test tracker reset
    tracker.reset()
    res3 = tracker.process_frame(dummy_frame)
    assert res3.detected is False

    tracker.close()


def test_face_tracker_detection_with_synthetic_face():
    """Verify face tracker detects synthetic face and extracts 478 landmarks without crashing."""
    import cv2
    tracker = FaceTracker(TrackerConfig())
    img = np.full((480, 640, 3), 128, dtype=np.uint8)
    cv2.circle(img, (320, 240), 100, (200, 200, 200), -1)
    cv2.circle(img, (280, 200), 15, (50, 50, 50), -1)
    cv2.circle(img, (360, 200), 15, (50, 50, 50), -1)
    cv2.ellipse(img, (320, 280), (40, 20), 0, 0, 180, (50, 50, 50), -1)

    res = tracker.process_frame(img)
    assert isinstance(res, FaceTrackingResult)
    assert res.detected is True
    assert res.num_faces == 1
    assert res.total_landmarks_per_face == 478
    assert len(res.pixel_landmarks[0]) == 478

    # Verify coordinates are in valid range
    for x, y in res.pixel_landmarks[0]:
        assert 0 <= x < 640
        assert 0 <= y < 480

    tracker.close()



def test_visualizer_rendering():
    """Verify visualizer drawing, toggling, and HUD overlay on synthetic frames."""
    vis = Visualizer()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Render without detections
    empty_result = FaceTrackingResult()
    out = vis.render(frame.copy(), empty_result, fps=60.0)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8

    # Test toggles
    assert vis.show_dots is True
    assert vis.show_mesh is False
    assert vis.show_hud is True

    vis.toggle_mesh()
    assert vis.show_mesh is True

    vis.toggle_dots()
    assert vis.show_dots is False

    vis.toggle_hud()
    assert vis.show_hud is False

    # Render with synthetic 478 landmark points
    synthetic_landmarks = [(i % 640, (i * 2) % 480) for i in range(478)]
    synthetic_result = FaceTrackingResult(
        detected=True,
        num_faces=1,
        pixel_landmarks=[synthetic_landmarks],
    )

    vis.show_dots = True
    vis.show_mesh = True
    vis.show_hud = True

    annotated = vis.render(frame.copy(), synthetic_result, fps=58.5)
    assert annotated.shape == frame.shape
    # Frame should now contain non-zero pixel values from rendering
    assert np.count_nonzero(annotated) > 0
