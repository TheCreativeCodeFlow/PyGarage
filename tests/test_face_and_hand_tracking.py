"""Automated tests for PyGarage Face & Hand Tracking Expansion."""

import numpy as np
import pytest

from experiments.face_tracking.config import (
    AppConfig,
    CameraConfig,
    FaceTrackerConfig,
    HandTrackerConfig,
    TrackingMode,
    VisualizerConfig,
    DEFAULT_HAND_MODEL_PATH,
)
from experiments.face_tracking.face_tracker import FaceTracker, FaceTrackingResult
from experiments.face_tracking.hand_tracker import (
    HandLandmark,
    HandResult,
    HandTracker,
    HandsTrackingResult,
)
from experiments.face_tracking.tracker_manager import (
    CombinedTrackingResult,
    TrackerManager,
)
from experiments.face_tracking.utils import ensure_model_file
from experiments.face_tracking.visualizer import Visualizer


def test_hand_model_file_exists():
    """Verify hand landmarker model file is available."""
    path = ensure_model_file(DEFAULT_HAND_MODEL_PATH)
    assert path.exists()
    assert path.stat().st_size > 0


def test_hand_data_structures():
    """Verify HandLandmark, HandResult, and HandsTrackingResult properties and accessors."""
    # Create 21 synthetic landmarks
    landmarks = [
        HandLandmark(
            x=0.5,
            y=0.5,
            z=0.0,
            pixel_x=100 + i * 5,
            pixel_y=200 + i * 10,
        )
        for i in range(21)
    ]
    pixel_coords = [lm.as_pixel_tuple() for lm in landmarks]

    hand = HandResult(
        handedness="Left",
        confidence=0.98,
        landmarks=landmarks,
        pixel_landmarks=pixel_coords,
    )

    assert hand.handedness == "Left"
    assert hand.confidence == 0.98
    assert hand.wrist.pixel_x == 100
    assert hand.thumb_tip.pixel_x == 120
    assert hand.index_tip.pixel_x == 140
    assert hand.middle_tip.pixel_x == 160
    assert hand.ring_tip.pixel_x == 180
    assert hand.pinky_tip.pixel_x == 200

    # Test palm center calculation
    cx, cy = hand.palm_center
    assert isinstance(cx, int) and isinstance(cy, int)

    # Test HandsTrackingResult left/right properties
    right_hand = HandResult(
        handedness="Right",
        confidence=0.95,
        landmarks=landmarks,
        pixel_landmarks=pixel_coords,
    )
    result = HandsTrackingResult(
        detected=True,
        num_hands=2,
        hands=[hand, right_hand],
    )

    assert result.left_hand is hand
    assert result.right_hand is right_hand


def test_hand_tracker_blank_frame():
    """Verify HandTracker runs without errors on blank frames."""
    tracker = HandTracker(HandTrackerConfig())
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    res = tracker.process_frame(blank_frame, is_mirrored=True)
    assert isinstance(res, HandsTrackingResult)
    assert res.detected is False
    assert res.num_hands == 0
    assert res.left_hand is None
    assert res.right_hand is None

    tracker.reset()
    tracker.close()


def test_tracker_manager_modes():
    """Verify TrackerManager mode switching and selective execution."""
    mgr = TrackerManager(initial_mode=TrackingMode.FACE_AND_HANDS)
    assert mgr.mode == TrackingMode.FACE_AND_HANDS

    # Cycle to FACE_ONLY
    mode2 = mgr.cycle_mode()
    assert mode2 == TrackingMode.FACE_ONLY

    # Cycle to HANDS_ONLY
    mode3 = mgr.cycle_mode()
    assert mode3 == TrackingMode.HANDS_ONLY

    # Cycle back to FACE_AND_HANDS
    mode4 = mgr.cycle_mode()
    assert mode4 == TrackingMode.FACE_AND_HANDS

    # Process frame in FACE_AND_HANDS mode
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    res = mgr.process_frame(dummy)
    assert isinstance(res, CombinedTrackingResult)
    assert res.mode == TrackingMode.FACE_AND_HANDS

    # Switch to HANDS_ONLY and verify face tracker is not invoked
    mgr.set_mode(TrackingMode.HANDS_ONLY)
    res_hands = mgr.process_frame(dummy)
    assert res_hands.face.detected is False

    mgr.close()


def test_visualizer_face_and_hands():
    """Verify Visualizer renders face mesh, hand skeleton, and handedness tags."""
    vis = Visualizer()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Build mock combined result with 1 face and 2 hands
    face_landmarks = [(320 + i % 50, 200 + i % 50) for i in range(478)]
    face_res = FaceTrackingResult(
        detected=True,
        num_faces=1,
        pixel_landmarks=[face_landmarks],
    )

    hand_lms = [
        HandLandmark(x=0.5, y=0.5, z=0.0, pixel_x=100 + i * 2, pixel_y=300 + i * 2)
        for i in range(21)
    ]
    left_hand = HandResult(
        handedness="Left",
        confidence=0.92,
        landmarks=hand_lms,
        pixel_landmarks=[lm.as_pixel_tuple() for lm in hand_lms],
    )
    right_hand = HandResult(
        handedness="Right",
        confidence=0.88,
        landmarks=hand_lms,
        pixel_landmarks=[lm.as_pixel_tuple() for lm in hand_lms],
    )

    hands_res = HandsTrackingResult(
        detected=True,
        num_hands=2,
        hands=[left_hand, right_hand],
    )

    combined = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=face_res,
        hands=hands_res,
    )

    vis.show_dots = True
    vis.show_face_mesh = True
    vis.show_hand_connections = True
    vis.show_hud = True

    rendered = vis.render(frame.copy(), combined, fps=59.4)
    assert rendered.shape == frame.shape
    assert np.count_nonzero(rendered) > 0

    # Test toggles
    assert vis.toggle_hand_connections() is False
    assert vis.toggle_hand_connections() is True
    assert vis.toggle_face_mesh() is False
    assert vis.toggle_face_mesh() is True
