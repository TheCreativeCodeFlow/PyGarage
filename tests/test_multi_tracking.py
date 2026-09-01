"""Automated tests for Multi-Face & Multi-Hand Tracking with Entity IDs and Bounding Boxes."""

import numpy as np
import pytest

from experiments.face_tracking.config import (
    AppConfig,
    FaceTrackerConfig,
    HandTrackerConfig,
    TrackingMode,
    VisualizerConfig,
)
from experiments.face_tracking.face_tracker import FaceResult, FaceTrackingResult
from experiments.face_tracking.finger_analyzer import FingerAnalyzer, FingerState, FingerStates
from experiments.face_tracking.hand_tracker import HandLandmark, HandResult, HandsTrackingResult
from experiments.face_tracking.tracker_manager import CombinedTrackingResult, TrackerManager
from experiments.face_tracking.visualizer import Visualizer


def test_multi_face_result_and_bounding_box():
    """Verify FaceResult calculates valid bounding boxes and accessors."""
    # Synthetic face points centered at (200, 200) with span 60px
    pts_f1 = [(200 + (i % 20) * 3 - 30, 200 + (i // 20) * 3 - 30) for i in range(478)]
    # Synthetic face points centered at (450, 200) with span 60px
    pts_f2 = [(450 + (i % 20) * 3 - 30, 200 + (i // 20) * 3 - 30) for i in range(478)]

    face1 = FaceResult(
        face_id=1,
        raw_landmarks=[],
        pixel_landmarks=pts_f1,
        bounding_box=(160, 160, 80, 80),
    )
    face2 = FaceResult(
        face_id=2,
        raw_landmarks=[],
        pixel_landmarks=pts_f2,
        bounding_box=(410, 160, 80, 80),
    )

    assert face1.face_id == 1
    assert face2.face_id == 2
    assert face1.center == (200, 200)
    assert face2.center == (450, 200)

    result = FaceTrackingResult(
        detected=True,
        num_faces=2,
        faces=[face1, face2],
    )

    assert result.num_faces == 2
    assert len(result.pixel_landmarks) == 2
    assert result.total_landmarks_per_face == 478


def test_multi_hand_result_and_finger_states():
    """Verify multiple HandResult objects maintain independent entity states."""
    analyzer = FingerAnalyzer()

    # Hand 1: Left hand
    lms1 = [HandLandmark(x=0.2, y=0.5, z=0.0, pixel_x=100 + i * 2, pixel_y=200 + i * 2) for i in range(21)]
    hand1 = HandResult(
        hand_id=1,
        handedness="Left",
        confidence=0.96,
        landmarks=lms1,
        pixel_landmarks=[lm.as_pixel_tuple() for lm in lms1],
        bounding_box=(90, 190, 60, 60),
    )

    # Hand 2: Right hand
    lms2 = [HandLandmark(x=0.7, y=0.5, z=0.0, pixel_x=450 + i * 2, pixel_y=200 + i * 2) for i in range(21)]
    hand2 = HandResult(
        hand_id=2,
        handedness="Right",
        confidence=0.93,
        landmarks=lms2,
        pixel_landmarks=[lm.as_pixel_tuple() for lm in lms2],
        bounding_box=(440, 190, 60, 60),
    )

    hands_res = HandsTrackingResult(
        detected=True,
        num_hands=2,
        hands=[hand1, hand2],
    )

    analyzer.analyze_hands(hands_res.hands)

    assert hands_res.num_hands == 2
    assert hands_res.hands[0].finger_states is not None
    assert hands_res.hands[1].finger_states is not None
    assert hands_res.left_hand is hand1
    assert hands_res.right_hand is hand2


def test_tracker_manager_multi_entity():
    """Verify TrackerManager coordinates multi-face and multi-hand tracking."""
    mgr = TrackerManager(
        face_config=FaceTrackerConfig(num_faces=4),
        hand_config=HandTrackerConfig(num_hands=4),
        initial_mode=TrackingMode.FACE_AND_HANDS,
    )

    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    res = mgr.process_frame(dummy)

    assert isinstance(res, CombinedTrackingResult)
    assert res.num_faces == 0
    assert res.num_hands == 0
    assert res.mode == TrackingMode.FACE_AND_HANDS

    mgr.close()


def test_visualizer_multi_entity_rendering():
    """Verify Visualizer renders multi-face boxes, multi-hand bones, and finger states."""
    vis = Visualizer(VisualizerConfig(initial_show_boxes=True, initial_show_dots=True))
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 2 Faces
    pts_f1 = [(150 + i % 20, 150 + i // 20) for i in range(478)]
    pts_f2 = [(400 + i % 20, 150 + i // 20) for i in range(478)]
    face1 = FaceResult(face_id=1, raw_landmarks=[], pixel_landmarks=pts_f1, bounding_box=(140, 140, 60, 60))
    face2 = FaceResult(face_id=2, raw_landmarks=[], pixel_landmarks=pts_f2, bounding_box=(390, 140, 60, 60))
    face_res = FaceTrackingResult(detected=True, num_faces=2, faces=[face1, face2])

    # 2 Hands with FingerStates
    lms1 = [HandLandmark(x=0.2, y=0.6, z=0.0, pixel_x=120 + i * 2, pixel_y=300 + i * 2) for i in range(21)]
    lms2 = [HandLandmark(x=0.7, y=0.6, z=0.0, pixel_x=420 + i * 2, pixel_y=300 + i * 2) for i in range(21)]

    hand1 = HandResult(
        hand_id=1,
        handedness="Left",
        confidence=0.98,
        landmarks=lms1,
        pixel_landmarks=[lm.as_pixel_tuple() for lm in lms1],
        bounding_box=(110, 290, 60, 60),
        finger_states=FingerStates(
            thumb=FingerState.OPEN,
            index=FingerState.OPEN,
            middle=FingerState.OPEN,
            ring=FingerState.OPEN,
            pinky=FingerState.OPEN,
        ),
    )
    hand2 = HandResult(
        hand_id=2,
        handedness="Right",
        confidence=0.94,
        landmarks=lms2,
        pixel_landmarks=[lm.as_pixel_tuple() for lm in lms2],
        bounding_box=(410, 290, 60, 60),
        finger_states=FingerStates(
            thumb=FingerState.CLOSED,
            index=FingerState.OPEN,
            middle=FingerState.CLOSED,
            ring=FingerState.CLOSED,
            pinky=FingerState.CLOSED,
        ),
    )
    hands_res = HandsTrackingResult(detected=True, num_hands=2, hands=[hand1, hand2])

    combined = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=face_res,
        hands=hands_res,
    )

    rendered = vis.render(frame.copy(), combined, fps=58.2)
    assert rendered.shape == frame.shape
    assert np.count_nonzero(rendered) > 0

    # Test bounding box toggle
    assert vis.toggle_bounding_boxes() is False
    assert vis.toggle_bounding_boxes() is True
