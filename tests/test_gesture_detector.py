"""Automated tests for Geometry-Based Gesture Recognition Engine."""

import math
import pytest
from experiments.face_tracking.config import GestureConfig
from experiments.face_tracking.finger_analyzer import FingerState, FingerStates
from experiments.face_tracking.gesture_detector import (
    GestureDetector,
    GestureType,
)
from experiments.face_tracking.hand_tracker import HandLandmark, HandResult


def create_synthetic_hand_landmarks(
    thumb_pose="neutral",  # neutral, open, up, down, pinch
    index_open=False,
    middle_open=False,
    ring_open=False,
    pinky_open=False,
    handedness="Right",
) -> HandResult:
    """Helper constructing synthetic 21 hand landmarks and attached FingerStates."""
    wx, wy, wz = 0.5, 0.7, 0.0
    raw_pts = {}
    raw_pts[0] = (wx, wy, wz)  # Wrist

    # Base palm landmarks
    raw_pts[1] = (wx - 0.04, wy - 0.06, 0.0)  # Thumb CMC
    raw_pts[2] = (wx - 0.08, wy - 0.12, 0.0)  # Thumb MCP
    raw_pts[3] = (wx - 0.12, wy - 0.16, 0.0)  # Thumb IP

    # Thumb Tip based on pose
    if thumb_pose == "up":
        raw_pts[4] = (wx - 0.08, wy - 0.22, 0.0)  # Tip higher (smaller y) than MCP
    elif thumb_pose == "down":
        raw_pts[4] = (wx - 0.08, wy - 0.04, 0.0)  # Tip lower (larger y) than MCP
    elif thumb_pose == "pinch":
        # Thumb tip positioned very close to index tip
        raw_pts[4] = (wx - 0.06, wy - 0.44, 0.0)
    elif thumb_pose == "open":
        raw_pts[4] = (wx - 0.18, wy - 0.20, 0.0)  # Extended out
    else:
        raw_pts[4] = (wx - 0.06, wy - 0.14, 0.05)  # Neutral / Tucked

    # Non-thumb fingers
    finger_configs = [
        ("index", 5, -0.06, index_open),
        ("middle", 9, -0.01, middle_open),
        ("ring", 13, 0.04, ring_open),
        ("pinky", 17, 0.08, pinky_open),
    ]

    for name, base_idx, x_off, is_open in finger_configs:
        mcp_x = wx + x_off
        raw_pts[base_idx] = (mcp_x, wy - 0.18, 0.0)
        raw_pts[base_idx + 1] = (mcp_x, wy - 0.28, 0.0)
        raw_pts[base_idx + 2] = (mcp_x, wy - 0.36, 0.0)
        if thumb_pose == "pinch" and name == "index":
            raw_pts[base_idx + 3] = (wx - 0.06, wy - 0.44, 0.0)  # Touches thumb tip
        elif is_open:
            raw_pts[base_idx + 3] = (mcp_x, wy - 0.45, 0.0)  # Tip extended
        else:
            raw_pts[base_idx + 3] = (mcp_x, wy - 0.22, 0.06)  # Tip curled

    landmarks = []
    pixel_landmarks = []
    for i in range(21):
        x, y, z = raw_pts[i]
        px = int(round(x * 640))
        py = int(round(y * 480))
        landmarks.append(HandLandmark(x=x, y=y, z=z, pixel_x=px, pixel_y=py))
        pixel_landmarks.append((px, py))

    thumb_state = FingerState.OPEN if thumb_pose in ("open", "up", "down") else FingerState.CLOSED
    finger_states = FingerStates(
        thumb=thumb_state,
        index=FingerState.OPEN if (index_open or thumb_pose == "pinch") else FingerState.CLOSED,
        middle=FingerState.OPEN if middle_open else FingerState.CLOSED,
        ring=FingerState.OPEN if ring_open else FingerState.CLOSED,
        pinky=FingerState.OPEN if pinky_open else FingerState.CLOSED,
    )

    return HandResult(
        hand_id=1,
        handedness=handedness,
        confidence=0.95,
        landmarks=landmarks,
        pixel_landmarks=pixel_landmarks,
        finger_states=finger_states,
    )


def test_open_palm_gesture():
    """Verify all 5 fingers open is classified as OPEN_PALM."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="open",
        index_open=True,
        middle_open=True,
        ring_open=True,
        pinky_open=True,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.OPEN_PALM.value


def test_fist_gesture():
    """Verify all 4 fingers closed is classified as FIST."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="neutral",
        index_open=False,
        middle_open=False,
        ring_open=False,
        pinky_open=False,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.FIST.value


def test_point_gesture():
    """Verify index open and middle/ring/pinky closed is classified as POINT."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="neutral",
        index_open=True,
        middle_open=False,
        ring_open=False,
        pinky_open=False,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.POINT.value


def test_peace_gesture():
    """Verify index & middle open, ring & pinky closed is classified as PEACE."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="neutral",
        index_open=True,
        middle_open=True,
        ring_open=False,
        pinky_open=False,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.PEACE.value


def test_three_fingers_gesture():
    """Verify 3 fingers open is classified as THREE_FINGERS."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="neutral",
        index_open=True,
        middle_open=True,
        ring_open=True,
        pinky_open=False,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.THREE_FINGERS.value


def test_thumbs_up_gesture():
    """Verify thumb open pointing upward is classified as THUMBS_UP."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="up",
        index_open=False,
        middle_open=False,
        ring_open=False,
        pinky_open=False,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.THUMBS_UP.value


def test_thumbs_down_gesture():
    """Verify thumb open pointing downward is classified as THUMBS_DOWN."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="down",
        index_open=False,
        middle_open=False,
        ring_open=False,
        pinky_open=False,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.THUMBS_DOWN.value


def test_pinch_gesture():
    """Verify thumb tip and index tip close together is classified as PINCH."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))
    hand = create_synthetic_hand_landmarks(
        thumb_pose="pinch",
        index_open=True,
        middle_open=True,
        ring_open=True,
        pinky_open=True,
    )
    detector.detect_gestures([hand])
    assert hand.gesture == GestureType.PINCH.value


def test_temporal_stabilization_debouncing():
    """Verify single-frame noise does not immediately switch the active gesture until debounce_frames are met."""
    detector = GestureDetector(GestureConfig(debounce_frames=3))

    fist_hand = create_synthetic_hand_landmarks(thumb_pose="neutral", index_open=False, middle_open=False, ring_open=False, pinky_open=False)
    peace_hand = create_synthetic_hand_landmarks(thumb_pose="neutral", index_open=True, middle_open=True, ring_open=False, pinky_open=False)

    # Frame 1: Establish FIST as stable
    detector.detect_gestures([fist_hand])
    assert fist_hand.gesture == GestureType.FIST.value

    # Frame 2: Transient PEACE glitch (1st frame of candidate) -> should remain FIST
    detector.detect_gestures([peace_hand])
    assert peace_hand.gesture == GestureType.FIST.value

    # Frame 3: 2nd frame of PEACE candidate -> still FIST
    detector.detect_gestures([peace_hand])
    assert peace_hand.gesture == GestureType.FIST.value

    # Frame 4: 3rd frame of PEACE candidate -> reaches threshold of 3, switches to PEACE!
    detector.detect_gestures([peace_hand])
    assert peace_hand.gesture == GestureType.PEACE.value


def test_multi_hand_independent_gestures():
    """Verify Left and Right hands have independent gesture states and stabilization memory."""
    detector = GestureDetector(GestureConfig(debounce_frames=1))

    left_hand = create_synthetic_hand_landmarks(
        thumb_pose="neutral",
        index_open=True,
        middle_open=True,
        ring_open=False,
        pinky_open=False,
        handedness="Left",
    )
    left_hand.hand_id = 1

    right_hand = create_synthetic_hand_landmarks(
        thumb_pose="pinch",
        index_open=True,
        middle_open=False,
        ring_open=False,
        pinky_open=False,
        handedness="Right",
    )
    right_hand.hand_id = 2

    detector.detect_gestures([left_hand, right_hand])

    assert left_hand.gesture == GestureType.PEACE.value
    assert right_hand.gesture == GestureType.PINCH.value


def test_main_cli_argument_parsing(monkeypatch):
    """Verify main.py parse_arguments and AppConfig generation without NameErrors."""
    import sys
    from experiments.face_tracking.main import parse_arguments, map_cli_mode
    from experiments.face_tracking.config import AppConfig

    monkeypatch.setattr(sys, "argv", ["main.py", "--max-faces", "2", "--max-hands", "2"])
    args = parse_arguments()
    assert args.max_faces == 2
    assert args.max_hands == 2
    assert args.no_gestures is False

    app_cfg = AppConfig()
    assert app_cfg.gestures.enabled is True

