"""Automated tests for Finger State Analyzer."""

import math
import pytest
from experiments.face_tracking.finger_analyzer import (
    FingerAnalyzer,
    FingerState,
    FingerStates,
)
from experiments.face_tracking.hand_tracker import HandLandmark, HandResult


def create_synthetic_hand(
    finger_open_states=(True, True, True, True, True),
    angle_rad=0.0,
    scale=1.0,
    handedness="Right",
) -> HandResult:
    """Helper creating synthetic 21 hand landmarks with configurable finger poses, rotation, and scale."""
    # Canonical unrotated 2D/3D base positions (x, y, z)
    # Wrist: (0.5, 0.7, 0.0)
    # Hand spans upward towards y=0.2
    wx, wy, wz = 0.5, 0.7, 0.0

    raw_pts = {}
    raw_pts[0] = (wx, wy, wz)  # Wrist

    # Thumb: 1(CMC), 2(MCP), 3(IP), 4(TIP)
    # Right hand thumb extends to the left (lower x), Left hand to the right
    thumb_dir = -1.0 if handedness.lower() == "right" else 1.0
    raw_pts[1] = (wx + 0.04 * thumb_dir, wy - 0.05, 0.0)
    raw_pts[2] = (wx + 0.08 * thumb_dir, wy - 0.10, 0.0)
    raw_pts[3] = (wx + 0.12 * thumb_dir, wy - 0.15, 0.0)
    if finger_open_states[0]:
        raw_pts[4] = (wx + 0.17 * thumb_dir, wy - 0.20, 0.0)  # Extended
    else:
        raw_pts[4] = (wx + 0.06 * thumb_dir, wy - 0.12, 0.05)  # Tucked across palm

    # Non-thumb fingers: (MCP, PIP, DIP, TIP)
    finger_x_offsets = {
        "index": (5, -0.06),
        "middle": (9, -0.01),
        "ring": (13, 0.04),
        "pinky": (17, 0.08),
    }

    for idx, (finger_name, (base_idx, x_off)) in enumerate(finger_x_offsets.items()):
        is_open = finger_open_states[idx + 1]
        mcp_x = wx + x_off * thumb_dir
        raw_pts[base_idx] = (mcp_x, wy - 0.18, 0.0)      # MCP
        raw_pts[base_idx + 1] = (mcp_x, wy - 0.28, 0.0)  # PIP
        raw_pts[base_idx + 2] = (mcp_x, wy - 0.36, 0.0)  # DIP

        if is_open:
            raw_pts[base_idx + 3] = (mcp_x, wy - 0.45, 0.0)  # TIP extended
        else:
            raw_pts[base_idx + 3] = (mcp_x, wy - 0.22, 0.06)  # TIP curled into fist

    # Apply 2D/3D rotation around wrist and scaling
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    landmarks = []
    pixel_landmarks = []
    for i in range(21):
        x, y, z = raw_pts[i]
        # Translate to origin at wrist
        dx = (x - wx) * scale
        dy = (y - wy) * scale
        dz = (z - wz) * scale

        # Rotate around Z axis
        rx = dx * cos_a - dy * sin_a + wx
        ry = dx * sin_a + dy * cos_a + wy
        rz = dz + wz

        px = int(round(rx * 640))
        py = int(round(ry * 480))

        landmarks.append(
            HandLandmark(
                x=rx,
                y=ry,
                z=rz,
                pixel_x=px,
                pixel_y=py,
            )
        )
        pixel_landmarks.append((px, py))

    return HandResult(
        hand_id=1,
        handedness=handedness,
        confidence=0.95,
        landmarks=landmarks,
        pixel_landmarks=pixel_landmarks,
    )


def test_open_hand_all_fingers_open():
    """Verify all 5 fingers are detected as OPEN in an open palm pose."""
    analyzer = FingerAnalyzer()
    hand = create_synthetic_hand(finger_open_states=(True, True, True, True, True))
    states = analyzer.analyze_hand(hand)

    assert states.thumb == FingerState.OPEN
    assert states.index == FingerState.OPEN
    assert states.middle == FingerState.OPEN
    assert states.ring == FingerState.OPEN
    assert states.pinky == FingerState.OPEN
    assert states.open_count == 5
    assert states.as_short_summary() == "T:O I:O M:O R:O P:O"


def test_fist_all_fingers_closed():
    """Verify all 5 fingers are detected as CLOSED in a fist pose."""
    analyzer = FingerAnalyzer()
    hand = create_synthetic_hand(finger_open_states=(False, False, False, False, False))
    states = analyzer.analyze_hand(hand)

    assert states.thumb == FingerState.CLOSED
    assert states.index == FingerState.CLOSED
    assert states.middle == FingerState.CLOSED
    assert states.ring == FingerState.CLOSED
    assert states.pinky == FingerState.CLOSED
    assert states.open_count == 0
    assert states.as_short_summary() == "T:C I:C M:C R:C P:C"


def test_pointing_pose():
    """Verify pointing pose (Index OPEN, others CLOSED)."""
    analyzer = FingerAnalyzer()
    hand = create_synthetic_hand(finger_open_states=(False, True, False, False, False))
    states = analyzer.analyze_hand(hand)

    assert states.thumb == FingerState.CLOSED
    assert states.index == FingerState.OPEN
    assert states.middle == FingerState.CLOSED
    assert states.ring == FingerState.CLOSED
    assert states.pinky == FingerState.CLOSED
    assert states.open_count == 1


def test_peace_sign_pose():
    """Verify peace / victory pose (Index & Middle OPEN, others CLOSED)."""
    analyzer = FingerAnalyzer()
    hand = create_synthetic_hand(finger_open_states=(False, True, True, False, False))
    states = analyzer.analyze_hand(hand)

    assert states.thumb == FingerState.CLOSED
    assert states.index == FingerState.OPEN
    assert states.middle == FingerState.OPEN
    assert states.ring == FingerState.CLOSED
    assert states.pinky == FingerState.CLOSED
    assert states.open_count == 2


def test_rotation_invariance():
    """Verify finger state detection is invariant under 3D hand rotation (90 deg, 180 deg)."""
    analyzer = FingerAnalyzer()

    for angle_deg in (45, 90, 180, 270):
        rad = math.radians(angle_deg)
        # Pointing pose rotated
        hand = create_synthetic_hand(
            finger_open_states=(False, True, False, False, False),
            angle_rad=rad,
        )
        states = analyzer.analyze_hand(hand)
        assert states.index == FingerState.OPEN, f"Failed at angle {angle_deg}"
        assert states.middle == FingerState.CLOSED, f"Failed at angle {angle_deg}"
        assert states.open_count == 1, f"Failed at angle {angle_deg}"


def test_scale_invariance():
    """Verify finger states remain accurate at different distances/scales from camera."""
    analyzer = FingerAnalyzer()

    for scale in (0.5, 0.8, 1.0, 1.5, 2.0):
        hand = create_synthetic_hand(
            finger_open_states=(True, True, False, False, False),
            scale=scale,
        )
        states = analyzer.analyze_hand(hand)
        assert states.thumb == FingerState.OPEN
        assert states.index == FingerState.OPEN
        assert states.middle == FingerState.CLOSED
        assert states.open_count == 2
