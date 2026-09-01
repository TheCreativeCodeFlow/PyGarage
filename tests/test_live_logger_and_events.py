"""Automated tests for Live In-Memory Logger, Event Detector, and Log Panel."""

import time
import numpy as np
import pytest

from experiments.face_tracking.config import LogConfig, TrackingMode, VisualizerConfig
from experiments.face_tracking.event_detector import EventDetector
from experiments.face_tracking.face_tracker import FaceResult, FaceTrackingResult
from experiments.face_tracking.finger_analyzer import FingerState, FingerStates
from experiments.face_tracking.hand_tracker import HandLandmark, HandResult, HandsTrackingResult
from experiments.face_tracking.live_logger import LiveLogger, LogEvent
from experiments.face_tracking.log_panel import LogPanel
from experiments.face_tracking.tracker_manager import CombinedTrackingResult
from experiments.face_tracking.visualizer import Visualizer


def test_live_logger_in_memory_bounded_buffer():
    """Verify LiveLogger maintains a strictly bounded in-memory buffer without file I/O."""
    config = LogConfig(max_events=10)
    logger = LiveLogger(config)

    assert len(logger) == 0

    # Add 15 events to test FIFO eviction
    for i in range(15):
        logger.log("FACE", f"Event #{i}")

    assert len(logger) == 10
    events = logger.get_events()
    assert len(events) == 10
    assert events[0].message == "Event #5"
    assert events[-1].message == "Event #14"


def test_live_logger_clear_and_pause():
    """Verify LiveLogger clear, pause, and auto-scroll state management."""
    logger = LiveLogger(LogConfig(max_events=20))

    logger.log("SYSTEM", "Initialized")
    logger.log("FACE", "Face #1 detected")
    assert len(logger) == 2

    # Test Pause (freezes snapshot)
    assert logger.toggle_pause() is True
    assert logger.is_paused is True

    # Log new event while paused
    logger.log("HAND", "Left hand detected")
    # Buffer contains 3 events, but visible snapshot frozen at 2
    assert len(logger) == 3
    assert len(logger.get_events()) == 2

    # Unpause
    assert logger.toggle_pause() is False
    assert len(logger.get_events()) == 3

    # Test Clear
    logger.clear()
    assert len(logger) == 1
    assert logger.get_events()[-1].message == "Log buffer cleared"


def test_event_detector_face_transitions():
    """Verify EventDetector emits events on face appearance/disappearance with zero duplicate spam."""
    logger = LiveLogger(LogConfig(max_events=50))
    detector = EventDetector(perf_interval_sec=10.0)

    # Frame 1: 1 Face detected
    face1 = FaceResult(face_id=1, raw_landmarks=[], pixel_landmarks=[(100, 100)], bounding_box=(90, 90, 20, 20))
    res1 = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=FaceTrackingResult(detected=True, num_faces=1, faces=[face1]),
        hands=HandsTrackingResult(),
    )
    detector.update(res1, fps=60.0, logger=logger)

    assert len(logger) == 1
    assert logger.get_events()[-1].category == "FACE"
    assert "Face #1 detected" in logger.get_events()[-1].message

    # Frame 2: Same face still present -> Zero new events!
    detector.update(res1, fps=60.0, logger=logger)
    assert len(logger) == 1

    # Frame 3: Add second face
    face2 = FaceResult(face_id=2, raw_landmarks=[], pixel_landmarks=[(300, 100)], bounding_box=(290, 90, 20, 20))
    res2 = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=FaceTrackingResult(detected=True, num_faces=2, faces=[face1, face2]),
        hands=HandsTrackingResult(),
    )
    detector.update(res2, fps=60.0, logger=logger)

    assert len(logger) == 2
    assert "Face #2 detected" in logger.get_events()[-1].message

    # Frame 4: Face #1 lost, only Face #2 remaining
    res3 = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=FaceTrackingResult(detected=True, num_faces=1, faces=[face2]),
        hands=HandsTrackingResult(),
    )
    detector.update(res3, fps=60.0, logger=logger)

    assert len(logger) == 3
    assert "Face #1 lost" in logger.get_events()[-1].message


def test_event_detector_finger_transitions():
    """Verify EventDetector emits FINGER event ONLY when a finger state transitions."""
    logger = LiveLogger(LogConfig(max_events=50))
    detector = EventDetector(perf_interval_sec=10.0)

    lms = [HandLandmark(x=0.5, y=0.5, z=0.0, pixel_x=100, pixel_y=100) for _ in range(21)]

    # Frame 1: Hand with index OPEN, others CLOSED
    hand_f1 = HandResult(
        hand_id=1,
        handedness="Left",
        confidence=0.95,
        landmarks=lms,
        pixel_landmarks=[(100, 100)] * 21,
        finger_states=FingerStates(
            thumb=FingerState.CLOSED,
            index=FingerState.OPEN,
            middle=FingerState.CLOSED,
            ring=FingerState.CLOSED,
            pinky=FingerState.CLOSED,
        ),
    )
    res1 = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=FaceTrackingResult(),
        hands=HandsTrackingResult(detected=True, num_hands=1, hands=[hand_f1]),
    )
    detector.update(res1, fps=60.0, logger=logger)

    # Should have 1 HAND detection event
    assert len(logger) == 1
    assert "Left hand #1 detected" in logger.get_events()[-1].message

    # Frame 2: Same state -> Zero new events
    detector.update(res1, fps=60.0, logger=logger)
    assert len(logger) == 1

    # Frame 3: Index transitions from OPEN to CLOSED
    hand_f2 = HandResult(
        hand_id=1,
        handedness="Left",
        confidence=0.95,
        landmarks=lms,
        pixel_landmarks=[(100, 100)] * 21,
        finger_states=FingerStates(
            thumb=FingerState.CLOSED,
            index=FingerState.CLOSED,
            middle=FingerState.CLOSED,
            ring=FingerState.CLOSED,
            pinky=FingerState.CLOSED,
        ),
    )
    res2 = CombinedTrackingResult(
        mode=TrackingMode.FACE_AND_HANDS,
        face=FaceTrackingResult(),
        hands=HandsTrackingResult(detected=True, num_hands=1, hands=[hand_f2]),
    )
    detector.update(res2, fps=60.0, logger=logger)

    assert len(logger) == 2
    assert logger.get_events()[-1].category == "FINGER"
    assert "Index → CLOSED" in logger.get_events()[-1].message


def test_event_detector_throttled_performance():
    """Verify performance logging occurs at configured intervals, not every frame."""
    logger = LiveLogger(LogConfig(max_events=50))
    detector = EventDetector(perf_interval_sec=0.1)  # 100ms throttle for test

    res = CombinedTrackingResult()
    detector.update(res, fps=60.0, logger=logger)
    assert len(logger) == 0  # Initial update doesn't trigger immediately

    # Wait for interval to pass
    time.sleep(0.12)
    detector.update(res, fps=59.5, logger=logger)
    assert len(logger) == 1
    assert logger.get_events()[-1].category == "PERFORMANCE"
    assert "FPS: 59.5" in logger.get_events()[-1].message


def test_log_panel_canvas_rendering():
    """Verify LogPanel renders valid pixel buffer of expected dimensions."""
    logger = LiveLogger(LogConfig(max_events=20, panel_width=380))
    logger.log("SYSTEM", "Tracking initialized")
    logger.log("FACE", "Face #1 detected")
    logger.log("HAND", "Left hand #1 detected")
    logger.log("FINGER", "Left Hand #1 — Index → OPEN")

    panel = LogPanel(LogConfig(panel_width=380))
    tracking_result = CombinedTrackingResult()

    canvas = panel.render(logger=logger, tracking_result=tracking_result, fps=58.7, height=720)

    assert isinstance(canvas, np.ndarray)
    assert canvas.shape == (720, 380, 3)
    assert np.count_nonzero(canvas) > 0


def test_visualizer_composite_rendering():
    """Verify Visualizer horizontally stacks camera feed and log panel."""
    vis = Visualizer(VisualizerConfig(initial_show_log_panel=True))
    camera_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    log_canvas = np.full((720, 380, 3), 20, dtype=np.uint8)

    combined = CombinedTrackingResult()
    output = vis.render(camera_frame, combined, fps=60.0, log_panel_canvas=log_canvas)

    # Composite width = 1280 + 380 = 1660
    assert output.shape == (720, 1660, 3)

    # Test toggling log panel off
    vis.toggle_log_panel()
    output_no_panel = vis.render(camera_frame, combined, fps=60.0, log_panel_canvas=log_canvas)
    assert output_no_panel.shape == (720, 1280, 3)
