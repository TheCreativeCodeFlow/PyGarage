"""Tracker Manager coordinating independent Face, Hand, and Finger Analysis modules."""

import sys
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from .config import FaceTrackerConfig, GestureConfig, HandTrackerConfig, TrackingMode
from .face_tracker import FaceResult, FaceTracker, FaceTrackingResult
from .finger_analyzer import FingerAnalyzer
from .gesture_detector import GestureDetector
from .hand_tracker import HandResult, HandTracker, HandsTrackingResult


@dataclass
class CombinedTrackingResult:
    """Consolidated tracking and analysis output across all active models for a frame."""
    mode: TrackingMode = TrackingMode.FACE_AND_HANDS
    face: FaceTrackingResult = field(default_factory=FaceTrackingResult)
    hands: HandsTrackingResult = field(default_factory=HandsTrackingResult)

    @property
    def faces(self) -> List[FaceResult]:
        """Convenience accessor for detected faces."""
        return self.face.faces

    @property
    def hands_list(self) -> List[HandResult]:
        """Convenience accessor for detected hands."""
        return self.hands.hands

    @property
    def num_faces(self) -> int:
        """Total count of detected faces."""
        return self.face.num_faces

    @property
    def num_hands(self) -> int:
        """Total count of detected hands."""
        return self.hands.num_hands

    @property
    def face_detected(self) -> bool:
        """True if at least one face is detected."""
        return self.face.detected

    @property
    def hands_detected(self) -> bool:
        """True if at least one hand is detected."""
        return self.hands.detected


class TrackerManager:
    """Orchestrates multi-model execution, finger analysis, and dynamic mode switching."""

    def __init__(
        self,
        face_config: Optional[FaceTrackerConfig] = None,
        hand_config: Optional[HandTrackerConfig] = None,
        gesture_config: Optional[GestureConfig] = None,
        initial_mode: TrackingMode = TrackingMode.FACE_AND_HANDS,
    ):
        self._face_config = face_config or FaceTrackerConfig()
        self._hand_config = hand_config or HandTrackerConfig()
        self._gesture_config = gesture_config or GestureConfig()
        self._mode = initial_mode

        # Initialize independent tracking and analysis modules
        self._face_tracker: Optional[FaceTracker] = None
        self._hand_tracker: Optional[HandTracker] = None
        self._finger_analyzer = FingerAnalyzer()
        self._gesture_detector = GestureDetector(self._gesture_config)

        try:
            self._face_tracker = FaceTracker(self._face_config)
            self._hand_tracker = HandTracker(self._hand_config)
        except Exception as exc:
            print(f"[TrackerManager Error] Failed to initialize trackers: {exc}", file=sys.stderr)
            self.close()
            raise

    @property
    def mode(self) -> TrackingMode:
        """Current operational tracking mode."""
        return self._mode

    def set_mode(self, mode: TrackingMode) -> None:
        """Sets the operational tracking mode."""
        self._mode = mode
        print(f"[TrackerManager] Active tracking mode switched to: {self._mode.value}")

    def cycle_mode(self) -> TrackingMode:
        """Cycles to the next tracking mode: (Face + Hands -> Face Only -> Hands Only -> Face + Hands)."""
        mode_order = [
            TrackingMode.FACE_AND_HANDS,
            TrackingMode.FACE_ONLY,
            TrackingMode.HANDS_ONLY,
        ]
        curr_idx = mode_order.index(self._mode) if self._mode in mode_order else 0
        next_mode = mode_order[(curr_idx + 1) % len(mode_order)]
        self.set_mode(next_mode)
        return self._mode

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        is_mirrored: bool = True,
    ) -> CombinedTrackingResult:
        """Processes a video frame through active trackers and analysis pipelines.

        Args:
            frame: Input BGR frame.
            timestamp_ms: Monotonically increasing frame timestamp in ms.
            is_mirrored: Whether the frame has been horizontally mirrored.

        Returns:
            CombinedTrackingResult containing all face results, hand results, and finger states.
        """
        face_result = FaceTrackingResult()
        hands_result = HandsTrackingResult()

        # 1. Execute Multi-Face Tracker if enabled in current mode
        if self._mode in (TrackingMode.FACE_AND_HANDS, TrackingMode.FACE_ONLY):
            if self._face_tracker is not None:
                face_result = self._face_tracker.process_frame(frame, timestamp_ms)

        # 2. Execute Multi-Hand Tracker if enabled in current mode
        if self._mode in (TrackingMode.FACE_AND_HANDS, TrackingMode.HANDS_ONLY):
            if self._hand_tracker is not None:
                hands_result = self._hand_tracker.process_frame(frame, timestamp_ms, is_mirrored)

                # 3. Execute Finger State Analysis on all detected hands
                if hands_result.detected and hands_result.hands:
                    self._finger_analyzer.analyze_hands(hands_result.hands)

                    # 4. Execute Gesture Recognition with Temporal Stabilization
                    self._gesture_detector.detect_gestures(hands_result.hands)

        return CombinedTrackingResult(
            mode=self._mode,
            face=face_result,
            hands=hands_result,
        )

    def reset(self) -> None:
        """Re-initializes all underlying tracking pipelines."""
        if self._face_tracker is not None:
            self._face_tracker.reset()
        if self._hand_tracker is not None:
            self._hand_tracker.reset()
        self._gesture_detector.reset()

    def close(self) -> None:
        """Releases resources across all trackers."""
        if self._face_tracker is not None:
            self._face_tracker.close()
            self._face_tracker = None
        if self._hand_tracker is not None:
            self._hand_tracker.close()
            self._hand_tracker = None

    def __enter__(self) -> "TrackerManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
