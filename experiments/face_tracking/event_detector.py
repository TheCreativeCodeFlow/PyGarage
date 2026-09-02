"""Event Detection module analyzing tracking state transitions with zero duplicate frame spam."""

import time
from typing import Dict, Optional, Set

from .config import TrackingMode
from .live_logger import LiveLogger
from .tracker_manager import CombinedTrackingResult


class EventDetector:
    """Monitors frame-by-frame tracking state transitions and emits discrete events to LiveLogger."""

    def __init__(self, perf_interval_sec: float = 2.0):
        self._perf_interval = perf_interval_sec
        self._last_perf_time: float = time.perf_counter()

        # State tracking for transition detection
        self._prev_face_ids: Set[int] = set()
        self._prev_hand_keys: Set[str] = set()
        self._prev_finger_states: Dict[str, Dict[str, str]] = {}
        self._prev_gestures: Dict[str, str] = {}
        self._prev_mode: Optional[TrackingMode] = None

    def update(
        self,
        tracking_result: CombinedTrackingResult,
        fps: float,
        logger: LiveLogger,
    ) -> None:
        """Compares current tracking outputs against previous state and logs state transitions.

        Args:
            tracking_result: CombinedTrackingResult for the current frame.
            fps: Smoothed frame rate metric.
            logger: LiveLogger instance to receive events.
        """
        # -------------------------------------------------------------
        # 1. Tracking Mode Transitions
        # -------------------------------------------------------------
        if self._prev_mode is not None and self._prev_mode != tracking_result.mode:
            logger.log("SYSTEM", f"Tracking mode → {tracking_result.mode.value}")
        self._prev_mode = tracking_result.mode

        # -------------------------------------------------------------
        # 2. Face Detection & Loss Transitions
        # -------------------------------------------------------------
        curr_face_ids = {f.face_id for f in tracking_result.faces}

        # Newly detected faces
        for fid in sorted(curr_face_ids - self._prev_face_ids):
            logger.log("FACE", f"Face #{fid} detected")

        # Lost faces
        for fid in sorted(self._prev_face_ids - curr_face_ids):
            logger.log("FACE", f"Face #{fid} lost")

        self._prev_face_ids = curr_face_ids

        # -------------------------------------------------------------
        # 3. Hand Detection & Loss Transitions
        # -------------------------------------------------------------
        curr_hands = tracking_result.hands_list
        curr_hand_keys = {f"{h.handedness}_{h.hand_id}" for h in curr_hands}

        # Newly detected hands
        for hkey in sorted(curr_hand_keys - self._prev_hand_keys):
            h_type, h_id = hkey.split("_", 1)
            logger.log("HAND", f"{h_type} hand #{h_id} detected")

        # Lost hands
        for hkey in sorted(self._prev_hand_keys - curr_hand_keys):
            h_type, h_id = hkey.split("_", 1)
            logger.log("HAND", f"{h_type} hand #{h_id} lost")
            self._prev_finger_states.pop(hkey, None)
            self._prev_gestures.pop(hkey, None)

        self._prev_hand_keys = curr_hand_keys

        # -------------------------------------------------------------
        # 4. Finger State Change Transitions
        # -------------------------------------------------------------
        for hand in curr_hands:
            if hand.finger_states is None:
                continue

            hkey = f"{hand.handedness}_{hand.hand_id}"
            curr_states = hand.finger_states.as_dict()
            prev_states = self._prev_finger_states.get(hkey)

            if prev_states is not None:
                for finger_name in ("thumb", "index", "middle", "ring", "pinky"):
                    curr_val = curr_states.get(finger_name)
                    prev_val = prev_states.get(finger_name)
                    if curr_val and prev_val and curr_val != prev_val:
                        logger.log(
                            "FINGER",
                            f"{hand.handedness} Hand #{hand.hand_id} — {finger_name.title()} → {curr_val}",
                        )

            self._prev_finger_states[hkey] = curr_states

        # -------------------------------------------------------------
        # 5. Hand Gesture State Transitions
        # -------------------------------------------------------------
        for hand in curr_hands:
            if not hand.gesture or hand.gesture == "NONE":
                continue

            hkey = f"{hand.handedness}_{hand.hand_id}"
            prev_gesture = self._prev_gestures.get(hkey)

            if prev_gesture != hand.gesture:
                logger.log(
                    "GESTURE",
                    f"{hand.handedness} Hand #{hand.hand_id} → {hand.gesture}",
                )
                self._prev_gestures[hkey] = hand.gesture

        # -------------------------------------------------------------
        # 6. Throttled Periodic Performance Telemetry
        # -------------------------------------------------------------
        now = time.perf_counter()
        if now - self._last_perf_time >= self._perf_interval:
            logger.log(
                "PERFORMANCE",
                f"FPS: {fps:.1f} | Faces: {tracking_result.num_faces} | Hands: {tracking_result.num_hands}",
            )
            self._last_perf_time = now

    def reset(self) -> None:
        """Resets internal state memory."""
        self._prev_face_ids.clear()
        self._prev_hand_keys.clear()
        self._prev_finger_states.clear()
        self._prev_gestures.clear()
        self._prev_mode = None
        self._last_perf_time = time.perf_counter()
