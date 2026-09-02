"""Geometry-based hand gesture recognition engine with temporal stabilization."""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple, TYPE_CHECKING
import numpy as np

from .config import GestureConfig
from .finger_analyzer import FingerState, FingerStates

if TYPE_CHECKING:
    from .hand_tracker import HandLandmark, HandResult


class GestureType(str, Enum):
    """Discrete human hand gesture categories."""
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    POINT = "POINT"
    PEACE = "PEACE"
    THREE_FINGERS = "THREE_FINGERS"
    THUMBS_UP = "THUMBS_UP"
    THUMBS_DOWN = "THUMBS_DOWN"
    PINCH = "PINCH"
    NONE = "NONE"


@dataclass
class GestureResult:
    """Encapsulates the stabilized and raw gesture classifications for a hand."""
    gesture: GestureType
    raw_gesture: GestureType
    confidence: float = 1.0


class GestureDetector:
    """Interprets 21 hand landmarks and finger states into stable hand gestures."""

    def __init__(self, config: Optional[GestureConfig] = None):
        self._config = config or GestureConfig()
        # Per-hand debounce state: {hand_key: (current_stable_gesture, candidate_gesture, candidate_consecutive_count)}
        self._stabilizers: Dict[str, Tuple[GestureType, GestureType, int]] = {}

    @staticmethod
    def _dist3d(p1, p2) -> float:
        """Calculates 3D Euclidean distance between two landmark points."""
        if hasattr(p1, "x") and hasattr(p2, "x"):
            dx = p1.x - p2.x
            dy = p1.y - p2.y
            dz = getattr(p1, "z", 0.0) - getattr(p2, "z", 0.0)
        else:
            dx = p1[0] - p2[0]
            dy = p1[1] - p2[1]
            dz = (p1[2] - p2[2]) if len(p1) > 2 and len(p2) > 2 else 0.0
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def classify_raw_gesture(self, hand: "HandResult") -> GestureType:
        """Determines the instantaneous (single-frame) gesture from geometry and finger states."""
        lms = hand.landmarks
        if len(lms) < 21 or hand.finger_states is None:
            return GestureType.NONE

        fs: FingerStates = hand.finger_states
        wrist = lms[0]
        middle_mcp = lms[9]
        thumb_tip = lms[4]
        index_tip = lms[8]
        middle_tip = lms[12]
        thumb_mcp = lms[2]

        # Reference scale: 3D palm length (Wrist to Middle MCP)
        palm_size = self._dist3d(wrist, middle_mcp)
        if palm_size < 1e-5:
            palm_size = 0.1

        # 1. PINCH Gesture: Normalized distance between Thumb Tip and Index Tip
        d_thumb_index = self._dist3d(thumb_tip, index_tip)
        pinch_ratio = d_thumb_index / (palm_size + 1e-6)

        if pinch_ratio < self._config.pinch_threshold_ratio:
            return GestureType.PINCH

        # Extract discrete boolean finger states
        t_open = fs.thumb == FingerState.OPEN
        i_open = fs.index == FingerState.OPEN
        m_open = fs.middle == FingerState.OPEN
        r_open = fs.ring == FingerState.OPEN
        p_open = fs.pinky == FingerState.OPEN
        open_count = fs.open_count

        # 2. THUMBS_UP / THUMBS_DOWN:
        # Thumb is open, other 4 fingers are closed
        if t_open and not i_open and not m_open and not r_open and not p_open:
            # Vector from thumb MCP to thumb TIP in frame coordinates (y points downwards in image space)
            dy = thumb_tip.y - thumb_mcp.y
            dx = thumb_tip.x - thumb_mcp.x
            # Check vertical dominance
            if abs(dy) > abs(dx) * 0.7:
                if dy < -0.04:  # Tip is higher (smaller y in image space) than MCP -> UP
                    return GestureType.THUMBS_UP
                elif dy > 0.04:  # Tip is lower (larger y in image space) than MCP -> DOWN
                    return GestureType.THUMBS_DOWN

        # 3. POINT: Index open, other 3 non-thumb fingers closed
        if i_open and not m_open and not r_open and not p_open:
            return GestureType.POINT

        # 4. PEACE: Index & Middle open, Ring & Pinky closed
        if i_open and m_open and not r_open and not p_open:
            d_index_middle = self._dist3d(index_tip, middle_tip)
            if d_index_middle / palm_size > 0.12:
                return GestureType.PEACE

        # 5. THREE_FINGERS:
        # Pattern A: Index, Middle, Ring open, Pinky closed
        if i_open and m_open and r_open and not p_open:
            return GestureType.THREE_FINGERS
        # Pattern B: Thumb, Index, Middle open, Ring and Pinky closed
        if t_open and i_open and m_open and not r_open and not p_open:
            return GestureType.THREE_FINGERS

        # 6. FIST: All 4 main fingers closed (and not thumbs up/down)
        if not i_open and not m_open and not r_open and not p_open:
            return GestureType.FIST

        # 7. OPEN_PALM: All 5 fingers open (or at least 4 main + thumb)
        if open_count >= 5 or (i_open and m_open and r_open and p_open and t_open):
            return GestureType.OPEN_PALM
        elif open_count == 4 and i_open and m_open and r_open and p_open:
            return GestureType.OPEN_PALM

        return GestureType.NONE

    def detect_gestures(self, hands: List["HandResult"]) -> List["HandResult"]:
        """Processes a list of hands, recognizes gestures with temporal debouncing, and attaches to each hand.

        Args:
            hands: List of HandResult instances with populated finger_states.

        Returns:
            The modified list of HandResult instances with .gesture set.
        """
        if not self._config.enabled:
            for hand in hands:
                hand.gesture = GestureType.NONE.value
            return hands

        curr_keys: Set[str] = set()
        debounce_target = max(1, self._config.debounce_frames)

        for hand in hands:
            hkey = f"{hand.handedness}_{hand.hand_id}"
            curr_keys.add(hkey)

            raw_gesture = self.classify_raw_gesture(hand)

            # Retrieve or initialize debouncer for this hand
            if hkey in self._stabilizers:
                stable_g, candidate_g, count = self._stabilizers[hkey]
                if raw_gesture == candidate_g:
                    count += 1
                else:
                    candidate_g = raw_gesture
                    count = 1

                # If candidate reaches consecutive threshold, switch stable gesture
                if count >= debounce_target:
                    stable_g = candidate_g

                self._stabilizers[hkey] = (stable_g, candidate_g, count)
            else:
                stable_g = raw_gesture
                self._stabilizers[hkey] = (stable_g, raw_gesture, 1)

            hand.gesture = stable_g.value if isinstance(stable_g, GestureType) else str(stable_g)

        # Cleanup removed hands from stabilization memory
        removed_keys = set(self._stabilizers.keys()) - curr_keys
        for rk in removed_keys:
            self._stabilizers.pop(rk, None)

        return hands

    def reset(self) -> None:
        """Clears all stabilization buffers."""
        self._stabilizers.clear()
