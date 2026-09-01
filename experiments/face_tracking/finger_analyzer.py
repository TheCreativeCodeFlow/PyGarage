"""Orientation-invariant, scale-normalized finger state analysis module."""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from .hand_tracker import HandLandmark, HandResult


class FingerState(str, Enum):
    """Discrete state of a human finger."""
    OPEN = "OPEN"
    CLOSED = "CLOSED"


@dataclass
class FingerStates:
    """Structured collection of all 5 finger states for a single hand."""
    thumb: FingerState = FingerState.CLOSED
    index: FingerState = FingerState.CLOSED
    middle: FingerState = FingerState.CLOSED
    ring: FingerState = FingerState.CLOSED
    pinky: FingerState = FingerState.CLOSED

    @property
    def open_count(self) -> int:
        """Total number of open fingers (0 to 5)."""
        return sum(
            1
            for state in (self.thumb, self.index, self.middle, self.ring, self.pinky)
            if state == FingerState.OPEN
        )

    def as_dict(self) -> Dict[str, str]:
        """Returns finger states as a dictionary."""
        return {
            "thumb": self.thumb.value,
            "index": self.index.value,
            "middle": self.middle.value,
            "ring": self.ring.value,
            "pinky": self.pinky.value,
        }

    def as_short_summary(self) -> str:
        """Returns concise single-line representation, e.g. 'T:O I:O M:C R:C P:C'."""
        t = "O" if self.thumb == FingerState.OPEN else "C"
        i = "O" if self.index == FingerState.OPEN else "C"
        m = "O" if self.middle == FingerState.OPEN else "C"
        r = "O" if self.ring == FingerState.OPEN else "C"
        p = "O" if self.pinky == FingerState.OPEN else "C"
        return f"T:{t} I:{i} M:{m} R:{r} P:{p}"


class FingerAnalyzer:
    """Interprets 21 hand landmarks into orientation-invariant 3D finger states."""

    @staticmethod
    def _dist3d(p1, p2) -> float:
        """Calculates 3D Euclidean distance between two landmarks or coordinate objects."""
        # Support objects with x, y, z attributes or indexable sequences
        if hasattr(p1, "x") and hasattr(p2, "x"):
            dx = p1.x - p2.x
            dy = p1.y - p2.y
            dz = getattr(p1, "z", 0.0) - getattr(p2, "z", 0.0)
        else:
            dx = p1[0] - p2[0]
            dy = p1[1] - p2[1]
            dz = (p1[2] - p2[2]) if len(p1) > 2 and len(p2) > 2 else 0.0
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    @staticmethod
    def _dot_product_cos(v1: Tuple[float, float, float], v2: Tuple[float, float, float]) -> float:
        """Computes cosine of angle between two 3D vectors."""
        dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
        mag1 = math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])
        mag2 = math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])
        if mag1 * mag2 < 1e-7:
            return 0.0
        return max(-1.0, min(1.0, dot / (mag1 * mag2)))

    def analyze_hand(self, hand: "HandResult") -> FingerStates:
        """Determines the OPEN/CLOSED state of all 5 fingers for a given hand.

        Args:
            hand: HandResult object containing at least 21 HandLandmarks.

        Returns:
            FingerStates dataclass with independent states for thumb, index, middle, ring, pinky.
        """
        lms = hand.landmarks
        if len(lms) < 21:
            return FingerStates()

        wrist = lms[0]
        middle_mcp = lms[9]
        pinky_mcp = lms[17]
        index_mcp = lms[5]

        # Reference scale: 3D palm dimension (Wrist to Middle MCP)
        palm_size = self._dist3d(wrist, middle_mcp)
        if palm_size < 1e-5:
            palm_size = 0.1  # Fallback epsilon

        # -------------------------------------------------------------
        # 1. Non-Thumb Fingers (Index, Middle, Ring, Pinky)
        # -------------------------------------------------------------
        # Base landmark indices for each finger (MCP, PIP, DIP, TIP)
        finger_bases = {
            "index": 5,
            "middle": 9,
            "ring": 13,
            "pinky": 17,
        }

        states = {}
        for name, base in finger_bases.items():
            mcp = lms[base]
            pip = lms[base + 1]
            dip = lms[base + 2]
            tip = lms[base + 3]

            d_tip_wrist = self._dist3d(tip, wrist)
            d_pip_wrist = self._dist3d(pip, wrist)
            d_tip_mcp = self._dist3d(tip, mcp)
            d_pip_mcp = self._dist3d(pip, mcp)

            # Ratio of tip-to-wrist vs pip-to-wrist (orientation-invariant)
            ratio_wrist = d_tip_wrist / (d_pip_wrist + 1e-6)
            ratio_mcp = d_tip_mcp / (d_pip_mcp + 1e-6)

            # Vector alignment from MCP->PIP to PIP->TIP
            v_base = (pip.x - mcp.x, pip.y - mcp.y, pip.z - mcp.z)
            v_tip = (tip.x - pip.x, tip.y - pip.y, tip.z - pip.z)
            cos_angle = self._dot_product_cos(v_base, v_tip)

            # Finger is open when tip is further from wrist than PIP and finger is uncurled
            is_open = (ratio_wrist > 1.05 and cos_angle > -0.1) or (ratio_wrist > 1.15 and ratio_mcp > 1.25)
            states[name] = FingerState.OPEN if is_open else FingerState.CLOSED

        # -------------------------------------------------------------
        # 2. Thumb Analysis
        # -------------------------------------------------------------
        # Thumb anatomy: CMC(1), MCP(2), IP(3), TIP(4)
        thumb_cmc = lms[1]
        thumb_mcp = lms[2]
        thumb_ip = lms[3]
        thumb_tip = lms[4]

        # Distance from thumb tip to pinky MCP normalized by palm size
        d_thumb_pinky = self._dist3d(thumb_tip, pinky_mcp)
        d_ip_pinky = self._dist3d(thumb_ip, pinky_mcp)
        d_thumb_index = self._dist3d(thumb_tip, index_mcp)

        ratio_thumb_pinky = d_thumb_pinky / (palm_size + 1e-6)
        ratio_thumb_tip_ip = d_thumb_pinky / (d_ip_pinky + 1e-6)

        # Thumb joint straightness angle
        v_thumb_prox = (thumb_mcp.x - thumb_cmc.x, thumb_mcp.y - thumb_cmc.y, thumb_mcp.z - thumb_cmc.z)
        v_thumb_dist = (thumb_tip.x - thumb_mcp.x, thumb_tip.y - thumb_mcp.y, thumb_tip.z - thumb_mcp.z)
        cos_thumb = self._dot_product_cos(v_thumb_prox, v_thumb_dist)

        # Thumb is extended when tip is away from palm/pinky MCP and aligned with thumb ray
        thumb_open = (
            (ratio_thumb_pinky > 0.68 and ratio_thumb_tip_ip > 1.02)
            or (d_thumb_index / palm_size > 0.52 and cos_thumb > 0.15)
        )
        states["thumb"] = FingerState.OPEN if thumb_open else FingerState.CLOSED

        return FingerStates(
            thumb=states["thumb"],
            index=states["index"],
            middle=states["middle"],
            ring=states["ring"],
            pinky=states["pinky"],
        )

    def analyze_hands(self, hands: List["HandResult"]) -> List["HandResult"]:
        """Processes a list of detected hands and attaches FingerStates to each."""
        for hand in hands:
            hand.finger_states = self.analyze_hand(hand)
        return hands
