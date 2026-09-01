"""Right-side Live Detection Log and Telemetry Panel UI renderer."""

from typing import List, Optional
import cv2
import numpy as np

from .config import LogConfig
from .live_logger import LiveLogger, LogEvent
from .tracker_manager import CombinedTrackingResult


class LogPanel:
    """Renders a dedicated, high-contrast right-side telemetry panel canvas."""

    def __init__(self, config: Optional[LogConfig] = None):
        self._config = config or LogConfig()

    def render(
        self,
        logger: LiveLogger,
        tracking_result: CombinedTrackingResult,
        fps: float,
        height: int,
    ) -> np.ndarray:
        """Renders the complete telemetry panel for the current frame.

        Args:
            logger: LiveLogger instance providing transient session events.
            tracking_result: Latest CombinedTrackingResult with live current state.
            fps: Smoothed frames-per-second metric.
            height: Pixel height matching the camera video frame.

        Returns:
            A NumPy BGR image buffer of shape (height, panel_width, 3).
        """
        width = self._config.panel_width
        canvas = np.full((height, width, 3), self._config.bg_color, dtype=np.uint8)

        # Draw left border line separating camera view from log panel
        cv2.line(canvas, (0, 0), (0, height - 1), self._config.border_color, 1, cv2.LINE_AA)

        header_height = 80
        footer_height = 110
        stream_height = height - header_height - footer_height

        # Render Sections
        self._draw_header(canvas, logger, width, header_height)
        self._draw_event_stream(canvas, logger, width, header_height, stream_height)
        self._draw_footer(canvas, tracking_result, fps, width, height, footer_height)

        return canvas

    def _draw_header(
        self,
        canvas: np.ndarray,
        logger: LiveLogger,
        width: int,
        height: int,
    ) -> None:
        """Draws the live log panel header with status indicators and privacy notice."""
        # Header background
        cv2.rectangle(canvas, (1, 0), (width, height), self._config.header_bg_color, -1)
        cv2.line(canvas, (1, height), (width, height), self._config.border_color, 1, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Title
        cv2.putText(
            canvas,
            "LIVE DETECTION LOG",
            (14, 25),
            font,
            0.52,
            self._config.title_color,
            1,
            cv2.LINE_AA,
        )

        # Pulsing Live Indicator + Privacy Notice
        cv2.circle(canvas, (19, 44), 4, self._config.live_dot_color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "LIVE  |  SESSION ONLY  |  NOT SAVED",
            (30, 48),
            font,
            0.36,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

        # Status Badges (Paused / Auto-Scroll)
        status_items = []
        if logger.is_paused:
            status_items.append(("PAUSED", self._config.paused_color))
        else:
            status_items.append(("RUNNING", self._config.live_dot_color))

        scroll_text = "AUTO-SCROLL: ON" if logger.auto_scroll else "AUTO-SCROLL: OFF"
        status_items.append((scroll_text, (160, 160, 160)))

        badge_x = 14
        for text, color in status_items:
            cv2.putText(canvas, f"[{text}]", (badge_x, 68), font, 0.35, color, 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(f"[{text}]", font, 0.35, 1)
            badge_x += tw + 10

    def _draw_event_stream(
        self,
        canvas: np.ndarray,
        logger: LiveLogger,
        width: int,
        top_y: int,
        available_height: int,
    ) -> None:
        """Draws the timestamped, color-categorized event entries."""
        if available_height <= 0:
            return

        events = logger.get_events()
        font = cv2.FONT_HERSHEY_SIMPLEX
        line_height = 24
        max_visible_lines = max(1, available_height // line_height)

        # Handle scroll window
        total_events = len(events)
        if total_events == 0:
            cv2.putText(
                canvas,
                "No events recorded yet.",
                (16, top_y + 35),
                font,
                0.40,
                (100, 100, 100),
                1,
                cv2.LINE_AA,
            )
            return

        if logger.auto_scroll:
            visible_events = events[-max_visible_lines:]
        else:
            end_idx = max(0, total_events - logger.scroll_offset)
            start_idx = max(0, end_idx - max_visible_lines)
            visible_events = events[start_idx:end_idx]

        y = top_y + 22
        cat_colors = self._config.category_colors

        for ev in visible_events:
            # 1. Timestamp [HH:MM:SS]
            cv2.putText(canvas, ev.timestamp, (12, y), font, 0.36, (125, 125, 125), 1, cv2.LINE_AA)

            # 2. Category badge (e.g. FACE, HAND, FINGER)
            cat_color = cat_colors.get(ev.category, (200, 200, 200))
            cv2.putText(canvas, ev.category[:6], (74, y), font, 0.36, cat_color, 1, cv2.LINE_AA)

            # 3. Message text (truncated cleanly if too long)
            msg_color = (225, 225, 225) if ev.severity == "INFO" else (0, 200, 255)
            # Clip message length to fit within width
            msg_text = ev.message
            if len(msg_text) > 34:
                msg_text = msg_text[:31] + "..."

            cv2.putText(canvas, msg_text, (132, y), font, 0.37, msg_color, 1, cv2.LINE_AA)
            y += line_height

    def _draw_footer(
        self,
        canvas: np.ndarray,
        tracking_result: CombinedTrackingResult,
        fps: float,
        width: int,
        total_height: int,
        footer_height: int,
    ) -> None:
        """Draws the current-state live telemetry summary at the bottom of the panel."""
        top_y = total_height - footer_height

        # Footer background & separator
        cv2.rectangle(canvas, (1, top_y), (width, total_height), self._config.footer_bg_color, -1)
        cv2.line(canvas, (1, top_y), (width, top_y), self._config.border_color, 1, cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_SIMPLEX

        # Section Title
        cv2.putText(canvas, "CURRENT STATE", (14, top_y + 18), font, 0.44, (180, 180, 180), 1, cv2.LINE_AA)

        # Line 1: Mode & FPS
        cv2.putText(
            canvas,
            f"Mode: {tracking_result.mode.value}   |   FPS: {fps:.1f}",
            (14, top_y + 38),
            font,
            0.38,
            (0, 255, 128),
            1,
            cv2.LINE_AA,
        )

        # Line 2: Multi-Entity Breakdown
        face_count = tracking_result.num_faces
        hand_count = tracking_result.num_hands
        cv2.putText(
            canvas,
            f"Faces: {face_count}   |   Hands: {hand_count}",
            (14, top_y + 56),
            font,
            0.38,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        # Line 3: Mini finger states per hand
        if tracking_result.hands_list:
            hand_summaries = []
            for h in tracking_result.hands_list:
                h_name = "L" if h.handedness.lower() == "left" else "R"
                states_str = f"{h_name}#{h.hand_id}: {h.finger_states.open_count}O" if h.finger_states else f"{h_name}#{h.hand_id}"
                hand_summaries.append(states_str)
            cv2.putText(
                canvas,
                f"Fingers: {', '.join(hand_summaries)}",
                (14, top_y + 74),
                font,
                0.36,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                canvas,
                "Fingers: No hands detected",
                (14, top_y + 74),
                font,
                0.36,
                (120, 120, 120),
                1,
                cv2.LINE_AA,
            )

        # Line 4: Shortcut guide for log panel
        cv2.putText(
            canvas,
            "[L] Panel  [P] Pause  [X] Clear  [A] Auto-Scroll",
            (14, top_y + 94),
            font,
            0.34,
            (140, 140, 140),
            1,
            cv2.LINE_AA,
        )
