"""Live in-memory logging module for real-time telemetry and event streaming."""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from .config import LogConfig


@dataclass
class LogEvent:
    """Represents a single transient in-memory telemetry event."""
    timestamp: str  # Local time string: HH:MM:SS
    category: str   # SYSTEM, FACE, HAND, FINGER, TRACKING, PERFORMANCE
    message: str    # Human-readable event description
    severity: str = "INFO"  # INFO, WARNING, ERROR


class LiveLogger:
    """In-memory-only event logger maintaining a strictly bounded buffer with zero persistence."""

    def __init__(self, config: Optional[LogConfig] = None):
        self._config = config or LogConfig()
        # Bounded in-memory FIFO queue (Strictly transient: NO disk/file writes)
        self._events: deque[LogEvent] = deque(maxlen=self._config.max_events)
        self.is_paused: bool = False
        self.auto_scroll: bool = self._config.initial_auto_scroll
        self.scroll_offset: int = 0
        self._paused_snapshot: Optional[List[LogEvent]] = None

    def log(self, category: str, message: str, severity: str = "INFO") -> LogEvent:
        """Appends a new event to the in-memory buffer.

        Args:
            category: Event category (e.g. SYSTEM, FACE, HAND, FINGER, PERFORMANCE).
            message: Formatted event description.
            severity: Event severity level.

        Returns:
            The created LogEvent instance.
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        event = LogEvent(
            timestamp=timestamp,
            category=category.upper(),
            message=message,
            severity=severity.upper(),
        )
        self._events.append(event)
        return event

    def clear(self) -> None:
        """Clears the transient event buffer in memory."""
        self._events.clear()
        self._paused_snapshot = None
        self.scroll_offset = 0
        self.log("SYSTEM", "Log buffer cleared")

    def toggle_pause(self) -> bool:
        """Toggles pausing of the live visible log feed."""
        self.is_paused = not self.is_paused
        if self.is_paused:
            self._paused_snapshot = list(self._events)
        else:
            self._paused_snapshot = None
        return self.is_paused

    def toggle_auto_scroll(self) -> bool:
        """Toggles auto-scrolling to the latest event."""
        self.auto_scroll = not self.auto_scroll
        if self.auto_scroll:
            self.scroll_offset = 0
        return self.auto_scroll

    def scroll_up(self, amount: int = 2) -> None:
        """Scrolls older log entries into view."""
        self.auto_scroll = False
        self.scroll_offset += amount

    def scroll_down(self, amount: int = 2) -> None:
        """Scrolls newer log entries into view."""
        self.scroll_offset = max(0, self.scroll_offset - amount)
        if self.scroll_offset == 0:
            self.auto_scroll = True

    def get_events(self) -> List[LogEvent]:
        """Returns the current list of events to render."""
        if self.is_paused and self._paused_snapshot is not None:
            return self._paused_snapshot
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)
