"""PyGarage Multi-Face & Multi-Hand Tracking Experiment Package with Gesture Recognition & Telemetry."""

from .camera import Camera
from .config import (
    AppConfig,
    CameraConfig,
    FaceTrackerConfig,
    GestureConfig,
    HandTrackerConfig,
    LogConfig,
    TrackerConfig,
    TrackingMode,
    VisualizerConfig,
)
from .event_detector import EventDetector
from .face_tracker import FaceResult, FaceTracker, FaceTrackingResult
from .finger_analyzer import FingerAnalyzer, FingerState, FingerStates
from .gesture_detector import GestureDetector, GestureResult, GestureType
from .hand_tracker import HandLandmark, HandResult, HandTracker, HandsTrackingResult
from .live_logger import LiveLogger, LogEvent
from .log_panel import LogPanel
from .tracker_manager import CombinedTrackingResult, TrackerManager
from .utils import FPSCounter, denormalize_coordinate, ensure_model_file
from .visualizer import Visualizer

__all__ = [
    "Camera",
    "CameraConfig",
    "FaceResult",
    "FaceTracker",
    "FaceTrackingResult",
    "FaceTrackerConfig",
    "FingerAnalyzer",
    "FingerState",
    "FingerStates",
    "GestureDetector",
    "GestureType",
    "GestureResult",
    "GestureConfig",
    "HandLandmark",
    "HandResult",
    "HandTracker",
    "HandsTrackingResult",
    "HandTrackerConfig",
    "LogConfig",
    "LiveLogger",
    "LogEvent",
    "EventDetector",
    "LogPanel",
    "TrackerConfig",
    "TrackingMode",
    "VisualizerConfig",
    "AppConfig",
    "CombinedTrackingResult",
    "TrackerManager",
    "FPSCounter",
    "denormalize_coordinate",
    "ensure_model_file",
    "Visualizer",
]
