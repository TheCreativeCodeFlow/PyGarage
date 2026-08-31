"""Configuration settings for the Face & Hand Tracking Experiment."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Tuple

# Base directories
EXPERIMENT_DIR = Path(__file__).resolve().parent
MODELS_DIR = EXPERIMENT_DIR / "models"

DEFAULT_FACE_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
DEFAULT_MODEL_PATH = DEFAULT_FACE_MODEL_PATH
FACE_MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

DEFAULT_HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_DOWNLOAD_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


class TrackingMode(str, Enum):
    """Supported tracking operational modes."""
    FACE_AND_HANDS = "Face + Hands"
    FACE_ONLY = "Face Only"
    HANDS_ONLY = "Hands Only"


@dataclass
class CameraConfig:
    """Camera capture settings."""
    camera_id: int = 0
    target_width: int = 1280
    target_height: int = 720
    fps: int = 30
    mirror: bool = True


@dataclass
class FaceTrackerConfig:
    """MediaPipe Face Landmarker settings."""
    model_path: Path = DEFAULT_FACE_MODEL_PATH
    num_faces: int = 1
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


# Backward-compatibility alias
TrackerConfig = FaceTrackerConfig


@dataclass
class HandTrackerConfig:
    """MediaPipe Hand Landmarker settings."""
    model_path: Path = DEFAULT_HAND_MODEL_PATH
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class VisualizerConfig:
    """Visualization rendering and styling settings."""
    # Face Landmark dot styling (BGR format)
    face_dot_radius: int = 2
    face_dot_color: Tuple[int, int, int] = (255, 215, 0)  # Cyan / Electric Blue
    face_dot_thickness: int = -1  # Filled circle

    # Face Mesh line styling (BGR format)
    face_mesh_color: Tuple[int, int, int] = (160, 160, 160)  # Subtle gray
    face_mesh_thickness: int = 1

    # Hand Landmark dot styling (BGR format)
    hand_dot_radius: int = 4
    hand_dot_color: Tuple[int, int, int] = (0, 215, 255)  # Bright Amber / Gold
    hand_dot_thickness: int = -1

    # Hand Connection line styling (BGR format)
    hand_connection_color: Tuple[int, int, int] = (255, 140, 0)  # Deep sky blue / orange
    hand_connection_thickness: int = 2

    # Hand Labels (BGR format)
    hand_label_color: Tuple[int, int, int] = (255, 255, 255)  # White text
    hand_label_bg_color: Tuple[int, int, int] = (40, 40, 40)   # Dark pill background
    left_hand_accent: Tuple[int, int, int] = (0, 255, 128)     # Mint green for Left
    right_hand_accent: Tuple[int, int, int] = (255, 105, 180)  # Pink/Violet for Right

    # HUD overlay styling
    hud_text_color: Tuple[int, int, int] = (0, 255, 128)  # Bright Mint Green
    hud_bg_color: Tuple[int, int, int] = (20, 20, 20)      # Dark panel background
    hud_bg_alpha: float = 0.65
    font_scale: float = 0.52
    font_thickness: int = 1

    # Default toggles
    initial_show_dots: bool = True
    initial_show_face_mesh: bool = False
    initial_show_hand_connections: bool = True
    initial_show_hud: bool = True

    # Backward compatibility properties
    @property
    def initial_show_mesh(self) -> bool:
        return self.initial_show_face_mesh

    @property
    def dot_radius(self) -> int:
        return self.face_dot_radius

    @property
    def dot_color(self) -> Tuple[int, int, int]:
        return self.face_dot_color

    @property
    def mesh_color(self) -> Tuple[int, int, int]:
        return self.face_mesh_color

    @property
    def mesh_thickness(self) -> int:
        return self.face_mesh_thickness


@dataclass
class AppConfig:
    """Composite application configuration."""
    window_title: str = "PyGarage - Face & Hand Tracking Experiment"
    camera: CameraConfig = field(default_factory=CameraConfig)
    face_tracker: FaceTrackerConfig = field(default_factory=FaceTrackerConfig)
    hand_tracker: HandTrackerConfig = field(default_factory=HandTrackerConfig)
    visualizer: VisualizerConfig = field(default_factory=VisualizerConfig)
    initial_mode: TrackingMode = TrackingMode.FACE_AND_HANDS

    @property
    def tracker(self) -> FaceTrackerConfig:
        """Backward-compatibility property."""
        return self.face_tracker
