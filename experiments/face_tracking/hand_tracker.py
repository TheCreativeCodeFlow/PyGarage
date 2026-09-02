"""Hand landmark detection and tracking module using MediaPipe Tasks Vision API."""

import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from .config import HAND_MODEL_DOWNLOAD_URL, HandTrackerConfig
from .utils import denormalize_coordinate, ensure_model_file


@dataclass
class HandLandmark:
    """Individual 3D hand landmark coordinate representation."""
    x: float  # Normalized [0.0, 1.0]
    y: float  # Normalized [0.0, 1.0]
    z: float  # Relative depth estimate (origin around wrist)
    pixel_x: int  # Frame pixel X coordinate
    pixel_y: int  # Frame pixel Y coordinate

    def as_pixel_tuple(self) -> Tuple[int, int]:
        """Returns (pixel_x, pixel_y)."""
        return self.pixel_x, self.pixel_y

    def as_normalized_tuple(self) -> Tuple[float, float, float]:
        """Returns (norm_x, norm_y, z)."""
        return self.x, self.y, self.z


@dataclass
class HandResult:
    """Encapsulates detection, 21-landmark topology, and finger analysis for a single hand."""
    hand_id: int = 1  # 1-indexed session tracking identity
    handedness: str = "Unknown"  # "Left" or "Right"
    confidence: float = 1.0
    landmarks: List[HandLandmark] = field(default_factory=list)
    pixel_landmarks: List[Tuple[int, int]] = field(default_factory=list)
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x_min, y_min, width, height)
    finger_states: Optional[any] = None  # Populated with FingerStates by FingerAnalyzer
    gesture: Optional[str] = None  # Populated with stable GestureType by GestureDetector

    # Standard MediaPipe 21-landmark topology accessors
    @property
    def wrist(self) -> Optional[HandLandmark]:
        return self.landmarks[0] if len(self.landmarks) > 0 else None

    @property
    def thumb_tip(self) -> Optional[HandLandmark]:
        return self.landmarks[4] if len(self.landmarks) > 4 else None

    @property
    def index_tip(self) -> Optional[HandLandmark]:
        return self.landmarks[8] if len(self.landmarks) > 8 else None

    @property
    def middle_tip(self) -> Optional[HandLandmark]:
        return self.landmarks[12] if len(self.landmarks) > 12 else None

    @property
    def ring_tip(self) -> Optional[HandLandmark]:
        return self.landmarks[16] if len(self.landmarks) > 16 else None

    @property
    def pinky_tip(self) -> Optional[HandLandmark]:
        return self.landmarks[20] if len(self.landmarks) > 20 else None

    @property
    def palm_center(self) -> Tuple[int, int]:
        """Calculates the approximate center of the palm in pixel coordinates."""
        if len(self.landmarks) >= 18:
            # Average wrist (0), index_mcp (5), and pinky_mcp (17)
            w = self.landmarks[0]
            i_mcp = self.landmarks[5]
            p_mcp = self.landmarks[17]
            cx = int((w.pixel_x + i_mcp.pixel_x + p_mcp.pixel_x) / 3)
            cy = int((w.pixel_y + i_mcp.pixel_y + p_mcp.pixel_y) / 3)
            return cx, cy
        elif len(self.pixel_landmarks) > 0:
            return self.pixel_landmarks[0]
        return 0, 0


@dataclass
class HandsTrackingResult:
    """Encapsulates multi-hand tracking outputs for a video frame."""
    detected: bool = False
    num_hands: int = 0
    hands: List[HandResult] = field(default_factory=list)

    @property
    def left_hands(self) -> List[HandResult]:
        """Returns all detected Left hands."""
        return [h for h in self.hands if h.handedness.lower() == "left"]

    @property
    def right_hands(self) -> List[HandResult]:
        """Returns all detected Right hands."""
        return [h for h in self.hands if h.handedness.lower() == "right"]

    @property
    def left_hand(self) -> Optional[HandResult]:
        """Returns the primary detected Left hand, if present."""
        lefts = self.left_hands
        return lefts[0] if lefts else None

    @property
    def right_hand(self) -> Optional[HandResult]:
        """Returns the primary detected Right hand, if present."""
        rights = self.right_hands
        return rights[0] if rights else None


class HandTracker:
    """Wraps MediaPipe HandLandmarker for real-time video multi-hand tracking."""

    def __init__(self, config: Optional[HandTrackerConfig] = None):
        self._config = config or HandTrackerConfig()
        self._landmarker: Optional[vision.HandLandmarker] = None
        self._last_timestamp_ms: int = -1
        self._initialize_detector()

    def _initialize_detector(self) -> None:
        """Initializes or re-initializes the MediaPipe Hand Landmarker."""
        self.close()

        # Ensure model bundle exists
        try:
            model_path = ensure_model_file(self._config.model_path, HAND_MODEL_DOWNLOAD_URL)
        except Exception as err:
            print(f"[HandTracker Error] Failed to resolve model file: {err}", file=sys.stderr)
            raise

        base_options = python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=python.BaseOptions.Delegate.CPU,
        )
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self._config.num_hands,
            min_hand_detection_confidence=self._config.min_hand_detection_confidence,
            min_hand_presence_confidence=self._config.min_hand_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
        )

        try:
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._last_timestamp_ms = -1
            print(f"[HandTracker] MediaPipe Hand Landmarker initialized (Max Hands: {self._config.num_hands}, RunningMode: VIDEO).")
        except Exception as exc:
            print(f"[HandTracker Error] Failed to initialize MediaPipe HandLandmarker: {exc}", file=sys.stderr)
            raise

    @staticmethod
    def _compute_bounding_box(
        pixel_landmarks: List[Tuple[int, int]],
        frame_width: int,
        frame_height: int,
        margin: int = 15,
    ) -> Tuple[int, int, int, int]:
        """Calculates an expanded bounding box enclosing all hand landmarks."""
        if not pixel_landmarks:
            return 0, 0, 0, 0

        xs = [pt[0] for pt in pixel_landmarks]
        ys = [pt[1] for pt in pixel_landmarks]

        min_x = max(0, min(xs) - margin)
        min_y = max(0, min(ys) - margin)
        max_x = min(frame_width - 1, max(xs) + margin)
        max_y = min(frame_height - 1, max(ys) + margin)

        return min_x, min_y, max(0, max_x - min_x), max(0, max_y - min_y)

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
        is_mirrored: bool = False,
    ) -> HandsTrackingResult:
        """Processes an OpenCV BGR video frame and extracts 21 landmarks per detected hand.

        Args:
            frame: Input BGR image as a NumPy ndarray.
            timestamp_ms: Monotonically increasing frame timestamp in milliseconds.
            is_mirrored: Whether the frame has been horizontally mirrored.

        Returns:
            HandsTrackingResult containing list of HandResult instances.
        """
        if self._landmarker is None or frame is None:
            return HandsTrackingResult()

        height, width = frame.shape[:2]

        # Convert BGR (OpenCV) to RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Ensure strictly increasing timestamp
        if timestamp_ms is None:
            now_ms = int(time.perf_counter() * 1000)
            timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        else:
            timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)

        self._last_timestamp_ms = timestamp_ms

        try:
            detection_result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as err:
            print(f"[HandTracker Warning] Detection error on frame at {timestamp_ms}ms: {err}", file=sys.stderr)
            return HandsTrackingResult()

        if not detection_result or not detection_result.hand_landmarks:
            return HandsTrackingResult(detected=False, num_hands=0, hands=[])

        hands_list: List[HandResult] = []

        for idx, raw_hand_lms in enumerate(detection_result.hand_landmarks):
            # Extract handedness category and score
            handedness_label = "Unknown"
            confidence = 1.0

            if idx < len(detection_result.handedness) and len(detection_result.handedness[idx]) > 0:
                category = detection_result.handedness[idx][0]
                raw_label = category.category_name or category.display_name or "Unknown"
                confidence = float(category.score)

                # Correct handedness for mirrored camera feeds
                if is_mirrored:
                    # In a mirrored selfie feed, physical Left hand is classified as "Right" by MediaPipe
                    if raw_label.lower() == "left":
                        handedness_label = "Right"
                    elif raw_label.lower() == "right":
                        handedness_label = "Left"
                    else:
                        handedness_label = raw_label
                else:
                    handedness_label = raw_label

            # Build structured HandLandmark instances
            structured_landmarks: List[HandLandmark] = []
            pixel_coords: List[Tuple[int, int]] = []

            for lm in raw_hand_lms:
                px, py = denormalize_coordinate(lm.x, lm.y, width, height)
                structured_landmarks.append(
                    HandLandmark(
                        x=lm.x,
                        y=lm.y,
                        z=lm.z,
                        pixel_x=px,
                        pixel_y=py,
                    )
                )
                pixel_coords.append((px, py))

            bbox = self._compute_bounding_box(pixel_coords, width, height)

            hands_list.append(
                HandResult(
                    hand_id=idx + 1,  # 1-indexed for display
                    handedness=handedness_label,
                    confidence=confidence,
                    landmarks=structured_landmarks,
                    pixel_landmarks=pixel_coords,
                    bounding_box=bbox,
                )
            )

        return HandsTrackingResult(
            detected=True,
            num_hands=len(hands_list),
            hands=hands_list,
        )

    def reset(self) -> None:
        """Re-initializes the detector state and tracking pipeline."""
        print("[HandTracker] Resetting hand tracking pipeline...")
        self._initialize_detector()

    def close(self) -> None:
        """Releases the MediaPipe Hand Landmarker resource."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
