"""Face landmark detection and tracking module using MediaPipe Tasks Vision API."""

import sys
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from .config import TrackerConfig
from .utils import denormalize_coordinate, ensure_model_file


@dataclass
class FaceTrackingResult:
    """Encapsulates facial tracking outputs for a single frame."""
    detected: bool = False
    num_faces: int = 0
    # List of faces, where each face is a list of NormalizedLandmarks (x, y, z)
    raw_landmarks: List[List[any]] = field(default_factory=list)
    # List of faces, where each face is a list of pixel (x, y) coordinates
    pixel_landmarks: List[List[Tuple[int, int]]] = field(default_factory=list)

    @property
    def total_landmarks_per_face(self) -> int:
        """Returns the number of landmark points in the primary detected face."""
        if self.detected and len(self.pixel_landmarks) > 0:
            return len(self.pixel_landmarks[0])
        return 0


class FaceTracker:
    """Wraps MediaPipe FaceLandmarker for robust, real-time video landmark tracking."""

    def __init__(self, config: Optional[TrackerConfig] = None):
        self._config = config or TrackerConfig()
        self._landmarker: Optional[vision.FaceLandmarker] = None
        self._last_timestamp_ms: int = -1
        self._initialize_detector()

    def _initialize_detector(self) -> None:
        """Initializes or re-initializes the MediaPipe Face Landmarker."""
        self.close()

        # Ensure model bundle exists
        try:
            model_path = ensure_model_file(self._config.model_path)
        except Exception as err:
            print(f"[FaceTracker Error] Failed to resolve model file: {err}", file=sys.stderr)
            raise

        base_options = python.BaseOptions(
            model_asset_path=str(model_path),
            delegate=python.BaseOptions.Delegate.CPU,
        )
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self._config.num_faces,
            min_face_detection_confidence=self._config.min_face_detection_confidence,
            min_face_presence_confidence=self._config.min_face_presence_confidence,
            min_tracking_confidence=self._config.min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        try:
            self._landmarker = vision.FaceLandmarker.create_from_options(options)
            self._last_timestamp_ms = -1
            print("[FaceTracker] MediaPipe Face Landmarker initialized successfully (RunningMode: VIDEO).")
        except Exception as exc:
            print(f"[FaceTracker Error] Failed to initialize MediaPipe FaceLandmarker: {exc}", file=sys.stderr)
            raise

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp_ms: Optional[int] = None,
    ) -> FaceTrackingResult:
        """Processes an OpenCV BGR video frame and extracts facial landmarks.

        Args:
            frame: Input BGR image as a NumPy ndarray.
            timestamp_ms: Monotonically increasing frame timestamp in milliseconds.
                          If omitted, high-resolution monotonic time is used.

        Returns:
            FaceTrackingResult containing detection status and pixel/normalized coordinates.
        """
        if self._landmarker is None or frame is None:
            return FaceTrackingResult()

        height, width = frame.shape[:2]

        # Convert BGR (OpenCV) to RGB (MediaPipe)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Ensure strictly increasing timestamp for MediaPipe Video mode
        if timestamp_ms is None:
            now_ms = int(time.perf_counter() * 1000)
            timestamp_ms = max(now_ms, self._last_timestamp_ms + 1)
        else:
            timestamp_ms = max(timestamp_ms, self._last_timestamp_ms + 1)

        self._last_timestamp_ms = timestamp_ms

        try:
            detection_result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        except Exception as err:
            print(f"[FaceTracker Warning] Detection error on frame at {timestamp_ms}ms: {err}", file=sys.stderr)
            return FaceTrackingResult()

        if not detection_result or not detection_result.face_landmarks:
            return FaceTrackingResult(detected=False, num_faces=0)

        num_faces = len(detection_result.face_landmarks)
        faces_raw = detection_result.face_landmarks
        faces_pixels: List[List[Tuple[int, int]]] = []

        for face_landmarks in faces_raw:
            face_coords = [
                denormalize_coordinate(lm.x, lm.y, width, height)
                for lm in face_landmarks
            ]
            faces_pixels.append(face_coords)

        return FaceTrackingResult(
            detected=True,
            num_faces=num_faces,
            raw_landmarks=faces_raw,
            pixel_landmarks=faces_pixels,
        )

    def reset(self) -> None:
        """Re-initializes the detector state and tracking pipeline."""
        print("[FaceTracker] Resetting face tracking pipeline...")
        self._initialize_detector()

    def close(self) -> None:
        """Releases the MediaPipe Face Landmarker resource."""
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def __enter__(self) -> "FaceTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
