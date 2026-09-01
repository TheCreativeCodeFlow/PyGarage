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

from .config import FaceTrackerConfig
from .utils import denormalize_coordinate, ensure_model_file


@dataclass
class FaceResult:
    """Encapsulates detection, landmarks, and bounding geometry for an individual face."""
    face_id: int  # 1-indexed session-scoped identity
    raw_landmarks: List[any] = field(default_factory=list)  # NormalizedLandmarks (x, y, z)
    pixel_landmarks: List[Tuple[int, int]] = field(default_factory=list)  # (px, py)
    bounding_box: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x_min, y_min, width, height)

    @property
    def total_landmarks(self) -> int:
        """Total landmark count for this face."""
        return len(self.pixel_landmarks)

    @property
    def center(self) -> Tuple[int, int]:
        """Calculates approximate center of face from bounding box."""
        bx, by, bw, bh = self.bounding_box
        return bx + bw // 2, by + bh // 2

    @property
    def nose_tip(self) -> Optional[Tuple[int, int]]:
        """Landmark 1 represents canonical nose tip in standard MediaPipe face mesh."""
        if len(self.pixel_landmarks) > 1:
            return self.pixel_landmarks[1]
        return None

    @property
    def forehead(self) -> Optional[Tuple[int, int]]:
        """Landmark 10 represents center forehead."""
        if len(self.pixel_landmarks) > 10:
            return self.pixel_landmarks[10]
        return None

    @property
    def chin(self) -> Optional[Tuple[int, int]]:
        """Landmark 152 represents chin bottom center."""
        if len(self.pixel_landmarks) > 152:
            return self.pixel_landmarks[152]
        return None


class FaceTrackingResult:
    """Encapsulates facial tracking outputs across all detected faces for a single frame."""

    def __init__(
        self,
        detected: bool = False,
        num_faces: int = 0,
        faces: Optional[List[FaceResult]] = None,
        raw_landmarks: Optional[List[List[any]]] = None,
        pixel_landmarks: Optional[List[List[Tuple[int, int]]]] = None,
    ):
        if faces is not None:
            self.faces = faces
            self.num_faces = len(faces)
            self.detected = bool(faces)
        elif pixel_landmarks is not None:
            self.faces = [
                FaceResult(
                    face_id=i + 1,
                    raw_landmarks=raw_landmarks[i] if raw_landmarks and i < len(raw_landmarks) else [],
                    pixel_landmarks=pts,
                    bounding_box=FaceTracker._compute_bounding_box(pts, 1280, 720),
                )
                for i, pts in enumerate(pixel_landmarks)
            ]
            self.num_faces = len(self.faces)
            self.detected = bool(self.faces)
        else:
            self.faces = []
            self.num_faces = num_faces
            self.detected = detected

    # Backward compatibility properties
    @property
    def raw_landmarks(self) -> List[List[any]]:
        """Backward-compatible access to list of raw landmarks per face."""
        return [f.raw_landmarks for f in self.faces]

    @property
    def pixel_landmarks(self) -> List[List[Tuple[int, int]]]:
        """Backward-compatible access to list of pixel landmarks per face."""
        return [f.pixel_landmarks for f in self.faces]

    @property
    def total_landmarks_per_face(self) -> int:
        """Returns the number of landmark points in the primary detected face."""
        if self.detected and len(self.faces) > 0:
            return self.faces[0].total_landmarks
        return 0


class FaceTracker:
    """Wraps MediaPipe FaceLandmarker for robust, real-time multi-face video tracking."""

    def __init__(self, config: Optional[FaceTrackerConfig] = None):
        self._config = config or FaceTrackerConfig()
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
            print(f"[FaceTracker] MediaPipe Face Landmarker initialized (Max Faces: {self._config.num_faces}, RunningMode: VIDEO).")
        except Exception as exc:
            print(f"[FaceTracker Error] Failed to initialize MediaPipe FaceLandmarker: {exc}", file=sys.stderr)
            raise

    @staticmethod
    def _compute_bounding_box(
        pixel_landmarks: List[Tuple[int, int]],
        frame_width: int,
        frame_height: int,
        margin: int = 12,
    ) -> Tuple[int, int, int, int]:
        """Calculates an expanded, boundary-safe bounding box enclosing all landmarks."""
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
    ) -> FaceTrackingResult:
        """Processes an OpenCV BGR video frame and extracts multi-face landmarks.

        Args:
            frame: Input BGR image as a NumPy ndarray.
            timestamp_ms: Monotonically increasing frame timestamp in milliseconds.

        Returns:
            FaceTrackingResult containing list of FaceResult objects and detection state.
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
            return FaceTrackingResult(detected=False, num_faces=0, faces=[])

        faces_list: List[FaceResult] = []
        for face_idx, face_landmarks in enumerate(detection_result.face_landmarks):
            face_coords = [
                denormalize_coordinate(lm.x, lm.y, width, height)
                for lm in face_landmarks
            ]
            bbox = self._compute_bounding_box(face_coords, width, height)

            faces_list.append(
                FaceResult(
                    face_id=face_idx + 1,  # 1-indexed for display
                    raw_landmarks=face_landmarks,
                    pixel_landmarks=face_coords,
                    bounding_box=bbox,
                )
            )

        return FaceTrackingResult(
            detected=True,
            num_faces=len(faces_list),
            faces=faces_list,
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
