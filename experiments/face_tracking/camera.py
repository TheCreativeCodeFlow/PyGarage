"""Camera capture and lifecycle management module."""

import sys
from typing import Optional, Tuple
import cv2
import numpy as np

from .config import CameraConfig


class Camera:
    """Encapsulates OpenCV video capture with configuration and safe lifecycle management."""

    def __init__(self, config: Optional[CameraConfig] = None):
        self._config = config or CameraConfig()
        self._cap: Optional[cv2.VideoCapture] = None
        self._actual_width: int = 0
        self._actual_height: int = 0
        self._actual_fps: float = 0.0

    def open(self) -> bool:
        """Opens and configures the camera device.

        Returns:
            True if camera opened and produced frames successfully, False otherwise.
        """
        if self._cap is not None and self._cap.isOpened():
            return True

        # Open video capture device
        self._cap = cv2.VideoCapture(self._config.camera_id)
        if not self._cap.isOpened():
            print(
                f"[Camera Error] Unable to open camera (ID {self._config.camera_id}).\n"
                "Please verify camera permissions, connection, or ensure no other app is using it.",
                file=sys.stderr,
            )
            self.release()
            return False

        # Request desired resolution and FPS
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.target_width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.target_height)
        self._cap.set(cv2.CAP_PROP_FPS, self._config.fps)

        # Query actual hardware-negotiated dimensions
        self._actual_width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._actual_height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._actual_fps = float(self._cap.get(cv2.CAP_PROP_FPS))

        # Test frame read to confirm pipeline readiness
        success, test_frame = self._cap.read()
        if not success or test_frame is None:
            print(
                f"[Camera Error] Camera device {self._config.camera_id} opened but failed to capture initial test frame.",
                file=sys.stderr,
            )
            self.release()
            return False

        # If actual frame size differs, update dimensions
        self._actual_height, self._actual_width = test_frame.shape[:2]
        print(
            f"[Camera] Initialized successfully. Resolution: {self._actual_width}x{self._actual_height} @ {self._actual_fps:.1f} FPS "
            f"(Mirrored: {self._config.mirror})"
        )
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Captures a single frame from the camera.

        Returns:
            Tuple of (success, frame). If mirror is enabled, the frame is horizontally flipped.
        """
        if self._cap is None or not self._cap.isOpened():
            return False, None

        success, frame = self._cap.read()
        if not success or frame is None:
            return False, None

        if self._config.mirror:
            # Flip horizontally for natural webcam mirror effect
            frame = cv2.flip(frame, 1)

        return True, frame

    @property
    def is_opened(self) -> bool:
        """Returns True if the camera device is currently open."""
        return self._cap is not None and self._cap.isOpened()

    @property
    def width(self) -> int:
        """Current frame pixel width."""
        return self._actual_width

    @property
    def height(self) -> int:
        """Current frame pixel height."""
        return self._actual_height

    @property
    def fps(self) -> float:
        """Reported camera hardware frame rate."""
        return self._actual_fps

    def release(self) -> None:
        """Releases the camera device safely."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
            print("[Camera] Device released.")

    def __enter__(self) -> "Camera":
        if not self.open():
            raise RuntimeError(f"Could not open camera device {self._config.camera_id}.")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
