"""Reusable utility classes and helper functions for computer vision tracking."""

import os
import time
import urllib.request
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

from .config import FACE_MODEL_DOWNLOAD_URL


class FPSCounter:
    """Computes a stable, smoothed FPS metric using a rolling average window."""

    def __init__(self, window_size: int = 30):
        self._window_size = window_size
        self._timestamps = deque(maxlen=window_size)
        self._last_time = time.perf_counter()
        self._current_fps = 0.0

    def update(self) -> float:
        """Call once per frame to update frame timing and compute smoothed FPS."""
        now = time.perf_counter()
        elapsed = now - self._last_time
        self._last_time = now

        if elapsed > 0:
            instantaneous_fps = 1.0 / elapsed
            self._timestamps.append(instantaneous_fps)
            self._current_fps = sum(self._timestamps) / len(self._timestamps)

        return self._current_fps

    @property
    def fps(self) -> float:
        """Returns the current smoothed FPS."""
        return self._current_fps


def ensure_model_file(model_path: Path, download_url: Optional[str] = None) -> Path:
    """Verifies that the MediaPipe task model exists, or downloads it if missing.

    Args:
        model_path: Target filesystem path to the .task model file.
        download_url: Optional source URL for the model. Defaults to Face Landmarker URL.

    Returns:
        The verified Path to the model file.

    Raises:
        RuntimeError: If download fails or model cannot be verified.
    """
    model_path = Path(model_path).resolve()
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    url = download_url or FACE_MODEL_DOWNLOAD_URL
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[ModelManager] Downloading model bundle to: {model_path}...")
    try:
        urllib.request.urlretrieve(url, str(model_path))
        print(f"[ModelManager] Model downloaded successfully ({model_path.stat().st_size / (1024*1024):.2f} MB).")
        return model_path
    except Exception as exc:
        raise RuntimeError(
            f"Failed to download MediaPipe model from {url}. "
            f"Please verify internet connectivity or place '{model_path.name}' manually in {model_path.parent}. "
            f"Underlying error: {exc}"
        ) from exc


def denormalize_coordinate(
    norm_x: float,
    norm_y: float,
    frame_width: int,
    frame_height: int,
) -> Tuple[int, int]:
    """Safely converts normalized coordinates [0.0, 1.0] to clamped pixel coordinates.

    Args:
        norm_x: Normalized horizontal coordinate.
        norm_y: Normalized vertical coordinate.
        frame_width: Pixel width of the image.
        frame_height: Pixel height of the image.

    Returns:
        Tuple of (x_pixel, y_pixel) clamped inside frame boundaries.
    """
    px = int(round(norm_x * frame_width))
    py = int(round(norm_y * frame_height))

    # Clamp safely to frame boundaries
    clamped_x = max(0, min(frame_width - 1, px))
    clamped_y = max(0, min(frame_height - 1, py))

    return clamped_x, clamped_y
