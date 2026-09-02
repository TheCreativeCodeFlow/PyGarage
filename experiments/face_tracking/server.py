"""FastAPI & WebSocket Streaming Bridge connecting PyGarage Vision Pipeline to Web Frontend."""

import argparse
import asyncio
import json
import math
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Set
import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn

# Enable direct script execution
if __name__ == "__main__" and __package__ is None:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    __package__ = "experiments.face_tracking"

from .camera import Camera
from .config import (
    AppConfig,
    CameraConfig,
    FaceTrackerConfig,
    GestureConfig,
    HandTrackerConfig,
    LogConfig,
    TrackingMode,
    VisualizerConfig,
)
from .event_detector import EventDetector
from .finger_analyzer import FingerState, FingerStates
from .gesture_detector import GestureType
from .hand_tracker import HandLandmark, HandResult, HandsTrackingResult
from .face_tracker import FaceResult, FaceTrackingResult
from .live_logger import LiveLogger, LogEvent
from .tracker_manager import CombinedTrackingResult, TrackerManager
from .utils import FPSCounter
from .visualizer import Visualizer


class VisionServerManager:
    """Manages background frame capture, tracking inference, and client broadcasts."""

    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig()
        self.camera = Camera(self.config.camera)
        self.tracker_mgr: Optional[TrackerManager] = None
        self.visualizer = Visualizer(self.config.visualizer)
        self.fps_counter = FPSCounter()
        self.live_logger = LiveLogger(self.config.log)
        self.event_detector = EventDetector(
            perf_interval_sec=self.config.log.perf_log_interval_sec
        )

        self._running = False
        self._camera_ready = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_tracking_state: dict = {
            "mode": self.config.initial_mode.value,
            "faces": [],
            "hands": [],
            "fps": 0.0,
            "resolution": {"width": self.config.camera.target_width, "height": self.config.camera.target_height},
            "timestamp": int(time.time() * 1000),
        }
        self._active_connections: Set[WebSocket] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._sim_frame_count = 0

    def start(self):
        """Starts background tracking thread."""
        if self._running:
            return

        try:
            self._camera_ready = self.camera.open()
            if not self._camera_ready:
                print("[Server Warning] Hardware webcam not accessible. Starting in fallback vision mode.", file=sys.stderr)
        except Exception as exc:
            print(f"[Server Warning] Camera open exception: {exc}", file=sys.stderr)
            self._camera_ready = False

        try:
            self.tracker_mgr = TrackerManager(
                face_config=self.config.face_tracker,
                hand_config=self.config.hand_tracker,
                gesture_config=self.config.gestures,
                initial_mode=self.config.initial_mode,
            )
        except Exception as exc:
            print(f"[Server Error] TrackerManager initialization failure: {exc}", file=sys.stderr)

        self._running = True
        self._thread = threading.Thread(target=self._capture_and_track_loop, daemon=True)
        self._thread.start()
        print("[Server] Vision pipeline and background loop active.")

    def stop(self):
        """Stops background tracking thread and releases resources."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self.camera.release()
        if self.tracker_mgr:
            self.tracker_mgr.close()
        print("[Server] Background vision pipeline stopped.")

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_latest_state(self) -> dict:
        with self._lock:
            return self._latest_tracking_state

    def _generate_fallback_frame(self, w: int = 1280, h: int = 720) -> np.ndarray:
        """Generates a high-tech synthetic test pattern when physical webcam is unavailable."""
        self._sim_frame_count += 1
        t = self._sim_frame_count * 0.05
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # Draw grid
        grid_size = 40
        canvas[:, ::grid_size] = (25, 30, 42)
        canvas[::grid_size, :] = (25, 30, 42)

        # Center reticle & text
        cx, cy = w // 2, h // 2
        cv2.drawMarker(canvas, (cx, cy), (0, 240, 255), cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), int(60 + 15 * math.sin(t)), (0, 240, 255), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "PYGARAGE VISION LAB // STANDBY STREAM",
            (cx - 240, cy - 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 240, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Awaiting webcam device feed (Camera ID: 0)...",
            (cx - 190, cy - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (160, 170, 190),
            1,
            cv2.LINE_AA,
        )

        return canvas

    def _capture_and_track_loop(self):
        """Dedicated background thread for camera frame processing."""
        while self._running:
            frame = None
            if self._camera_ready:
                success, cap_frame = self.camera.read()
                if success and cap_frame is not None:
                    frame = cap_frame
                else:
                    self._camera_ready = False

            if frame is None:
                # Use fallback synthetic frame if camera isn't providing frames
                frame = self._generate_fallback_frame(
                    self.config.camera.target_width,
                    self.config.camera.target_height,
                )
                time.sleep(0.033)

            fps = self.fps_counter.update()

            # Process frame through active trackers
            if self.tracker_mgr and self._camera_ready:
                combined_result: CombinedTrackingResult = self.tracker_mgr.process_frame(
                    frame=frame,
                    is_mirrored=self.config.camera.mirror,
                )
            else:
                # Standby combined result
                active_mode = self.tracker_mgr.mode if self.tracker_mgr else self.config.initial_mode
                combined_result = CombinedTrackingResult(
                    face=FaceTrackingResult(detected=False),
                    hands=HandsTrackingResult(detected=False),
                    mode=active_mode,
                )

            # Record event transitions
            prev_events_len = len(self.live_logger.events)
            self.event_detector.update(combined_result, fps, self.live_logger)
            curr_events = list(self.live_logger.events)

            if len(curr_events) > prev_events_len:
                new_event = curr_events[-1]
                self._broadcast_event_threadsafe(new_event)

            # Render frame overlays
            display_frame = self.visualizer.render(
                frame=frame,
                tracking_result=combined_result,
                fps=fps,
            )

            # Encode frame to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            ret, buffer = cv2.imencode(".jpg", display_frame, encode_param)
            jpeg_bytes = buffer.tobytes() if ret else None

            # Serialize tracking state
            faces_payload = [
                {
                    "id": f.face_id,
                    "boundingBox": {
                        "x": f.bounding_box.x,
                        "y": f.bounding_box.y,
                        "width": f.bounding_box.width,
                        "height": f.bounding_box.height,
                    },
                    "confidence": f.confidence,
                    "totalLandmarks": len(f.landmarks),
                }
                for f in combined_result.face.faces
            ]

            hands_payload = [
                {
                    "id": h.hand_id,
                    "handedness": h.handedness,
                    "confidence": h.confidence,
                    "boundingBox": {
                        "x": h.bounding_box.x if h.bounding_box else 0,
                        "y": h.bounding_box.y if h.bounding_box else 0,
                        "width": h.bounding_box.width if h.bounding_box else 0,
                        "height": h.bounding_box.height if h.bounding_box else 0,
                    },
                    "gesture": h.gesture,
                    "fingerStates": {
                        "thumb": h.finger_states.thumb.value if h.finger_states else "CLOSED",
                        "index": h.finger_states.index.value if h.finger_states else "CLOSED",
                        "middle": h.finger_states.middle.value if h.finger_states else "CLOSED",
                        "ring": h.finger_states.ring.value if h.finger_states else "CLOSED",
                        "pinky": h.finger_states.pinky.value if h.finger_states else "CLOSED",
                        "openCount": h.finger_states.open_count if h.finger_states else 0,
                    }
                    if h.finger_states
                    else None,
                }
                for h in combined_result.hands.hands
            ]

            state_payload = {
                "mode": combined_result.mode.value,
                "faces": faces_payload,
                "hands": hands_payload,
                "fps": round(fps, 1),
                "resolution": {"width": frame.shape[1], "height": frame.shape[0]},
                "timestamp": int(time.time() * 1000),
            }

            with self._lock:
                self._latest_jpeg = jpeg_bytes
                self._latest_tracking_state = state_payload

    def _broadcast_event_threadsafe(self, event: LogEvent):
        """Broadcasts telemetry event to connected WebSocket clients."""
        if not self._loop or not self._active_connections:
            return

        payload = {
            "type": "TELEMETRY_EVENT",
            "payload": {
                "id": str(event.timestamp) + event.category,
                "timestamp": event.timestamp_str,
                "category": event.category,
                "message": event.message,
                "severity": event.severity,
            },
        }
        asyncio.run_coroutine_threadsafe(self._broadcast_json(payload), self._loop)

    async def _broadcast_json(self, payload: dict):
        dead_conns = []
        for ws in list(self._active_connections):
            try:
                await ws.send_json(payload)
            except Exception:
                dead_conns.append(ws)
        for dead in dead_conns:
            self._active_connections.discard(dead)

    def handle_command(self, cmd: dict):
        """Processes frontend control commands."""
        action = cmd.get("action")
        payload = cmd.get("payload")

        if action == "SET_MODE" and payload and self.tracker_mgr:
            for tm in TrackingMode:
                if tm.value.lower() == str(payload).lower():
                    self.tracker_mgr.set_mode(tm)
                    self.live_logger.log("SYSTEM", f"Mode set to: {tm.value}")
                    break
        elif action == "TOGGLE_FACE_MESH":
            st = self.visualizer.toggle_face_mesh()
            self.live_logger.log("SYSTEM", f"Face mesh {'ENABLED' if st else 'DISABLED'}")
        elif action == "TOGGLE_HAND_BONES":
            st = self.visualizer.toggle_hand_connections()
            self.live_logger.log("SYSTEM", f"Hand skeleton {'ENABLED' if st else 'DISABLED'}")
        elif action == "TOGGLE_BOUNDING_BOXES":
            st = self.visualizer.toggle_bounding_boxes()
            self.live_logger.log("SYSTEM", f"Bounding boxes {'ENABLED' if st else 'DISABLED'}")
        elif action == "TOGGLE_GESTURES":
            st = self.visualizer.toggle_gestures()
            self.live_logger.log("SYSTEM", f"Gestures {'ENABLED' if st else 'DISABLED'}")
        elif action == "RESET":
            if not self._camera_ready:
                self._camera_ready = self.camera.open()
            if self.tracker_mgr:
                self.tracker_mgr.reset()
            self.event_detector.reset()
            self.live_logger.log("TRACKING", "Pipeline reset by web client")


manager = VisionServerManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Modern lifespan event handler replacing deprecated startup/shutdown."""
    manager._loop = asyncio.get_running_loop()
    manager.start()
    yield
    manager.stop()


app = FastAPI(title="PyGarage Vision Lab Server", lifespan=lifespan)

# Allow CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def healthcheck():
    return {
        "status": "online",
        "fps": manager.get_latest_state().get("fps", 0),
        "mode": manager.get_latest_state().get("mode", ""),
    }


def mjpeg_generator():
    """Yields MJPEG multipart frame bytes."""
    while True:
        frame_bytes = manager.get_latest_jpeg()
        if frame_bytes is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
        time.sleep(0.033)


@app.get("/video_feed")
def video_feed():
    """High-performance real-time MJPEG video stream."""
    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Bidirectional WebSocket for tracking states, events, and control commands."""
    await websocket.accept()
    manager._active_connections.add(websocket)

    # Send initial connection notice
    await websocket.send_json({
        "type": "TELEMETRY_EVENT",
        "payload": {
            "id": f"init-{int(time.time())}",
            "timestamp": time.strftime("%H:%M:%S"),
            "category": "SYSTEM",
            "message": "Web client connected to PyGarage Vision Server",
            "severity": "INFO",
        },
    })

    # Background task to send tracking states periodically
    async def state_sender():
        try:
            while True:
                state = manager.get_latest_state()
                await websocket.send_json({
                    "type": "TRACKING_STATE",
                    "payload": state,
                })
                await asyncio.sleep(0.033)  # ~30 Hz
        except Exception:
            pass

    sender_task = asyncio.create_task(state_sender())

    try:
        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                manager.handle_command(cmd)
            except Exception as exc:
                print(f"[WebSocket Error] Command parse failure: {exc}", file=sys.stderr)
    except WebSocketDisconnect:
        manager._active_connections.discard(websocket)
        sender_task.cancel()
    except Exception:
        manager._active_connections.discard(websocket)
        sender_task.cancel()


def main():
    parser = argparse.ArgumentParser(description="PyGarage Vision Streaming Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface to bind.")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on.")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera device index.")
    args = parser.parse_args()

    manager.config.camera.camera_id = args.camera_id
    print("=" * 70)
    print(" PyGarage Vision Lab — Web Streaming Server")
    print("=" * 70)
    print(f" HTTP & MJPEG Stream : http://localhost:{args.port}/video_feed")
    print(f" WebSocket Endpoint  : ws://localhost:{args.port}/ws")
    print(f" Health Check        : http://localhost:{args.port}/health")
    print("=" * 70)

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
