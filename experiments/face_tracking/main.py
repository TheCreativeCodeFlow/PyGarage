"""Main application entry point for the PyGarage Face & Hand Tracking Experiment."""

import argparse
import os
import sys
from pathlib import Path
import cv2

# Enable direct script execution (e.g., `python experiments/face_tracking/main.py`)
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
    HandTrackerConfig,
    TrackingMode,
    VisualizerConfig,
)
from .tracker_manager import TrackerManager
from .utils import FPSCounter
from .visualizer import Visualizer


def parse_arguments() -> argparse.Namespace:
    """Parses command line options."""
    parser = argparse.ArgumentParser(
        description="PyGarage Face & Hand Tracking — Real-Time Multi-Model Vision Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="Device index of the webcam to open.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=1280,
        help="Desired camera frame capture width.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=720,
        help="Desired camera frame capture height.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all", "face", "hands"],
        default="all",
        help="Initial tracking mode: 'all' (Face + Hands), 'face', or 'hands'.",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Disable horizontal selfie-style camera mirroring.",
    )
    parser.add_argument(
        "--mesh",
        action="store_true",
        help="Enable face mesh wireframe by default on startup.",
    )
    parser.add_argument(
        "--no-hand-bones",
        action="store_true",
        help="Disable hand skeleton connections by default on startup.",
    )
    parser.add_argument(
        "--no-dots",
        action="store_true",
        help="Disable landmark dots by default on startup.",
    )
    return parser.parse_args()


def map_cli_mode(mode_arg: str) -> TrackingMode:
    """Maps CLI string to TrackingMode enum."""
    if mode_arg == "face":
        return TrackingMode.FACE_ONLY
    elif mode_arg == "hands":
        return TrackingMode.HANDS_ONLY
    return TrackingMode.FACE_AND_HANDS


def run_experiment(config: AppConfig) -> None:
    """Orchestrates camera capture, tracking pipeline, and interactive visualization."""
    camera = Camera(config.camera)
    tracker_mgr: Optional[TrackerManager] = None
    fps_counter = FPSCounter(window_size=30)
    visualizer = Visualizer(config.visualizer)

    print("=" * 65)
    print(" PyGarage — Real-Time Face & Hand Tracking Experiment")
    print("=" * 65)
    print(" Active Mode :", config.initial_mode.value)
    print(" Controls:")
    print("   [T]          : Cycle tracking mode (Face+Hands -> Face -> Hands)")
    print("   [M]          : Toggle face mesh wireframe")
    print("   [C]          : Toggle hand skeleton connections")
    print("   [D]          : Toggle landmark dots (face & hands)")
    print("   [F]          : Toggle HUD telemetry")
    print("   [R]          : Reset all trackers")
    print("   [Q] / [ESC]  : Exit application")
    print("=" * 65)

    try:
        # Step 1: Open Camera
        if not camera.open():
            print("[Error] Could not initialize camera. Exiting...", file=sys.stderr)
            return

        # Step 2: Initialize Tracker Manager (Face + Hands)
        tracker_mgr = TrackerManager(
            face_config=config.face_tracker,
            hand_config=config.hand_tracker,
            initial_mode=config.initial_mode,
        )

        # Step 3: Setup OpenCV Display Window
        cv2.namedWindow(config.window_title, cv2.WINDOW_NORMAL)

        # Step 4: Capture & Processing Loop
        consecutive_failures = 0
        max_consecutive_failures = 30

        while True:
            success, frame = camera.read()
            if not success or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_consecutive_failures:
                    print("[Error] Camera stopped producing frames. Exiting...", file=sys.stderr)
                    break
                continue

            consecutive_failures = 0

            # Update smoothed FPS metric
            current_fps = fps_counter.update()

            # Process frame through active trackers
            combined_result = tracker_mgr.process_frame(
                frame=frame,
                is_mirrored=config.camera.mirror,
            )

            # Render overlays and diagnostic HUD
            display_frame = visualizer.render(frame, combined_result, current_fps)

            # Show annotated frame
            cv2.imshow(config.window_title, display_frame)

            # Handle interactive keyboard controls
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):  # ESC or Q
                print("[Application] Exit requested by user.")
                break
            elif key in (ord("t"), ord("T")):
                new_mode = tracker_mgr.cycle_mode()
                print(f"[Controls] Tracking Mode: {new_mode.value}")
            elif key in (ord("m"), ord("M")):
                mesh_state = visualizer.toggle_face_mesh()
                print(f"[Controls] Face Mesh: {'ENABLED' if mesh_state else 'DISABLED'}")
            elif key in (ord("c"), ord("C")):
                bones_state = visualizer.toggle_hand_connections()
                print(f"[Controls] Hand Skeleton: {'ENABLED' if bones_state else 'DISABLED'}")
            elif key in (ord("d"), ord("D")):
                dots_state = visualizer.toggle_dots()
                print(f"[Controls] Landmark Dots: {'ENABLED' if dots_state else 'DISABLED'}")
            elif key in (ord("f"), ord("F")):
                hud_state = visualizer.toggle_hud()
                print(f"[Controls] HUD Telemetry: {'ENABLED' if hud_state else 'DISABLED'}")
            elif key in (ord("r"), ord("R")):
                tracker_mgr.reset()
                print("[Controls] All trackers re-initialized.")

            # Check if user clicked window close button
            if cv2.getWindowProperty(config.window_title, cv2.WND_PROP_VISIBLE) < 1:
                print("[Application] Window closed.")
                break

    except KeyboardInterrupt:
        print("\n[Application] Interrupted by user (Ctrl+C). Cleaning up...")
    except Exception as exc:
        print(f"\n[Application Error] Unexpected error during execution: {exc}", file=sys.stderr)
        raise
    finally:
        # Step 5: Guaranteed Clean Resource Release
        print("[Application] Shutting down and releasing resources...")
        camera.release()
        if tracker_mgr is not None:
            tracker_mgr.close()
        cv2.destroyAllWindows()
        print("[Application] Shutdown complete.")


def main() -> None:
    """CLI entry point."""
    args = parse_arguments()

    app_config = AppConfig(
        camera=CameraConfig(
            camera_id=args.camera_id,
            target_width=args.width,
            target_height=args.height,
            mirror=not args.no_mirror,
        ),
        face_tracker=FaceTrackerConfig(),
        hand_tracker=HandTrackerConfig(),
        visualizer=VisualizerConfig(
            initial_show_dots=not args.no_dots,
            initial_show_face_mesh=args.mesh,
            initial_show_hand_connections=not args.no_hand_bones,
        ),
        initial_mode=map_cli_mode(args.mode),
    )

    run_experiment(app_config)


if __name__ == "__main__":
    main()
