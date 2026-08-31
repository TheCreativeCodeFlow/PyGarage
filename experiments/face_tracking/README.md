# Face & Hand Tracking

## Objective

This experiment in **PyGarage** is a unified, real-time computer-vision pipeline that concurrently tracks:

* **Face** (478 dense 3D facial landmarks and contours)
* **Left Hand** (21 3D skeletal landmarks + handedness classification)
* **Right Hand** (21 3D skeletal landmarks + handedness classification)

The goal is to maintain high-precision, low-latency tracking and anti-aliased visual overlays using OpenCV and MediaPipe Tasks, with independent module execution and dynamic mode switching.

---

## Current Capabilities

* **Real-time Face Tracking**: 478 3D landmark points including iris geometry and facial contour mesh.
* **Real-time Hand Tracking**: Up to 2 hands tracked concurrently across frames in `VIDEO` mode.
* **Left / Right Hand Classification**: Automatic handedness detection with mirror-compensation.
* **Combined Pipeline**: Face and both hands tracked simultaneously without mutual interference.
* **Dynamic Tracking Modes**: Cycle seamlessly between `Face + Hands`, `Face Only`, and `Hands Only` at runtime.
* **Rich Visual Overlays**: Independent toggles for landmark dots, face mesh wireframe, hand skeleton bones, and handedness tags.
* **Telemetry HUD**: Real-time FPS, active tracking mode, and face/hand presence indicators.

---

## Technologies

* **Python 3.9+** (Primary language)
* **OpenCV (`cv2`)**: Hardware camera capture, image transformations, rendering primitives, display window, and keyboard interaction.
* **MediaPipe Tasks (`FaceLandmarker` & `HandLandmarker`)**: Deep learning vision models running in `VIDEO` mode with CPU / XNNPACK delegation for jitter-free tracking.
* **NumPy**: Buffer manipulations and array operations.

---

## Architecture

```text
Webcam
  ↓
OpenCV Capture (Camera)
  ↓
BGR Frame Buffer (NumPy)
  ↓
Tracker Manager
  ├── Face Tracker (MediaPipe Face Landmarker - 478 pts)
  └── Hand Tracker (MediaPipe Hand Landmarker - 21 pts / hand)
  ↓
Combined Tracking Results (Dataclasses)
  ↓
Visualization Layer (Dots, Face Mesh, Hand Bones, Labels, HUD)
  ↓
OpenCV HighGUI Window Display
```

---

## Architectural Decisions

* **Why is `hand_tracker.py` separate from `face_tracker.py`?**
  Each tracking model encapsulates distinct input requirements, model weights, and output topologies. Keeping them separated allows either model to be tested, benchmarked, or upgraded independently without touching the other.
* **Why is `tracker_manager.py` needed?**
  The application needs a single unified interface that coordinates multiple independent tracking systems, routes video frames, and manages runtime tracking mode switching (`Face + Hands`, `Face Only`, `Hands Only`).
* **Why is visualization decoupled?**
  Tracking models produce structured mathematical data (`HandLandmark`, `FaceTrackingResult`), while the visualizer decides how that data is rendered. This keeps the vision pipeline clean and testable without GUI dependencies.

---

## Landmark Topologies & Data Structures

### Face Landmarks (478 Points)
* 468 facial mesh landmarks covering contours, lips, eyes, eyebrows, nose, and cheeks.
* 10 iris landmarks (5 per eye) for gaze tracking.

### Hand Landmarks (21 Points per Hand)
Each detected hand provides 21 standard keypoints:
* `0`: Wrist
* `1-4`: Thumb (CMC, MCP, IP, Tip)
* `5-8`: Index Finger (MCP, PIP, DIP, Tip)
* `9-12`: Middle Finger (MCP, PIP, DIP, Tip)
* `13-16`: Ring Finger (MCP, PIP, DIP, Tip)
* `17-20`: Pinky Finger (MCP, PIP, DIP, Tip)

> [!NOTE]
> **Z Coordinate Interpretation**: MediaPipe's landmark $Z$ coordinate represents relative depth (with the wrist / face center as origin) scaled approximately to screen width, rather than true physical metric depth (meters).

---

## Installation

```bash
# 1. Activate virtual environment
python3 -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Running the Experiment

Launch with default settings (Camera 0, 720p, Face + Hands, mirrored):

```bash
python experiments/face_tracking/main.py
```

### CLI Arguments

```bash
# Start directly in a specific tracking mode
python experiments/face_tracking/main.py --mode hands
python experiments/face_tracking/main.py --mode face

# Custom camera resolution or device index
python experiments/face_tracking/main.py --camera-id 0 --width 1280 --height 720

# Disable camera selfie mirroring
python experiments/face_tracking/main.py --no-mirror
```

---

## Keyboard Controls

| Key | Action | Description |
| :--- | :--- | :--- |
| **`T`** | **Cycle Mode** | Cycles through `Face + Hands` $\rightarrow$ `Face Only` $\rightarrow$ `Hands Only`. |
| **`M`** | **Toggle Face Mesh** | Toggles 468-point facial wireframe tessellation lines. |
| **`C`** | **Toggle Hand Bones** | Toggles 21-point hand skeleton connection lines. |
| **`D`** | **Toggle Dots** | Toggles landmark dots for both face and hands. |
| **`F`** | **Toggle HUD** | Toggles the real-time telemetry HUD overlay. |
| **`R`** | **Reset** | Re-initializes all MediaPipe tracking states. |
| **`Q`** / **`ESC`** | **Exit** | Shuts down the pipeline, releases camera, and closes windows. |

---

## Future Possibilities

* Gesture recognition (pinch, thumbs up, open palm, peace sign)
* Finger counting and state estimation (folded vs extended)
* Virtual mouse / air canvas drawing
* Hand-to-face spatial interaction (e.g. touching face, covering mouth/eyes)
* Head and hand 3D pose estimation
* Augmented reality (AR) face and hand filters
