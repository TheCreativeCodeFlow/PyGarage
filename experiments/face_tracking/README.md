# Multi-Face & Multi-Hand Tracking with Gesture Recognition & Live Telemetry

## Objective

This experiment in **PyGarage** is an advanced, real-time computer-vision pipeline that concurrently detects, tracks, and analyzes:

* **Multiple Human Faces** (up to 4+ faces concurrently, each with 478 3D landmarks, bounding boxes, and session tracking IDs)
* **Multiple Hands** (up to 4+ hands concurrently, each with 21 3D skeletal landmarks, left/right classification, and session tracking IDs)
* **Orientation-Invariant Finger State Analysis** (discrete `OPEN` / `CLOSED` estimation for thumb, index, middle, ring, pinky per hand)
* **Geometry-Based Gesture Recognition Engine** (stable detection of Open Palm, Fist, Point, Peace, Three Fingers, Thumbs Up, Thumbs Down, Pinch)
* **Live In-Memory Detection Log & Telemetry Panel** (real-time, transient event stream showing state changes on the right side of the window)

---

## Live Detection Telemetry & Privacy Guarantee

> **PyGarage provides a real-time event stream showing meaningful state transitions detected by the vision pipeline. The telemetry exists only in memory for the current application session and is never persisted.**

### Strict Privacy Architecture:
* **ABSOLUTELY NO PERSISTENT DATA STORAGE**: No files, no SQLite/databases, no CSVs, no JSON logs, no network telemetry, no analytics.
* **No Image Storage**: No camera frames, screenshots, or landmark coordinates are saved to disk.
* **In-Memory Bounded Buffer**: All session events live inside a bounded FIFO queue (`collections.deque(maxlen=100)`) in Python memory.
* **Instant Vanish on Exit**: When the application closes, all session history is completely discarded.

---

## Current Capabilities

* **Multi-Face Landmark Tracking**: Detects and tracks multiple faces independently with 478 dense 3D points per face.
* **Face Bounding Boxes & Session IDs**: Derives tight bounding boxes and session-scoped labels (`Face #1`, `Face #2`, etc.) with palette-distinct accents.
* **Multi-Hand Landmark Tracking**: Detects and tracks up to 4 hands concurrently in `VIDEO` mode.
* **Left / Right Hand Classification**: Automatic handedness detection with camera selfie mirror-compensation (`LEFT #1`, `RIGHT #2`).
* **3D Geometric Finger State Analysis**: Calculates independent `OPEN` / `CLOSED` states for all 5 fingers on every hand using 3D Euclidean distances and joint straightness angles normalized by palm dimension ($L_{\text{palm}}$). Invariant to 3D hand rotation, tilting, and camera distance.
* **Gesture Recognition Engine**: Recognizes 8 standard hand gestures with temporal stabilization:
  - `OPEN_PALM`: All 5 fingers extended.
  - `FIST`: All 4 non-thumb fingers closed into palm.
  - `POINT`: Index finger extended, other fingers closed.
  - `PEACE`: Index and middle fingers extended in a V-shape.
  - `THREE_FINGERS`: 3 fingers extended.
  - `THUMBS_UP`: Thumb pointing vertically upward, other 4 fingers closed.
  - `THUMBS_DOWN`: Thumb pointing vertically downward, other 4 fingers closed.
  - `PINCH`: Thumb tip and index tip close together ($d / L_{\text{palm}} < 0.22$).
* **Live Detection Log Panel**: Right-side panel rendering timestamped events (`SYSTEM`, `FACE`, `HAND`, `FINGER`, `GESTURE`, `PERFORMANCE`, `TRACKING`) and live current-state statistics.
* **Dynamic Tracking Modes**: Seamlessly switch between `Face + Hands`, `Face Only`, and `Hands Only` at runtime with hotkey `T`.

---

## UI Layout

The application renders a unified widescreen interface with the camera view on the left and the telemetry panel on the right:

```text
┌───────────────────────────────────────┬──────────────────────────┐
│                                       │   LIVE DETECTION LOG     │
│                                       │   ● LIVE | NOT SAVED     │
│                                       │   [RUNNING] [AUTO-SCROLL]│
│                                       │                          │
│             CAMERA VIEW               │   22:29:01 SYSTEM        │
│                                       │   Tracking initialized   │
│       Face + Hand Landmarks           │                          │
│       Bounding Boxes & Mesh           │   22:29:02 FACE          │
│                                       │   Face #1 detected       │
│       LEFT HAND                       │                          │
│       T:O I:O M:C R:C P:C             │   22:29:03 HAND          │
│       Gesture: PEACE                  │   Left hand #1 detected  │
│                                       │                          │
│                                       │   22:29:04 GESTURE       │
│                                       │   Left Hand #1 → PEACE   │
│                                       │                          │
│                                       │   CURRENT STATE          │
│                                       │   Mode: Face + Hands     │
│                                       │   Faces: 1  |  Hands: 1  │
│ FPS: 58.7                             │   FPS: 58.7              │
└───────────────────────────────────────┴──────────────────────────┘
```

---

## Technologies

* **Python 3.9+** (Primary language)
* **OpenCV (`cv2`)**: Video capture, image processing, UI overlay rendering, and composite window display.
* **MediaPipe Tasks (`FaceLandmarker` & `HandLandmarker`)**: Machine learning models in `VIDEO` mode with CPU / XNNPACK acceleration.
* **NumPy**: Buffer manipulations and vector geometry.

---

## Architecture

```text
                         CAMERA
                           │
                           ▼
                         OpenCV
                           │
                           ▼
                    Tracker Manager
                    ┌──────┴──────┐
                    ▼             ▼
              Face Tracker    Hand Tracker
                    ▼             ▼
             Face Landmarks   Hand Landmarks
                                  ▼
                           Finger Analyzer
                                  ▼
                          Gesture Detector (Debounced)
                    └──────┬──────┘
                           ▼
                    Tracking Result
                           │
                ┌──────────┴──────────┐
                ▼                     ▼
           Visualizer            Event Detector
                │                     ▼
                │                Live Logger (In-Memory deque)
                │                     ▼
                │                 Log Panel
                │                     │
                └──────────┬──────────┘
                           ▼ (np.hstack)
                    OpenCV Window
```

### Separation of Concerns:
`Tracking ≠ Analysis ≠ Gesture Recognition ≠ Event Detection ≠ Logging ≠ Visualization`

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

### Option A: Desktop Window (OpenCV GUI)
Launch with default settings (Camera 0, 720p, Max 4 Faces, Max 4 Hands, Gestures & Live Log enabled):

```bash
python experiments/face_tracking/main.py
```

### Option B: Web Streaming Server (Connects to Next.js Frontend)
Start the FastAPI & WebSocket streaming server to broadcast live frames and telemetry to the web frontend:

```bash
python experiments/face_tracking/server.py --port 8000
```
- **MJPEG Video Stream**: `http://localhost:8000/video_feed`
- **WebSocket Endpoint**: `ws://localhost:8000/ws`
- **Health Check**: `http://localhost:8000/health`

### CLI Arguments (Desktop Mode)

```bash
# Configure maximum tracked entities
python experiments/face_tracking/main.py --max-faces 2 --max-hands 2

# Disable gesture recognition on startup
python experiments/face_tracking/main.py --no-gestures

# Hide the live log panel on startup
python experiments/face_tracking/main.py --no-log-panel

# Start directly in Face Only or Hands Only mode
python experiments/face_tracking/main.py --mode hands
python experiments/face_tracking/main.py --mode face

# Custom resolution
python experiments/face_tracking/main.py --width 1920 --height 1080

# Disable bounding boxes on startup
python experiments/face_tracking/main.py --no-boxes
```

---

## Keyboard Controls

| Key | Action | Description |
| :--- | :--- | :--- |
| **`G`** | **Toggle Gestures** | Toggles hand gesture recognition and on-screen gesture badges. |
| **`L`** | **Toggle Log Panel** | Shows/hides the right-side Live Detection Log panel. |
| **`P`** | **Pause / Resume Log** | Freezes the visible log feed for inspection while tracking continues. |
| **`X`** | **Clear Log** | Clears the in-memory log buffer (does not affect tracking). |
| **`A`** | **Toggle Auto-Scroll** | Toggles automatic scrolling to the latest event. |
| **`T`** | **Cycle Mode** | Cycles tracking mode: `Face + Hands` $\rightarrow$ `Face Only` $\rightarrow$ `Hands Only`. |
| **`B`** | **Toggle Boxes** | Toggles bounding boxes and entity identifier headers (`Face #1`, `Face #2`). |
| **`M`** | **Toggle Face Mesh** | Toggles 468-point facial wireframe tessellation lines. |
| **`C`** | **Toggle Hand Bones** | Toggles 21-point hand skeleton connection lines. |
| **`D`** | **Toggle Dots** | Toggles landmark dots on both face and hands. |
| **`F`** | **Toggle HUD** | Toggles the on-screen diagnostic HUD overlay. |
| **`R`** | **Reset** | Re-initializes MediaPipe trackers, event detector, and logs. |
| **`Q`** / **`ESC`** | **Exit** | Shuts down pipeline, releases camera, and closes window. |

---

## Known Limitations

* **Session-Scoped IDs**: `Face #1`, `Face #2`, `Hand #1` identify detection slots in the current frame stream, not persistent biometric identities across re-entries.
* **Heavy Occlusion**: If hands directly cover a face or overlap each other, tracking confidence may dip momentarily until separated.
* **Extreme Angles**: When hand is viewed purely edge-on (parallel to line of sight), depth uncertainty can occasionally make finger extension detection borderline.
