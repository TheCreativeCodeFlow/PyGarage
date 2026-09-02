# PyGarage

**PyGarage** is a computer vision experimentation laboratory focused on building real-time tracking, machine learning, and interactive graphics systems from foundational principles.

Each experiment is self-contained under `experiments/`, follows clean architectural patterns, and prioritizes readability, stability, and high performance.

---

## Active Experiments & Interfaces

| Component | Description | Status |
| :--- | :--- | :--- |
| [`experiments/face_tracking`](experiments/face_tracking/) | Real-time multi-face (478 pts), multi-hand (21 pts/hand) landmark tracking, finger state analysis, debounced gesture recognition, and in-memory live telemetry log. | Active / Tested |
| [`frontend`](frontend/) | Futuristic dark laboratory Next.js / React / TypeScript / Tailwind web interface for monitoring and controlling PyGarage computer-vision pipelines. | Active / Next.js 14 |

---

## Getting Started

### 1. Python Computer-Vision Pipeline

#### Prerequisites
* Python 3.9+ (tested up to Python 3.14 on macOS Apple Silicon, Linux, Windows)
* A functioning webcam

#### Setup & Run
```bash
# Set up virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Option A: Run native OpenCV desktop window
python experiments/face_tracking/main.py

# Option B: Run Web Streaming Server (Connects to Next.js Frontend)
python experiments/face_tracking/server.py --port 8000
```

---

### 2. Next.js Vision Lab Web Frontend

#### Prerequisites
* Node.js 18+ and npm

#### Setup & Run
```bash
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser to view the Vision Lab interface.

---

## Engineering Guidelines

* **Incremental Development**: Build and verify components stage by stage.
* **Separation of Concerns**: `Tracking ≠ Analysis ≠ Gesture Recognition ≠ Event Detection ≠ Logging ≠ Visualization`.
* **Zero Persistent Telemetry**: No camera frames, screenshots, or logs are written to disk; all session telemetry lives transiently in memory.
* **Resource Safety**: Always ensure hardware devices (cameras, file handles, windows) are cleaned up cleanly via context managers and `try...finally` guards.
