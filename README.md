# PyGarage

**PyGarage** is a Python experimentation laboratory focused on building real-time computer vision, machine learning, and interactive graphics experiments from foundational principles.

Each experiment is self-contained under `experiments/`, follows clean architectural patterns, and prioritizes readability, stability, and high performance.

---

## Active Experiments

| [`face_tracking`](experiments/face_tracking/) | Real-time face (478 pts) and multi-hand (21 pts/hand) landmark tracking with left/right detection and skeleton visualization. | Completed (Experiment 1) |

---

## Getting Started

### Prerequisites

* Python 3.9+ (tested up to Python 3.14 on macOS Apple Silicon & Linux/Windows)
* A functioning webcam

### Quick Start

1. Clone the repository:
   ```bash
   git clone https://github.com/TheCreativeCodeFlow/PyGarage.git
   cd PyGarage
   ```

2. Set up a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Launch an experiment:
   ```bash
   python experiments/face_tracking/main.py
   ```

---

## Engineering Guidelines

* **Incremental Development**: Build and verify components stage by stage.
* **Minimal Dependencies**: Rely on standard library + targeted core libraries (OpenCV, MediaPipe, NumPy).
* **Resource Safety**: Always ensure hardware devices (cameras, file handles, windows) are cleaned up cleanly via context managers and `try...finally` guards.
* **Readable Pipeline**: Explicit data flow over complex abstractions.
