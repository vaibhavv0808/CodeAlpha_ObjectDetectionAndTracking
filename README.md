# CodeAlpha_ObjectDetectionAndTracking

Real-time **Object Detection and Multi-Object Tracking** built by **Vaibhav Verma** for the **CodeAlpha Artificial Intelligence Internship (Task 4)**.

This repository provides two complete, zero-API-key implementations:
1. **Python CLI Pipeline (`detect_and_track.py` + `tracker.py`)**: Uses **YOLOv8n** (`ultralytics`) + a self-contained **SORT** tracker (`numpy` + `scipy.optimize.linear_sum_assignment`) with OpenCV for webcam and video-file tracking.
2. **Live Browser Web App (`index.html`, `style.css`, `script.js`)**: Pure HTML5, CSS3, and Vanilla JavaScript powered by **TensorFlow.js (`@tensorflow-models/coco-ssd`)** and a real-time IoU + constant-velocity **SORT-style tracker** with Hungarian assignment—deployed directly on GitHub Pages.

---

## Live Demo

- **Live Web App (GitHub Pages):** [https://vaibhavv0808.github.io/CodeAlpha_ObjectDetectionAndTracking/](https://vaibhavv0808.github.io/CodeAlpha_ObjectDetectionAndTracking/)

---

## Features

### Python CLI (YOLOv8 + SORT)
- **Self-contained SORT Tracker (`tracker.py`)**: 7-state constant-velocity Kalman filter (`[cx, cy, s, r, vx, vy, vs]`) implemented purely with NumPy + optimal bipartite matching via SciPy's `linear_sum_assignment` (no legacy `filterpy` dependency).
- **Configurable Track Lifecycle**: Tune `max_age`, `min_hits`, and `iou_threshold`.
- **Flexible Video Input**: Supports live webcams (`--source 0`) and local video files (`--source video.mp4`).
- **Annotated Video Export**: Save tracked output videos with `--save output.mp4`.
- **Rich Overlays**: Color-coded bounding boxes per ID, class name, confidence score, persistent Tracking ID (`ID: 1`, `ID: 2`, ...), active object count, total unique IDs seen, and live smoothed FPS.

### Live Browser Web App (TensorFlow.js + SORT)
- **Zero Backend / Zero API Keys**: Runs 100% client-side using TensorFlow.js and `coco-ssd`.
- **Dual Input Modes**:
  - **Live Camera**: Start/stop webcam feed with Front/Back camera switching on mobile & desktop.
  - **Upload Video**: Upload any `.mp4` or `.webm` video file and play/pause with real-time tracking.
- **Persistent Multi-Object Tracking**: Real-time Hungarian IoU assignment with constant-velocity box prediction.
- **Interactive Controls & Telemetry**: Confidence threshold slider, snapshot PNG export, live FPS badge, active objects list, and total unique IDs counter.
- **Responsive Dark UI**: Adapts cleanly across mobile and desktop viewports.

---

## Architecture

```text
+-------------------------------------------------------------------------+
|                    Python Pipeline (Desktop / CLI)                      |
|  OpenCV VideoCapture -> YOLOv8n (ultralytics) -> SORT (NumPy + SciPy)   |
|                      -> Color-Coded Boxes + IDs + FPS -> Display / MP4  |
+-------------------------------------------------------------------------+

+-------------------------------------------------------------------------+
|                 Browser Web App (GitHub Pages / Static)                 |
|  Camera / Video File -> TensorFlow.js COCO-SSD -> JS SortTracker        |
|                      -> HTML5 Canvas Overlay + Telemetry Panel + PNG    |
+-------------------------------------------------------------------------+
```

---

## Project Structure

```text
CodeAlpha_ObjectDetectionAndTracking/
├── tracker.py            # Self-contained SORT tracker (NumPy Kalman + SciPy Hungarian)
├── detect_and_track.py   # YOLOv8 + SORT OpenCV CLI for webcam & video files
├── requirements.txt      # Python dependencies
├── index.html            # Live browser web app markup
├── style.css             # Responsive dark-themed UI styles
├── script.js             # TF.js COCO-SSD inference + JS SORT tracker + canvas HUD
├── .gitignore            # Ignores caches, virtualenvs, weights, and sample videos
└── README.md             # Project documentation
```

---

## Installation & Python CLI Usage

### 1. Clone the Repository

```bash
git clone https://github.com/vaibhavv0808/CodeAlpha_ObjectDetectionAndTracking.git
cd CodeAlpha_ObjectDetectionAndTracking
```

### 2. Install Dependencies

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(On first run, `ultralytics` automatically downloads `yolov8n.pt`.)*

### 3. Run Object Detection & Tracking

**Webcam (default camera `0`):**
```bash
python detect_and_track.py --source 0 --conf 0.4
```

**Video File:**
```bash
python detect_and_track.py --source sample.mp4 --conf 0.4
```

**Video File with Saved Annotated Output:**
```bash
python detect_and_track.py --source sample.mp4 --conf 0.4 --save output.mp4
```

Press `q` (or `Esc`) in the preview window to quit cleanly.

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--source` | `0` | Camera index (`0`, `1`, ...) or path to video file |
| `--conf` | `0.4` | Minimum detection confidence threshold (`0.0`–`1.0`) |
| `--save` | `None` | Optional path to save annotated output video (`.mp4`) |
| `--model` | `yolov8n.pt` | YOLOv8 model weights |
| `--max-age` | `15` | Max missed frames before dropping a track |
| `--min-hits` | `3` | Min consecutive hits before emitting a track |
| `--iou-threshold` | `0.3` | Minimum IoU for Hungarian matching |
| `--no-display` | `False` | Disable OpenCV window (headless mode) |

---

## Author

**Vaibhav Verma**  
CodeAlpha Artificial Intelligence Internship — Task 4: Object Detection and Tracking
