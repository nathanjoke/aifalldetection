# AI Fall Detection System

Real-time fall detection for elderly care from an ordinary camera or a video file.
The system estimates each person's body pose, tracks people across frames, recovers
keypoints hidden behind furniture, and confirms a fall in several steps before it raises an alert.
A web dashboard lets you upload videos or watch live detection.

<!-- Add a screenshot or GIF of the dashboard here, for example:
![Dashboard](docs/dashboard.png)
-->

## Highlights

- **Pose-based detection:** finds 17 COCO body keypoints per person with YOLOv8-Pose
- **Multi-person tracking:** follows each person with an IoU tracker and keeps a short history of their motion
- **Occlusion handling:** fills in hidden keypoints from recent motion and skeleton bone lengths, and supports furniture "occlusion zones" such as a bed or a table
- **Multi-stage state machine:** `MONITORING → RAPID_DESCENT → FALL_DETECTED → IMPACT → INACTIVITY_CHECK → CONFIRMED_FALL`.
  Normal activities, like sitting down quickly or lying on a bed, do not trigger an alarm
- **ML classifier:** an MLP trained on motion features confirms the rapid-descent stage
- **Web dashboard:** FastAPI + WebSocket backend with a React, Vite and Tailwind frontend.
  It supports video upload, live streaming, per-person state, and model and dataset statistics

## How it works

```mermaid
flowchart LR
    A[Camera / Video] --> B[YOLOv8-Pose<br/>keypoints]
    B --> C[Tracker<br/>person IDs]
    C --> D[Occlusion Engine<br/>keypoint imputation]
    D --> E[Kinematic Features<br/>velocity, torso angle, stillness]
    E --> F[MLP Classifier]
    E --> G[Fall State Machine]
    F --> G
    G --> H[Alert + Annotated Video]
```

| Stage | What it does |
|---|---|
| Pose detection | YOLOv8n-Pose finds the people and their 17 keypoints in each frame |
| Tracking | Matches each person between frames and keeps a 60-frame history of their keypoints |
| Occlusion recovery | Fills in low-confidence keypoints from the person's recent movement and body proportions |
| Feature extraction | Computes vertical velocity, angular velocity, torso angle, box aspect ratio, and stillness energy |
| Fall verification | Combines the classifier with timing rules (rapid descent → impact → no movement) before confirming a fall |

The longer-term target architecture, including features not built yet, is in [FALL_DETECTION_SYSTEM_DESIGN.md](FALL_DETECTION_SYSTEM_DESIGN.md).

## Model results

The dataset has 6,989 labeled samples. After processing there are 6,960 training samples,
split 70 / 15 / 15 into train, validation and test sets.
Each sample has 60 features: 14 numeric features × (mean, std, min, max) plus 4 boolean features × mean.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **MLP (128-64-32, ReLU, Adam)** ✅ | **96.65%** | 96.17% | **96.38%** | **96.27%** |
| Random Forest | 96.36% | 96.75% | 95.10% | 95.91% |
| SVM | 95.21% | 96.45% | 92.75% | 94.57% |
| Logistic Regression | 93.97% | 93.19% | 93.39% | 93.29% |

Confusion matrix of the MLP on the test set (1,044 samples):

| | Predicted No Fall | Predicted Fall |
|---|---|---|
| **Actual No Fall** | 557 | 18 |
| **Actual Fall** | 17 | 452 |

## Tech stack

**AI / CV:** Python, Ultralytics YOLOv8-Pose, PyTorch, OpenCV, NumPy, SciPy, scikit-learn, pandas
**Backend:** FastAPI, Uvicorn, WebSocket
**Frontend:** React 18, Vite, Tailwind CSS

## Getting started

Requirements: Python 3.10+ and Node.js 18+

```bash
git clone https://github.com/nathanjoke/aifalldetection.git
cd aifalldetection

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r web/requirements.txt   # also installs the core requirements.txt
```

### Run the web dashboard

```bash
python run.py
```

This starts the backend on http://localhost:8000 and the frontend on http://localhost:5173.
It runs `npm install` automatically the first time. On Windows you can also double-click `run.bat`.

### Run from the command line (no web)

```bash
# synthetic fall demo video
python run.py --source demo

# webcam
python run.py --source 0

# your own video, no live window
python run.py --source path/to/video.mp4 --save output.mp4 --no-show
```

| Option | Description |
|---|---|
| `--source` | `demo`, a webcam index (`0`), or a video file path |
| `--save` | Where to save the annotated output video (`""` to skip) |
| `--no-show` | Do not open the live OpenCV window |
| `--conf` | Pose detection confidence threshold (default 0.35) |
| `--device` | `cpu` or `cuda` (auto-detected by default) |
| `--no-ml` | Use the state machine only, without the MLP |

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/status` | Engine status, FPS, people in frame, current fall state |
| GET | `/api/model` · `/api/dataset` · `/api/performance` | Model details, dataset and evaluation results |
| POST | `/api/upload` | Upload a video (`.mp4`, `.avi`, `.mov`, `.mkv`) for processing |
| GET | `/api/result/{id}` · `/api/result/{id}/video` | Job result and annotated video |
| WS | `/ws/detection?source=demo` | Live detection stream |

## Project structure

```
├── run.py                        # launcher: web dashboard, or CLI with --source
├── fall_detection_all_in_one.py  # detection pipeline: pose detector, tracker, occlusion engine,
│                                 #   kinematics, MLP support, state machine, visualizer
├── web/
│   ├── backend/                  # FastAPI server
│   └── frontend/                 # React + Vite + Tailwind dashboard
├── rapid_descent_*.pkl           # trained MLP, scaler, feature columns
└── yolov8n-pose.pt               # pose model weights
```

## Limitations and future work

- The model was tested on a held-out set from the same dataset. Accuracy on new cameras, rooms or lighting may be lower.
- Possible next steps: a temporal model (ST-GCN or a transformer) over keypoint sequences, alerts by LINE or SMS, and running on edge devices such as Jetson.

## Privacy

All processing runs locally. No video is sent to any external service.
