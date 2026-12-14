# Basketball Tracker

A computer-vision pipeline for detecting and tracking basketball players, referees, and the ball in video. It runs a custom Ultralytics YOLO model, associates detections across frames with ByteTrack, estimates player team colors by clustering jersey pixels, and writes an annotated video.

## Features

- Detects `Player`, `Ref`, and `Ball` classes with a custom YOLO model.
- Tracks players and referees across frames with Supervision's ByteTrack.
- Estimates two teams from player jersey colors using scikit-learn KMeans.
- Draws player IDs, team-colored markers, referee markers, and ball markers on output frames.
- Can reuse cached detections/tracks from a pickle stub.

## Requirements

- Python 3.11 is the version used by the project's existing environment; other compatible Python versions may work.
- A trained Ultralytics model saved as `models/best.pt`.
- The input clip at `input_videos/cavscelticsclip.mp4`, or update the path in `main.py`.

Model weights (`*.pt`) are intentionally ignored by Git and are not included in this repository. Add your own compatible weights locally at `models/best.pt` before running the pipeline.

## Setup

From the repository root, create and activate a virtual environment, then install the runtime dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ultralytics supervision scikit-learn opencv-python
```

Create the model directory and place the trained weights there:

```sh
mkdir -p models output_videos
# Copy or download your trained model to models/best.pt
```

## Run the tracker

Run from the repository root so the relative asset paths resolve correctly:

```sh
python main.py
```

The annotated result is written to `output_videos/output_video.mp4`.

`main.py` uses `stubs/track_stubs.pkl` when it exists, which skips inference and reuses cached tracks. Use that cache only with the video it was generated for. To run detection again, change `read_from_stub=True` to `read_from_stub=False` in `main.py`; the tracker will regenerate the stub at the configured path.

## Training and experiments

- `training/bball_training_yolo_v5.ipynb` contains the YOLO training workflow.
- `training/Basketball-Players-25/` contains the dataset configuration and dataset files. See its `README.dataset.txt` and `README.roboflow.txt` for dataset attribution and details.
- `dev_and_analysis/` contains exploratory notebooks.

Training outputs and model weights are local artifacts; the `.gitignore` excludes `runs/`, `training/runs/`, and `*.pt` files to avoid committing generated files and oversized checkpoints.

## Project layout

```text
.
├── main.py                 # End-to-end video tracking pipeline
├── yolo_inference.py       # Standalone YOLO inference example
├── trackers/               # Detection, tracking, and annotation
├── team_assigner/          # Player color clustering and team assignment
├── utils/                  # Video and bounding-box helpers
├── input_videos/           # Input basketball clip
├── output_videos/          # Generated videos and image outputs
├── stubs/                  # Cached track data
├── training/               # Dataset, training notebook, and run artifacts
└── dev_and_analysis/       # Analysis notebooks
```
