# 2D Surgical Tool Pose Estimation via Top-Down Deep Learning and Adaptive Temporal Filtering

**Authors:** A. Dimitriadis¹, G. P. Moustris², and C. S. Tzafestas¹,²  
¹ *National Technical University of Athens (NTUA), School of ECE, Greece*  
² *HERON – Hellenic Robotics Center of Excellence, Athena Research Center, Greece*

---

## Overview

This repository implements a three-stage 2D surgical instrument pose estimation and tracking framework trained and evaluated on the [SurgPose](https://github.com/zijianwu1231/SurgPose) dataset (`1440 × 986` @ 30 Hz, 14 keypoints across bimanual manipulators):

1. **Stage 1 — Tool Localization (`YOLOv8m`):** Anchor-free bounding box detection with a `40 px` safety margin to prevent instrument tip truncation.
2. **Stage 2 — 2D Keypoint Estimation (`RTMPose-m` / `SimCC`):** Top-down `CSPNeXt-m` + channel attention pose estimator predicting 14 keypoints over 512-bin coordinate classification grids trained with KL Discretization Loss ($L_{\text{KLD}}$).
3. **Stage 3 — Adaptive Temporal Filtering (`One Euro Filter`):** Confidence-weighted temporal smoothing that preserves low latency during confident tracking while suppressing high-frequency jitter under motion blur and partial occlusions.

---

## Repository Structure

```text
.
├── data_prep/                  # Raw SurgPose video extraction & annotation consolidation
│   ├── __init__.py
│   ├── extract_frames.py       # Extract 30 FPS PNG frames from left/right trial videos
│   └── build_dataset.py        # Parse YAML keypoints/poses into clean RTMPose .pkl splits
├── requirements.txt            # Python dependencies
└── README.md
```

*(Upcoming modules: `detection/`, `pose_estimation/`, `filtering/`, and `evaluation/`.)*

---

## Installation

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## Data Preparation

Download the raw [SurgPose dataset](https://github.com/zijianwu1231/SurgPose) so that trials `000000` through `000033` follow the standard layout:

```text
<DATA_ROOT>/
├── 000000/
│   ├── regular/
│   │   ├── left_video.mp4
│   │   └── right_video.mp4
│   ├── keypoints_left.yaml
│   ├── keypoints_right.yaml
│   └── api_cp_data.yaml
├── 000001/
...
└── 000033/
```

### 1. Extract Video Frames (`extract_frames.py`)

Extract left-camera frames at `30 FPS` across all 34 trials (`000000`–`000033`). Existing extracted trials are automatically skipped unless `--overwrite` is passed:

```bash
python -m data_prep.extract_frames --data-root /path/to/SurgPoseDataset/Data --camera left
```

Useful options:
- `--camera {left,right,both}`: Extract left, right, or both stereo streams (default: `left`).
- `--start-trial 0 --end-trial 33`: Process a contiguous range of trials.
- `--trials 0 31`: Extract specific trial IDs only.
- `--overwrite`: Re-extract frames even if `frame-*.color.png` files already exist.

Frames are saved to `<DATA_ROOT>/<trial_id>/extracted_images/<camera>_frames/frame-XXXXXX.color.png`.

### 2. Build Clean Pickle Datasets (`build_dataset.py`)

Consolidate raw YAML annotations (`000000`–`000019` for **train**, `000020`–`000033` for **test**) into sorted, integer-indexed pickle files with built-in visibility auditing:

```bash
python -m data_prep.build_dataset \
    --data-root /path/to/SurgPoseDataset/Data \
    --output-dir /path/to/SurgPoseDataset/Processed \
    --camera left \
    --splits both
```

Useful options:
- `--camera {left,right,both}`: Build left (`surgpose_<split>_clean_final.pkl`) and/or right (`surgpose_<split>_right_clean_final.pkl`) datasets.
- `--relative-paths`: Store `image_path` relative to `--data-root` for cross-machine portability.
- `--verify-images`: Enforce that every referenced `.png` frame exists on disk before saving.
- `--no-3d-pose`: Skip parsing `api_cp_data.yaml` 3D ground-truth poses.

#### Output Pickle Schema

Each generated `.pkl` file contains a nested dictionary `{trial_str: {frame_int: frame_dict}}`:

```python
{
    "000000": {
        0: {
            "keypoints": np.ndarray(shape=(14, 3), dtype=np.float32),  # [x_px, y_px, visibility] (0.0=missing, 2.0=visible)
            "image_path": ".../000000/extracted_images/left_frames/frame-000000.color.png",
            "dims": (1440, 986),
            "pose_3d": np.ndarray(shape=(14,), dtype=np.float32),      # [t_psm1(3), q_psm1(4), t_psm3(3), q_psm3(4)]
        },
        ...
    }
}
```

To load a pickle in downstream scripts and remap image paths to any local directory (including legacy Colab pickles):

```python
from data_prep import load_surgpose_pkl

dataset = load_surgpose_pkl(
    "Processed/surgpose_train_clean_final.pkl",
    data_root="/local/path/to/SurgPoseDataset/Data",
)
```

---

## Acknowledgments

Funded by the European Union under Horizon Europe grant No. 101136568 – **HERON**.
