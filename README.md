# 2D Surgical Tool Pose Estimation via Top-Down Deep Learning and Adaptive Temporal Filtering

**Authors:** A. Dimitriadis¹, G. P. Moustris², and C. S. Tzafestas¹,²  
¹ *National Technical University of Athens (NTUA), School of ECE, Greece*  
² *HERON – Hellenic Robotics Center of Excellence, Athena Research Center, Greece*

---

## Overview

This repository implements a three-stage 2D surgical instrument pose estimation and tracking framework trained and evaluated on the [SurgPose](https://github.com/zijianwu1231/SurgPose) dataset (`1440 × 986` @ 30 Hz, 14 keypoints across bimanual manipulators `PSM1` and `PSM2`):

1. **Stage 1 — Tool Localization (`YOLOv8m`):** Anchor-free bounding box detection trained at `640 × 640` with a `40 px` safety margin around instrument keypoints to prevent tip truncation.
2. **Stage 2 — 2D Keypoint Estimation (`RTMPose-m` / `SimCC`):** Top-down `CSPNeXt-m` + channel attention pose estimator (`256 × 256` RoI) predicting 14 keypoints over 512-bin coordinate classification grids trained with KL Discretization Loss ($L_{\text{KLD}}$).
3. **Stage 3 — Adaptive Temporal Filtering (`One Euro Filter`):** Confidence-weighted viscosity zones that maintain low latency on high-confidence SimCC predictions while suppressing high-frequency jitter during motion blur and partial occlusions.

---

## Repository Structure

```text
.
├── data_prep/                      # Raw SurgPose video extraction & YAML consolidation
│   ├── __init__.py
│   ├── extract_frames.py           # Extract 30 FPS PNG frames from left/right trial videos
│   └── build_dataset.py            # Parse YAML keypoints/poses into clean RTMPose .pkl splits
├── detection/                      # Stage 1: YOLOv8m surgical tool localization
│   ├── __init__.py
│   ├── prepare_yolo_data.py        # .pkl -> YOLO train/val/test structure + 40px-padded bbox .txt + data.yaml
│   ├── train_yolo.py               # Train YOLOv8m (640x640, AdamW, lr=1e-2, batch 32, 20 epochs)
│   └── export_detections.py        # Test-set val metrics & per-trial predicted bbox JSON export
├── pose_estimation/                # Stage 2: RTMPose-m (SimCC) 2D keypoint estimation
│   ├── __init__.py
│   ├── prepare_coco_data.py        # .pkl -> COCO Keypoint JSONs (train/val + YOLO-coupled test)
│   ├── rtmpose_config.py           # Centralized CSPNeXt-m + RTMCCHead + KLDiscretLoss MMEngine config
│   └── train_rtmpose.py            # Train RTMPose-m (256x256, AdamW, lr=4e-3, batch 32, 20 epochs)
├── filtering/                      # Stage 3: Adaptive confidence-weighted temporal smoothing
│   ├── __init__.py
│   └── one_euro.py                 # OneEuroFilter & AdaptivePoseOneEuroFilter (viscosity zones)
├── evaluation/                     # End-to-end inference, OKS AP (Table II), & jitter metrics (Table III)
│   ├── __init__.py
│   ├── predict_poses.py            # Run RTMPose-m on test JSON and export raw & smoothed keypoints
│   └── evaluate_pipeline.py        # Compute per-trial/per-tool OKS AP_50-95 and PSM1/PSM2 jitter CSVs
├── requirements.txt                # Python dependencies
└── README.md
```

---

## Installation

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate
```

1. Install **PyTorch** matching your CUDA version (e.g., PyTorch 2.4 + CUDA 12.1):
   ```bash
   pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
   ```
2. Install **MMCV** using OpenMMLab's pre-built wheel index (avoids source compilation and `openmim` issues on Python 3.12):
   ```bash
   pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.4/index.html
   ```
3. Install the remaining dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Step 0: Data Preparation (`data_prep/`)

Download the raw [SurgPose dataset](https://github.com/zijianwu1231/SurgPose) (`000000`–`000019` train, `000020`–`000033` test):

```bash
# 1. Extract 30 FPS left-camera frames
python -m data_prep.extract_frames --data-root /path/to/SurgPoseDataset/Data --camera left

# 2. Consolidate YAML annotations into clean train & test pickles
python -m data_prep.build_dataset \
    --data-root /path/to/SurgPoseDataset/Data \
    --output-dir /path/to/SurgPoseDataset/Processed \
    --camera left \
    --splits both
```

---

## Stage 1: Surgical Tool Detection (`detection/`)

```bash
# 1. Prepare YOLO dataset (40 px safety margin, 80/20 split)
python -m detection.prepare_yolo_data \
    --train-pkl /path/to/SurgPoseDataset/Processed/surgpose_train_clean_final.pkl \
    --test-pkl /path/to/SurgPoseDataset/Processed/surgpose_test_clean_final.pkl \
    --data-root /path/to/SurgPoseDataset/Data \
    --output-dir datasets/yolo_surgpose \
    --padding-px 40

# 2. Train YOLOv8m
python -m detection.train_yolo \
    --data datasets/yolo_surgpose/data.yaml \
    --model yolov8m.pt \
    --epochs 20 \
    --imgsz 640 \
    --batch 32 \
    --optimizer AdamW \
    --lr0 0.01

# 3. Evaluate on test split & export per-trial predicted bounding boxes
python -m detection.export_detections \
    --weights runs/detect/surgpose_yolov8m/weights/best.pt \
    --data-yaml datasets/yolo_surgpose/data.yaml \
    --test-pkl /path/to/SurgPoseDataset/Processed/surgpose_test_clean_final.pkl \
    --data-root /path/to/SurgPoseDataset/Data \
    --output-dir outputs/yolo_test_bboxes
```

---

## Stage 2: 2D Pose Estimation (`pose_estimation/`)

```bash
# 1. Prepare COCO JSONs (1.2x padded GT boxes for train/val; Stage 1 YOLO boxes for test)
python -m pose_estimation.prepare_coco_data \
    --train-pkl /path/to/SurgPoseDataset/Processed/surgpose_train_clean_final.pkl \
    --test-pkl /path/to/SurgPoseDataset/Processed/surgpose_test_clean_final.pkl \
    --yolo-preds-dir outputs/yolo_test_bboxes \
    --data-root /path/to/SurgPoseDataset/Data \
    --output-dir datasets/coco_surgpose \
    --padding-factor 1.2

# 2. Train RTMPose-m (SimCC)
python -m pose_estimation.train_rtmpose \
    --train-json datasets/coco_surgpose/surgical_train.json \
    --val-json datasets/coco_surgpose/surgical_val.json \
    --work-dir work_dirs/rtmpose_surgical \
    --epochs 20 \
    --batch-size 32 \
    --lr 0.004
```

---

## Stage 3 & End-to-End Evaluation (`filtering/` & `evaluation/`)

### 1. Run Top-Down Pose Inference + Adaptive One Euro Smoothing
Runs `RTMPose-m` once over the 14 test trials using the YOLO-predicted boxes and applies the confidence-weighted One Euro Filter (resetting filter state at trial boundaries):

```bash
python -m evaluation.predict_poses \
    --test-json datasets/coco_surgpose/surgical_test_yolo.json \
    --checkpoint work_dirs/rtmpose_surgical/best_coco_AP_epoch_20.pth \
    --output-dir outputs/pose_predictions \
    --filter-mode zones
```

*(You can also re-run Stage 3 standalone with different filter modes via `python -m filtering.one_euro --gt-json ... --pred-json ... --output-json ... --mode {zones,quadratic,linear,static}`.)*

### 2. Compute OKS $\text{AP}_{50\text{--}95}$ (Table II) & Kinematic Jitter Metrics (Table III)
Evaluates overall and per-instrument $\text{AP}_{50\text{--}95}$ ($\sigma = 0.05$) across `LND`, `MND`, `M.For`, `Sci`, `For`, and `Pro`, as well as frame-to-frame acceleration (`px/f²`), velocity (`px/f`), and path length (`px`) for `PSM1` and `PSM2`:

```bash
python -m evaluation.evaluate_pipeline \
    --gt-json datasets/coco_surgpose/surgical_test_yolo.json \
    --raw-pred-json outputs/pose_predictions/raw_predictions.keypoints.json \
    --smooth-pred-json outputs/pose_predictions/smoothed_predictions.keypoints.json \
    --output-dir outputs/evaluation
```

Outputs saved to `outputs/evaluation/`:
- `per_trial_ap.csv` — Per-trial `AP_total`, `AP_left`, and `AP_right` (Raw vs. Smooth)
- `per_tool_ap_table2.csv` — Per-instrument $\text{AP}_{50\text{--}95}$ reproducing Table II
- `kinematic_jitter_table3.csv` — `PSM1` & `PSM2` acceleration, velocity, and path length (`Mean ± SD`) reproducing Table III

---

## Acknowledgments

Funded by the European Union under Horizon Europe grant No. 101136568 – **HERON**.
