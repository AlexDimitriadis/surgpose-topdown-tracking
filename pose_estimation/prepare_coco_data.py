"""Convert SurgPose pickle datasets into COCO Keypoint JSON files for RTMPose.

Supports:
1. Training & validation splits (``surgical_train.json``, ``surgical_val.json``)
   using a ``1.2x`` scale-padded ground-truth bounding box around visible keypoints
   (matching the HMSR RTMPose-m training setup).
2. Test set generation:
   - Top-down end-to-end mode (``--yolo-preds-dir``): uses Stage 1 YOLOv8 predicted
     bounding boxes (highest confidence per frame). If YOLOv8 misses a frame, falls
     back causally to the **previous frame's predicted bounding box** (no GT leakage).
   - Oracle mode (without ``--yolo-preds-dir``): uses GT-derived bounding boxes.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from data_prep import DEFAULT_IMAGE_H, DEFAULT_IMAGE_W, load_surgpose_pkl

logger = logging.getLogger(__name__)

KEYPOINT_NAMES: tuple[str, ...] = (
    "L_Entry",
    "L_Shaft",
    "L_Joint",
    "L_Tip1",
    "L_Tip2",
    "L_Tip3",
    "L_Tip4",
    "R_Entry",
    "R_Shaft",
    "R_Joint",
    "R_Tip1",
    "R_Tip2",
    "R_Tip3",
    "R_Tip4",
)

SKELETON_LINKS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (2, 4),
    (2, 5),
    (2, 6),
    (7, 8),
    (8, 9),
    (9, 10),
    (9, 11),
    (9, 12),
    (9, 13),
)

DEFAULT_PADDING_FACTOR = 1.2
DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 42


def create_coco_skeleton_dict() -> dict[str, Any]:
    """Return an empty COCO keypoint dataset dictionary with SurgPose category schema."""
    return {
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "surgical_tool",
                "supercategory": "instrument",
                "keypoints": list(KEYPOINT_NAMES),
                "skeleton": [list(edge) for edge in SKELETON_LINKS],
            }
        ],
    }


def compute_scaled_bbox_xywh(
    keypoints: np.ndarray,
    padding_factor: float = DEFAULT_PADDING_FACTOR,
    padding_px: float | None = None,
    img_w: int = DEFAULT_IMAGE_W,
    img_h: int = DEFAULT_IMAGE_H,
) -> list[float] | None:
    """Compute COCO ``[x_tl, y_tl, width, height]`` bounding box around visible keypoints.

    If ``padding_px`` is specified, adds a fixed pixel margin on all sides (clipped to
    image dimensions). Otherwise scales width/height by ``padding_factor`` (default ``1.2``).
    """
    kpts = np.asarray(keypoints, dtype=np.float32)
    visible = kpts[kpts[:, 2] > 0.0]
    if len(visible) == 0:
        return None

    min_x, min_y = np.min(visible[:, :2], axis=0)
    max_x, max_y = np.max(visible[:, :2], axis=0)

    if padding_px is not None:
        x1 = max(0.0, float(min_x) - padding_px)
        y1 = max(0.0, float(min_y) - padding_px)
        x2 = min(float(img_w), float(max_x) + padding_px)
        y2 = min(float(img_h), float(max_y) + padding_px)
        return [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]

    w = float(max_x - min_x)
    h = float(max_y - min_y)
    cx = float(min_x) + w / 2.0
    cy = float(min_y) + h / 2.0

    new_w = max(1.0, w * padding_factor)
    new_h = max(1.0, h * padding_factor)
    return [cx - new_w / 2.0, cy - new_h / 2.0, new_w, new_h]


def _records_to_coco_json(
    records: Sequence[tuple[str, int, dict[str, Any]]],
    output_path: Path,
    padding_factor: float = DEFAULT_PADDING_FACTOR,
    padding_px: float | None = None,
) -> dict[str, Any]:
    """Serialize ``(trial_id, frame_id, frame_data)`` records into a COCO JSON file."""
    coco = create_coco_skeleton_dict()
    ann_id = 0

    for img_id, (trial_id, frame_id, data) in enumerate(records):
        img_w, img_h = data.get("dims", (DEFAULT_IMAGE_W, DEFAULT_IMAGE_H))
        coco["images"].append(
            {
                "id": img_id,
                "trial_id": trial_id,
                "frame_id": int(frame_id),
                "file_name": data["image_path"],
                "width": int(img_w),
                "height": int(img_h),
            }
        )

        kpts = np.asarray(data["keypoints"], dtype=np.float32)
        visible_count = int(np.sum(kpts[:, 2] > 0.0))
        bbox = compute_scaled_bbox_xywh(
            keypoints=kpts,
            padding_factor=padding_factor,
            padding_px=padding_px,
            img_w=int(img_w),
            img_h=int(img_h),
        )
        if bbox is not None and visible_count > 0:
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": float(bbox[2] * bbox[3]),
                    "iscrowd": 0,
                    "keypoints": kpts.flatten().tolist(),
                    "num_keypoints": visible_count,
                }
            )
            ann_id += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(coco, fh)

    logger.info(
        "Saved COCO JSON -> %s (%d images, %d annotations)",
        output_path,
        len(coco["images"]),
        len(coco["annotations"]),
    )
    return coco


def prepare_coco_train_val(
    train_pkl: Path,
    output_dir: Path,
    data_root: Path | None = None,
    padding_factor: float = DEFAULT_PADDING_FACTOR,
    padding_px: float | None = None,
    val_ratio: float = DEFAULT_VAL_RATIO,
    split_mode: str = "frame",
    seed: int = DEFAULT_SEED,
) -> tuple[Path, Path]:
    """Generate ``surgical_train.json`` and ``surgical_val.json`` from ``train_pkl``."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    dataset = load_surgpose_pkl(train_pkl, data_root=data_root)
    rng = random.Random(seed)

    train_records: list[tuple[str, int, dict[str, Any]]] = []
    val_records: list[tuple[str, int, dict[str, Any]]] = []

    if split_mode == "trial":
        trial_ids = sorted(dataset.keys())
        rng.shuffle(trial_ids)
        n_val_trials = max(1, int(round(len(trial_ids) * val_ratio)))
        val_set = set(trial_ids[:n_val_trials])
        for t_id in sorted(dataset.keys()):
            target = val_records if t_id in val_set else train_records
            for f_id in sorted(dataset[t_id].keys()):
                target.append((t_id, int(f_id), dataset[t_id][f_id]))
    elif split_mode == "frame":
        all_records = [
            (t_id, int(f_id), dataset[t_id][f_id])
            for t_id in sorted(dataset.keys())
            for f_id in sorted(dataset[t_id].keys())
            if "keypoints" in dataset[t_id][f_id]
        ]
        rng.shuffle(all_records)
        split_idx = int(len(all_records) * (1.0 - val_ratio))
        train_records = all_records[:split_idx]
        val_records = all_records[split_idx:]
    else:
        raise ValueError(f"Unknown split_mode={split_mode!r}; expected 'frame' or 'trial'.")

    train_json = output_dir / "surgical_train.json"
    val_json = output_dir / "surgical_val.json"

    _records_to_coco_json(train_records, train_json, padding_factor=padding_factor, padding_px=padding_px)
    _records_to_coco_json(val_records, val_json, padding_factor=padding_factor, padding_px=padding_px)
    return train_json, val_json


def _load_yolo_trial_predictions(yolo_preds_dir: Path) -> dict[str, tuple[str, dict[str, list[dict[str, Any]]]]]:
    """Load per-trial YOLO JSON files exported by ``detection.export_detections``."""
    preds_by_trial: dict[str, tuple[str, dict[str, list[dict[str, Any]]]]] = {}
    for jf in sorted(yolo_preds_dir.glob("*.json")):
        with jf.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        t_id = str(payload.get("trial_id", jf.stem))
        # Legacy notebook JSONs lacked 'bbox_format' and stored center [xc, yc, w, h]
        bbox_format = payload.get("bbox_format", "xywh_center")
        frames_raw = payload.get("frames", {})
        parsed_frames: dict[str, list[dict[str, Any]]] = {}
        for f_key, content in frames_raw.items():
            if isinstance(content, dict) and "pred" in content:
                parsed_frames[str(f_key)] = content["pred"]
            elif isinstance(content, list):
                parsed_frames[str(f_key)] = content
            else:
                parsed_frames[str(f_key)] = []
        preds_by_trial[t_id] = (bbox_format, parsed_frames)
    return preds_by_trial


def _lookup_yolo_frame_preds(
    frames_map: dict[str, list[dict[str, Any]]],
    frame_id: int,
) -> list[dict[str, Any]]:
    """Look up predictions for ``frame_id`` across raw or zero-padded string keys."""
    s_id = str(frame_id)
    if s_id in frames_map:
        return frames_map[s_id]
    for pad in (6, 5, 4, 3):
        padded = s_id.zfill(pad)
        if padded in frames_map:
            return frames_map[padded]
    return []


def prepare_coco_test(
    test_pkl: Path,
    output_json: Path,
    data_root: Path | None = None,
    yolo_preds_dir: Path | None = None,
    oracle_padding_factor: float = DEFAULT_PADDING_FACTOR,
    oracle_padding_px: float | None = None,
) -> Path:
    """Build test COCO JSON using either YOLO predicted boxes or oracle GT boxes.

    When ``yolo_preds_dir`` is provided:
        - Selects the highest-confidence YOLO box on each frame.
        - If a frame has no detection, reuses the **previous frame's predicted box**
          within the same trial (causal temporal fallback; never uses GT boxes).
        - Only if frame 0 of a trial has no detection, falls back to the full frame.
    """
    dataset = load_surgpose_pkl(test_pkl, data_root=data_root)

    if yolo_preds_dir is None:
        ordered_records = [
            (t_id, int(f_id), dataset[t_id][f_id])
            for t_id in sorted(dataset.keys())
            for f_id in sorted(dataset[t_id].keys())
            if "keypoints" in dataset[t_id][f_id]
        ]
        _records_to_coco_json(
            ordered_records,
            output_json,
            padding_factor=oracle_padding_factor,
            padding_px=oracle_padding_px,
        )
        return output_json

    if not yolo_preds_dir.is_dir():
        raise FileNotFoundError(f"YOLO predictions directory not found: {yolo_preds_dir}")

    yolo_trials = _load_yolo_trial_predictions(yolo_preds_dir)
    coco = create_coco_skeleton_dict()

    img_id = 0
    ann_id = 0
    direct_yolo_count = 0
    prev_frame_fallback_count = 0
    first_frame_full_fallback_count = 0

    for t_id in sorted(dataset.keys()):
        bbox_format, trial_preds = yolo_trials.get(t_id, ("xywh_topleft", {}))
        prev_bbox: list[float] | None = None

        for f_id in sorted(dataset[t_id].keys()):
            data = dataset[t_id][f_id]
            img_w, img_h = data.get("dims", (DEFAULT_IMAGE_W, DEFAULT_IMAGE_H))

            coco["images"].append(
                {
                    "id": img_id,
                    "trial_id": t_id,
                    "frame_id": int(f_id),
                    "file_name": data["image_path"],
                    "width": int(img_w),
                    "height": int(img_h),
                }
            )

            raw_preds = _lookup_yolo_frame_preds(trial_preds, int(f_id))
            if raw_preds:
                best = max(raw_preds, key=lambda p: float(p.get("score", 0.0)))
                bx, by, bw, bh = [float(v) for v in best["bbox"]]
                if bbox_format == "xywh_center":
                    bx = bx - bw / 2.0
                    by = by - bh / 2.0
                chosen_bbox = [bx, by, bw, bh]
                prev_bbox = chosen_bbox
                direct_yolo_count += 1
            elif prev_bbox is not None:
                chosen_bbox = list(prev_bbox)
                prev_frame_fallback_count += 1
            else:
                chosen_bbox = [0.0, 0.0, float(img_w), float(img_h)]
                prev_bbox = chosen_bbox
                first_frame_full_fallback_count += 1
                logger.warning(
                    "Trial %s frame %d: no YOLO detection on initial frame; using full image frame.",
                    t_id,
                    f_id,
                )

            kpts = np.asarray(data["keypoints"], dtype=np.float32)
            visible_count = int(np.sum(kpts[:, 2] > 0.0))

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "bbox": chosen_bbox,
                    "area": float(chosen_bbox[2] * chosen_bbox[3]),
                    "iscrowd": 0,
                    "keypoints": kpts.flatten().tolist(),
                    "num_keypoints": visible_count,
                }
            )
            ann_id += 1
            img_id += 1

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as fh:
        json.dump(coco, fh)

    logger.info(
        "Saved YOLO-coupled test COCO JSON -> %s | Direct YOLO: %d | Prev-frame fallback: %d | Init full-frame: %d",
        output_json,
        direct_yolo_count,
        prev_frame_fallback_count,
        first_frame_full_fallback_count,
    )
    return output_json


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare COCO Keypoint JSON annotations for Stage 2 RTMPose."
    )
    parser.add_argument(
        "--train-pkl",
        type=Path,
        default=None,
        help="Path to surgpose_train_clean_final.pkl (generates surgical_train.json & surgical_val.json).",
    )
    parser.add_argument(
        "--test-pkl",
        type=Path,
        default=None,
        help="Path to surgpose_test_clean_final.pkl (generates surgical_test.json or surgical_test_yolo.json).",
    )
    parser.add_argument(
        "--yolo-preds-dir",
        type=Path,
        default=None,
        help="Directory of per-trial YOLO JSON predictions for end-to-end test JSON generation.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional SurgPose Data/ directory to remap pickle image paths.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where generated COCO JSON files will be saved.",
    )
    parser.add_argument(
        "--padding-factor",
        type=float,
        default=DEFAULT_PADDING_FACTOR,
        help=f"GT bbox scale factor for Stage 2 training (default: {DEFAULT_PADDING_FACTOR}).",
    )
    parser.add_argument(
        "--padding-px",
        type=float,
        default=None,
        help="Optional fixed pixel padding around keypoints (overrides --padding-factor if set).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help=f"Validation split ratio for --train-pkl (default: {DEFAULT_VAL_RATIO}).",
    )
    parser.add_argument(
        "--split-mode",
        choices=("frame", "trial"),
        default="frame",
        help="Split train/val by frame (paper default) or by trial.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    if args.train_pkl is None and args.test_pkl is None:
        raise SystemExit("Provide at least one of --train-pkl or --test-pkl.")

    if args.train_pkl is not None:
        prepare_coco_train_val(
            train_pkl=args.train_pkl,
            output_dir=args.output_dir,
            data_root=args.data_root,
            padding_factor=args.padding_factor,
            padding_px=args.padding_px,
            val_ratio=args.val_ratio,
            split_mode=args.split_mode,
            seed=args.seed,
        )

    if args.test_pkl is not None:
        out_name = (
            "surgical_test_yolo.json"
            if args.yolo_preds_dir is not None
            else "surgical_test.json"
        )
        prepare_coco_test(
            test_pkl=args.test_pkl,
            output_json=args.output_dir / out_name,
            data_root=args.data_root,
            yolo_preds_dir=args.yolo_preds_dir,
            oracle_padding_factor=args.padding_factor,
            oracle_padding_px=args.padding_px,
        )


if __name__ == "__main__":
    main()
