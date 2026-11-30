"""Convert SurgPose clean pickle datasets into Ultralytics YOLOv8 detection format.

Generates pure 5-column YOLO bounding-box labels (``<class_id> <cx> <cy> <w> <h>``)
around all visible instrument keypoints with a configurable safety padding
(default: ``40 px`` as used in the HMSR paper), splits training frames into
``train`` / ``val``, optionally prepares ``test``, and writes ``data.yaml``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import random
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from tqdm import tqdm

from data_prep import DEFAULT_IMAGE_H, DEFAULT_IMAGE_W, load_surgpose_pkl

logger = logging.getLogger(__name__)

DEFAULT_PADDING_PX = 40.0
DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 42


def compute_padded_bbox_xyxy(
    keypoints: np.ndarray,
    padding_px: float,
    img_w: int,
    img_h: int,
) -> tuple[float, float, float, float] | None:
    """Compute a clipped ``(x1, y1, x2, y2)`` bounding box around visible keypoints.

    Args:
        keypoints: Array of shape ``(N, 3)`` ``[x, y, visibility]`` or ``(N, 2)``.
        padding_px: Safety margin (in pixels) added to all four sides.
        img_w: Image width in pixels.
        img_h: Image height in pixels.

    Returns:
        ``(x1, y1, x2, y2)`` in pixel coordinates, or ``None`` if no visible points.
    """
    arr = np.asarray(keypoints, dtype=np.float32)
    if arr.ndim != 2 or len(arr) == 0:
        return None

    if arr.shape[1] >= 3:
        valid = arr[arr[:, 2] > 0.0]
    else:
        valid = arr[(arr[:, 0] > 0.0) | (arr[:, 1] > 0.0)]

    if len(valid) == 0:
        return None

    x1 = max(0.0, float(np.min(valid[:, 0])) - padding_px)
    y1 = max(0.0, float(np.min(valid[:, 1])) - padding_px)
    x2 = min(float(img_w), float(np.max(valid[:, 0])) + padding_px)
    y2 = min(float(img_h), float(np.max(valid[:, 1])) + padding_px)

    if x2 <= x1 or y2 <= y1:
        return None

    return (x1, y1, x2, y2)


def format_yolo_bbox_line(
    keypoints: np.ndarray,
    padding_px: float,
    img_w: int,
    img_h: int,
    class_id: int = 0,
) -> str | None:
    """Return normalized 5-column YOLO detection string ``class cx cy bw bh``."""
    bbox = compute_padded_bbox_xyxy(keypoints, padding_px, img_w, img_h)
    if bbox is None:
        return None

    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0

    # Clamp strictly to [0.0, 1.0]
    n_cx = min(1.0, max(0.0, cx / img_w))
    n_cy = min(1.0, max(0.0, cy / img_h))
    n_bw = min(1.0, max(0.0, bw / img_w))
    n_bh = min(1.0, max(0.0, bh / img_h))

    return f"{class_id} {n_cx:.6f} {n_cy:.6f} {n_bw:.6f} {n_bh:.6f}"


def _transfer_image(src: Path, dst: Path, link_mode: str) -> bool:
    """Copy, hardlink, or symlink ``src`` to ``dst`` (skipping if ``dst`` exists)."""
    if dst.exists():
        return True
    if not src.is_file():
        return False

    if link_mode == "symlink":
        os.symlink(src.resolve(), dst)
        return True

    if link_mode == "hardlink":
        try:
            os.link(src, dst)
            return True
        except OSError:
            # Cross-drive fallback on Windows/Linux
            shutil.copy2(src, dst)
            return True

    shutil.copy2(src, dst)
    return True


def _write_split_records(
    records: Sequence[tuple[str, int, dict[str, Any]]],
    img_dir: Path,
    lbl_dir: Path,
    padding_px: float,
    link_mode: str,
    num_workers: int,
    split_label: str,
) -> int:
    """Write ``.txt`` labels and link/copy images for one YOLO split."""
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    transfer_tasks: list[tuple[Path, Path]] = []

    for trial_id, frame_id, data in records:
        src_img = Path(data["image_path"])
        w, h = data.get("dims", (DEFAULT_IMAGE_W, DEFAULT_IMAGE_H))

        line = format_yolo_bbox_line(
            keypoints=data["keypoints"],
            padding_px=padding_px,
            img_w=int(w),
            img_h=int(h),
        )
        if line is None:
            continue

        stem = f"{trial_id}_{frame_id:06d}"
        ext = src_img.suffix if src_img.suffix else ".png"
        dst_img = img_dir / f"{stem}{ext}"
        dst_txt = lbl_dir / f"{stem}.txt"

        dst_txt.write_text(line + "\n", encoding="utf-8")
        transfer_tasks.append((src_img, dst_img))

    def _worker(task: tuple[Path, Path]) -> int:
        return 1 if _transfer_image(task[0], task[1], link_mode) else 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
        copied = list(
            tqdm(
                pool.map(_worker, transfer_tasks),
                total=len(transfer_tasks),
                desc=f"Preparing {split_label}",
                unit="img",
            )
        )

    valid_count = sum(copied)
    missing = len(transfer_tasks) - valid_count
    if missing > 0:
        logger.warning(
            "%s split: %d referenced source images were missing on disk.",
            split_label,
            missing,
        )
    logger.info(
        "%s split ready: %d labeled images in %s",
        split_label,
        valid_count,
        img_dir,
    )
    return valid_count


def prepare_yolo_dataset(
    train_pkl: Path,
    output_dir: Path,
    test_pkl: Path | None = None,
    data_root: Path | None = None,
    padding_px: float = DEFAULT_PADDING_PX,
    val_ratio: float = DEFAULT_VAL_RATIO,
    split_mode: str = "frame",
    seed: int = DEFAULT_SEED,
    link_mode: str = "hardlink",
    num_workers: int = 16,
) -> Path:
    """Build an Ultralytics YOLO detection dataset directory and ``data.yaml``.

    Args:
        train_pkl: Path to ``surgpose_train_clean_final.pkl``.
        output_dir: Root directory where ``images/``, ``labels/``, and ``data.yaml`` are written.
        test_pkl: Optional path to ``surgpose_test_clean_final.pkl`` to also build ``test``.
        data_root: Optional local SurgPose ``Data/`` folder to remap pickle image paths.
        padding_px: Pixel padding around tight keypoint bounds (default: ``40.0``).
        val_ratio: Fraction of training data held out for validation (default: ``0.2``).
        split_mode: ``"frame"`` (random frame split, paper default) or ``"trial"`` (by trial).
        seed: Random seed for reproducible splitting.
        link_mode: ``"hardlink"`` (fast, falls back to copy across drives), ``"symlink"``, or ``"copy"``.
        num_workers: Thread pool workers for file linking/copying.

    Returns:
        Path to the generated ``data.yaml`` file.
    """
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    train_dataset = load_surgpose_pkl(train_pkl, data_root=data_root)
    rng = random.Random(seed)

    train_records: list[tuple[str, int, dict[str, Any]]] = []
    val_records: list[tuple[str, int, dict[str, Any]]] = []

    if split_mode == "trial":
        trial_ids = sorted(train_dataset.keys())
        rng.shuffle(trial_ids)
        n_val_trials = max(1, int(round(len(trial_ids) * val_ratio)))
        val_trial_set = set(trial_ids[:n_val_trials])
        for t_id in sorted(train_dataset.keys()):
            target = val_records if t_id in val_trial_set else train_records
            for f_id in sorted(train_dataset[t_id].keys()):
                target.append((t_id, int(f_id), train_dataset[t_id][f_id]))
    elif split_mode == "frame":
        all_records: list[tuple[str, int, dict[str, Any]]] = []
        for t_id in sorted(train_dataset.keys()):
            for f_id in sorted(train_dataset[t_id].keys()):
                all_records.append((t_id, int(f_id), train_dataset[t_id][f_id]))
        rng.shuffle(all_records)
        n_val = int(len(all_records) * val_ratio)
        val_records = all_records[:n_val]
        train_records = all_records[n_val:]
    else:
        raise ValueError(f"Unknown split_mode={split_mode!r}; expected 'frame' or 'trial'.")

    output_dir = output_dir.resolve()
    _write_split_records(
        records=train_records,
        img_dir=output_dir / "images" / "train",
        lbl_dir=output_dir / "labels" / "train",
        padding_px=padding_px,
        link_mode=link_mode,
        num_workers=num_workers,
        split_label="train",
    )
    _write_split_records(
        records=val_records,
        img_dir=output_dir / "images" / "val",
        lbl_dir=output_dir / "labels" / "val",
        padding_px=padding_px,
        link_mode=link_mode,
        num_workers=num_workers,
        split_label="val",
    )

    yaml_dict: dict[str, Any] = {
        "path": str(output_dir),
        "train": "images/train",
        "val": "images/val",
    }

    if test_pkl is not None:
        test_dataset = load_surgpose_pkl(test_pkl, data_root=data_root)
        test_records = [
            (t_id, int(f_id), test_dataset[t_id][f_id])
            for t_id in sorted(test_dataset.keys())
            for f_id in sorted(test_dataset[t_id].keys())
        ]
        _write_split_records(
            records=test_records,
            img_dir=output_dir / "images" / "test",
            lbl_dir=output_dir / "labels" / "test",
            padding_px=padding_px,
            link_mode=link_mode,
            num_workers=num_workers,
            split_label="test",
        )
        yaml_dict["test"] = "images/test"

    yaml_dict["names"] = {0: "surgical_tool"}

    yaml_path = output_dir / "data.yaml"
    with yaml_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(yaml_dict, fh, sort_keys=False)

    logger.info("Wrote Ultralytics dataset config -> %s", yaml_path)
    return yaml_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare YOLOv8 detection dataset from SurgPose clean pickle files."
    )
    parser.add_argument(
        "--train-pkl",
        type=Path,
        required=True,
        help="Path to surgpose_train_clean_final.pkl.",
    )
    parser.add_argument(
        "--test-pkl",
        type=Path,
        default=None,
        help="Optional path to surgpose_test_clean_final.pkl to also generate test split.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Optional SurgPose Data/ directory to remap image paths inside pickles.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory where YOLO dataset structure and data.yaml will be created.",
    )
    parser.add_argument(
        "--padding-px",
        type=float,
        default=DEFAULT_PADDING_PX,
        help=f"Safety margin in pixels added around keypoints (default: {DEFAULT_PADDING_PX}).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help=f"Validation split ratio (default: {DEFAULT_VAL_RATIO}).",
    )
    parser.add_argument(
        "--split-mode",
        choices=("frame", "trial"),
        default="frame",
        help="Split train/val randomly by frame (paper default) or by trial.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for train/val split (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--link-mode",
        choices=("hardlink", "symlink", "copy"),
        default="hardlink",
        help="How to populate YOLO images/ folders (default: hardlink with copy fallback).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Number of I/O threads for linking/copying images (default: 16).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    prepare_yolo_dataset(
        train_pkl=args.train_pkl,
        output_dir=args.output_dir,
        test_pkl=args.test_pkl,
        data_root=args.data_root,
        padding_px=args.padding_px,
        val_ratio=args.val_ratio,
        split_mode=args.split_mode,
        seed=args.seed,
        link_mode=args.link_mode,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()
