"""Quantitative evaluation for the HMSR 2D Surgical Tool Pose Estimation pipeline.

Computes:
    1. Table II — COCO OKS Average Precision (AP_50-95, sigma=0.05) overall,
       per test trial (PSM1 left / PSM2 right), and aggregated across the six
       SurgPose instrument types (LND, MND, M.For, Sci, For, Pro) for both
       Raw and Stage 3 Smoothed predictions.
    2. Table III — Aggregate Kinematic Jitter Metrics (frame-to-frame acceleration
       in px/f^2, velocity in px/f, and cumulative path length in px, reported as
       Mean +/- SD across test trials) for PSM1 and PSM2 across Raw, Smooth, and GT.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from filtering import AdaptivePoseOneEuroFilter, smooth_coco_predictions
from filtering.one_euro import _group_image_ids_by_trial

logger = logging.getLogger(__name__)

LEFT_TOOL_INDICES: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)     # PSM1
RIGHT_TOOL_INDICES: tuple[int, ...] = (7, 8, 9, 10, 11, 12, 13)  # PSM2 / PSM3

# Heterogeneous left/right instrument pairings across SurgPose test trials 20..33
SURGPOSE_TEST_TRIAL_TOOLS: dict[int, dict[str, str]] = {
    20: {"left": "M.For", "right": "LND"},
    21: {"left": "LND", "right": "For"},
    22: {"left": "LND", "right": "For"},
    23: {"left": "LND", "right": "Sci"},
    24: {"left": "LND", "right": "Sci"},
    25: {"left": "M.For", "right": "LND"},
    26: {"left": "M.For", "right": "LND"},
    27: {"left": "For", "right": "MND"},
    28: {"left": "Pro", "right": "Pro"},
    29: {"left": "Pro", "right": "Pro"},
    30: {"left": "LND", "right": "LND"},
    31: {"left": "LND", "right": "LND"},
    32: {"left": "LND", "right": "LND"},
    33: {"left": "LND", "right": "LND"},
}

PAPER_TOOL_ORDER: tuple[str, ...] = ("LND", "MND", "M.For", "Sci", "For", "Pro")


def _build_in_memory_coco(coco_dict: dict[str, Any]) -> COCO:
    """Create an indexed ``pycocotools.coco.COCO`` instance without temp files."""
    dataset = copy.deepcopy(coco_dict)
    dataset.setdefault("info", {"description": "SurgPose 2D Evaluation"})
    dataset.setdefault("licenses", [])

    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dataset
        coco.createIndex()
    return coco


def compute_coco_oks_ap(
    gt_coco_dict: dict[str, Any],
    predictions: list[dict[str, Any]],
    indices_to_keep: Sequence[int] | None = None,
    oks_sigma: float = 0.05,
    num_keypoints: int = 14,
) -> float:
    """Compute COCO keypoint ``AP_{50-95}`` with optional manipulator keypoint masking."""
    if not predictions or not gt_coco_dict.get("annotations"):
        return 0.0

    gt_copy = copy.deepcopy(gt_coco_dict)
    if indices_to_keep is not None:
        keep_set = set(indices_to_keep)
        for ann in gt_copy["annotations"]:
            kp = ann["keypoints"]
            masked_kp: list[float] = []
            vis_count = 0
            for i in range(num_keypoints):
                if i in keep_set:
                    chunk = kp[i * 3 : i * 3 + 3]
                    masked_kp.extend(chunk)
                    if chunk[2] > 0:
                        vis_count += 1
                else:
                    masked_kp.extend([0.0, 0.0, 0.0])
            ann["keypoints"] = masked_kp
            ann["num_keypoints"] = vis_count

    valid_img_ids = {int(img["id"]) for img in gt_copy["images"]}
    filtered_preds = [
        copy.deepcopy(p) for p in predictions if int(p["image_id"]) in valid_img_ids
    ]
    if not filtered_preds:
        return 0.0

    # Ensure each prediction carries an instance 'score' required by COCOeval
    for p in filtered_preds:
        if "score" not in p:
            kp_arr = np.asarray(p["keypoints"], dtype=np.float32).reshape(num_keypoints, 3)
            p["score"] = float(np.mean(kp_arr[:, 2]))
        p.setdefault("category_id", 1)

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = _build_in_memory_coco(gt_copy)
        coco_dt = coco_gt.loadRes(filtered_preds)
        coco_eval = COCOeval(coco_gt, coco_dt, "keypoints")
        coco_eval.params.kpt_oks_sigmas = np.full(num_keypoints, float(oks_sigma))
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

    return float(coco_eval.stats[0])


def _parse_trial_int(trial_key: str, fallback_idx: int, start_trial: int = 20) -> int:
    digits = "".join(ch for ch in trial_key if ch.isdigit())
    if digits:
        return int(digits)
    return start_trial + fallback_idx


def evaluate_per_trial_and_tool_ap(
    gt_coco: dict[str, Any],
    predictions: list[dict[str, Any]],
    oks_sigma: float = 0.05,
    trial_tool_map: dict[int, dict[str, str]] = SURGPOSE_TEST_TRIAL_TOOLS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate per-trial Left/Right/Total AP and aggregate per-instrument Table II AP.

    Returns:
        ``(per_trial_df, per_tool_df)``
    """
    trial_groups = _group_image_ids_by_trial(gt_coco)
    imgs_by_id = {int(img["id"]): img for img in gt_coco["images"]}

    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in gt_coco["annotations"]:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    trial_rows: list[dict[str, Any]] = []
    tool_records: list[dict[str, Any]] = []

    for idx, (trial_key, img_ids) in enumerate(trial_groups.items()):
        trial_num = _parse_trial_int(trial_key, idx)
        subset_coco = {
            "images": [imgs_by_id[i] for i in img_ids if i in imgs_by_id],
            "annotations": [a for i in img_ids for a in anns_by_img.get(i, [])],
            "categories": gt_coco["categories"],
        }

        ap_total = compute_coco_oks_ap(subset_coco, predictions, indices_to_keep=None, oks_sigma=oks_sigma)
        ap_left = compute_coco_oks_ap(subset_coco, predictions, indices_to_keep=LEFT_TOOL_INDICES, oks_sigma=oks_sigma)
        ap_right = compute_coco_oks_ap(subset_coco, predictions, indices_to_keep=RIGHT_TOOL_INDICES, oks_sigma=oks_sigma)

        tools = trial_tool_map.get(trial_num, {"left": "Unknown", "right": "Unknown"})
        trial_rows.append(
            {
                "trial_id": trial_num,
                "trial_name": f"{trial_num:06d}",
                "left_tool": tools["left"],
                "right_tool": tools["right"],
                "AP_total": ap_total,
                "AP_left": ap_left,
                "AP_right": ap_right,
                "num_frames": len(img_ids),
            }
        )
        if trial_num in trial_tool_map:
            tool_records.append({"tool": tools["left"], "AP": ap_left})
            tool_records.append({"tool": tools["right"], "AP": ap_right})

    per_trial_df = pd.DataFrame(trial_rows)

    # Aggregate Table II per-instrument AP (in percentage 0..100 and decimal 0..1)
    overall_ap = float(per_trial_df["AP_total"].mean()) if not per_trial_df.empty else 0.0
    tool_df_raw = pd.DataFrame(tool_records)

    summary_rows: list[dict[str, Any]] = [{"instrument": "Ovr", "AP": overall_ap, "AP_pct": overall_ap * 100.0}]
    if not tool_df_raw.empty:
        grouped = tool_df_raw.groupby("tool")["AP"].mean().to_dict()
        for tool_name in PAPER_TOOL_ORDER:
            if tool_name in grouped:
                val = float(grouped[tool_name])
                summary_rows.append({"instrument": tool_name, "AP": val, "AP_pct": val * 100.0})

    per_tool_df = pd.DataFrame(summary_rows)
    return per_trial_df, per_tool_df


def _compute_manipulator_kinematics_for_trial(
    coords: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Compute mean acceleration (px/f^2), velocity (px/f), and path length (px) for one arm.

    Args:
        coords: ``(T, K_arm, 2)`` pixel coordinates for one manipulator across one trial.
        valid_mask: ``(T, K_arm)`` boolean visibility mask (from GT visibility > 0).

    Returns:
        ``(mean_accel, mean_vel, mean_path)`` for the manipulator in this trial.
    """
    # Frame-to-frame velocity vectors: p[t+1] - p[t], shape (T-1, K_arm, 2)
    vel_vec = np.diff(coords, axis=0)
    speed = np.linalg.norm(vel_vec, axis=-1)  # (T-1, K_arm)
    valid_pairs = valid_mask[:-1] & valid_mask[1:]

    # Frame-to-frame acceleration vectors: v[t+1] - v[t], shape (T-2, K_arm, 2)
    acc_vec = np.diff(vel_vec, axis=0)
    accel = np.linalg.norm(acc_vec, axis=-1)  # (T-2, K_arm)
    valid_triplets = valid_pairs[:-1] & valid_pairs[1:]

    mean_vel = float(np.mean(speed[valid_pairs])) if np.any(valid_pairs) else 0.0
    mean_accel = float(np.mean(accel[valid_triplets])) if np.any(valid_triplets) else 0.0

    # Cumulative path per keypoint over valid steps, averaged over the manipulator's keypoints
    masked_speed = np.where(valid_pairs, speed, 0.0)
    per_kp_path = np.sum(masked_speed, axis=0)
    active_kps = np.any(valid_pairs, axis=0)
    mean_path = float(np.mean(per_kp_path[active_kps])) if np.any(active_kps) else 0.0

    return mean_accel, mean_vel, mean_path


def compute_kinematic_jitter_table(
    gt_coco: dict[str, Any],
    raw_predictions: list[dict[str, Any]],
    smooth_predictions: list[dict[str, Any]],
    num_keypoints: int = 14,
) -> pd.DataFrame:
    """Compute Table III Aggregate Jitter Metrics (Mean & SD across test trials).

    Evaluates acceleration (``px/f^2``), velocity (``px/f``), and path length (``px``)
    for ``PSM1`` (keypoints 0..6) and ``PSM2`` (keypoints 7..13) across ``Raw``,
    ``Smooth``, and ``GT``.
    """
    trial_groups = _group_image_ids_by_trial(gt_coco)
    gt_by_img = {int(ann["image_id"]): ann for ann in gt_coco["annotations"]}
    raw_by_img = {int(p["image_id"]): p for p in raw_predictions}
    smooth_by_img = {int(p["image_id"]): p for p in smooth_predictions}

    manipulators = {
        "PSM1": list(LEFT_TOOL_INDICES),
        "PSM2": list(RIGHT_TOOL_INDICES),
    }

    # metrics_store[arm][source][metric_name] -> list of per-trial values
    metrics_store: dict[str, dict[str, dict[str, list[float]]]] = {
        arm: {
            src: {"Accel. (px/f^2)": [], "Vel. (px/f)": [], "Path (px)": []}
            for src in ("Raw", "Smooth", "GT")
        }
        for arm in manipulators
    }

    for _, img_ids in trial_groups.items():
        valid_ids = [
            i for i in img_ids if i in gt_by_img and i in raw_by_img and i in smooth_by_img
        ]
        if len(valid_ids) < 3:
            continue

        gt_seq = np.stack(
            [np.asarray(gt_by_img[i]["keypoints"], dtype=np.float64).reshape(num_keypoints, 3) for i in valid_ids],
            axis=0,
        )
        raw_seq = np.stack(
            [np.asarray(raw_by_img[i]["keypoints"], dtype=np.float64).reshape(num_keypoints, 3) for i in valid_ids],
            axis=0,
        )
        smooth_seq = np.stack(
            [np.asarray(smooth_by_img[i]["keypoints"], dtype=np.float64).reshape(num_keypoints, 3) for i in valid_ids],
            axis=0,
        )

        gt_vis = gt_seq[:, :, 2] > 0.0

        for arm_name, kp_indices in manipulators.items():
            arm_vis = gt_vis[:, kp_indices]
            if not np.any(arm_vis):
                continue

            for src_name, seq in (("Raw", raw_seq), ("Smooth", smooth_seq), ("GT", gt_seq)):
                acc, vel, path = _compute_manipulator_kinematics_for_trial(
                    coords=seq[:, kp_indices, :2],
                    valid_mask=arm_vis,
                )
                metrics_store[arm_name][src_name]["Accel. (px/f^2)"].append(acc)
                metrics_store[arm_name][src_name]["Vel. (px/f)"].append(vel)
                metrics_store[arm_name][src_name]["Path (px)"].append(path)

    rows: list[dict[str, Any]] = []
    for arm_name in ("PSM1", "PSM2"):
        for metric_label in ("Accel. (px/f^2)", "Vel. (px/f)", "Path (px)"):
            row: dict[str, Any] = {"Tool": arm_name, "Metric": metric_label}
            fmt = ".0f" if metric_label == "Path (px)" else ".2f"
            for src_name in ("Raw", "Smooth", "GT"):
                vals = np.asarray(metrics_store[arm_name][src_name][metric_label], dtype=np.float64)
                mean_val = float(np.mean(vals)) if len(vals) else 0.0
                sd_val = float(np.std(vals)) if len(vals) else 0.0
                row[f"{src_name}_mean"] = mean_val
                row[f"{src_name}_sd"] = sd_val
                row[src_name] = f"{mean_val:{fmt}} +/- {sd_val:{fmt}}"
            rows.append(row)

    return pd.DataFrame(rows)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OKS AP_50-95 (Table II) and Kinematic Jitter (Table III)."
    )
    parser.add_argument(
        "--gt-json",
        type=Path,
        required=True,
        help="Path to surgical_test_yolo.json (or surgical_test.json).",
    )
    parser.add_argument(
        "--raw-pred-json",
        type=Path,
        required=True,
        help="Path to raw RTMPose COCO predictions JSON.",
    )
    parser.add_argument(
        "--smooth-pred-json",
        type=Path,
        default=None,
        help="Optional path to smoothed predictions JSON; if omitted, Stage 3 smoothing runs automatically.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation"),
        help="Directory where CSV evaluation tables will be saved.",
    )
    parser.add_argument("--oks-sigma", type=float, default=0.05, help="Per-keypoint OKS sigma (default: 0.05).")
    parser.add_argument(
        "--filter-mode",
        choices=("zones", "quadratic", "linear", "static"),
        default="zones",
        help="Stage 3 filter mode if --smooth-pred-json is not provided (default: zones).",
    )
    parser.add_argument("--freq", type=float, default=30.0, help="Video FPS (default: 30.0).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    with args.gt_json.open("r", encoding="utf-8") as fh:
        gt_coco = json.load(fh)
    with args.raw_pred_json.open("r", encoding="utf-8") as fh:
        raw_preds = json.load(fh)

    if args.smooth_pred_json is not None:
        with args.smooth_pred_json.open("r", encoding="utf-8") as fh:
            smooth_preds = json.load(fh)
    else:
        pose_filter = AdaptivePoseOneEuroFilter(freq=args.freq, mode=args.filter_mode)
        smooth_preds = smooth_coco_predictions(raw_preds, gt_coco, pose_filter=pose_filter)

    logger.info("Evaluating Raw Stage 2 predictions...")
    raw_trials_df, raw_tools_df = evaluate_per_trial_and_tool_ap(
        gt_coco, raw_preds, oks_sigma=args.oks_sigma
    )

    logger.info("Evaluating Stage 3 Smoothed predictions...")
    smooth_trials_df, smooth_tools_df = evaluate_per_trial_and_tool_ap(
        gt_coco, smooth_preds, oks_sigma=args.oks_sigma
    )

    merged_trials = raw_trials_df.merge(
        smooth_trials_df[["trial_id", "AP_total", "AP_left", "AP_right"]],
        on="trial_id",
        suffixes=("_raw", "_smooth"),
    )
    merged_tools = raw_tools_df.merge(
        smooth_tools_df,
        on="instrument",
        suffixes=("_raw", "_smooth"),
    )

    jitter_df = compute_kinematic_jitter_table(gt_coco, raw_preds, smooth_preds)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_trials.to_csv(args.output_dir / "per_trial_ap.csv", index=False)
    merged_tools.to_csv(args.output_dir / "per_tool_ap_table2.csv", index=False)
    jitter_df.to_csv(args.output_dir / "kinematic_jitter_table3.csv", index=False)

    print("\n=== TABLE II: AP_50-95 (%) per Instrument (Raw vs. Smooth) ===")
    display_tools = merged_tools[["instrument", "AP_pct_raw", "AP_pct_smooth"]].copy()
    display_tools["AP_pct_raw"] = display_tools["AP_pct_raw"].map(lambda v: f"{v:.1f}")
    display_tools["AP_pct_smooth"] = display_tools["AP_pct_smooth"].map(lambda v: f"{v:.1f}")
    print(display_tools.to_string(index=False))

    print("\n=== TABLE III: Aggregate Jitter Metrics (Mean +/- SD) ===")
    print(jitter_df[["Tool", "Metric", "Raw", "Smooth", "GT"]].to_string(index=False))
    logger.info("Saved evaluation CSV tables in %s", args.output_dir)


if __name__ == "__main__":
    main()
