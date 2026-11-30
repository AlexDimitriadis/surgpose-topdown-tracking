"""Batch 3D evaluation across SurgPose test trials.

Evaluates stereo 2D-to-3D surgical tool tracking across Trials ``000020``–``000033``
for ``PSM1`` (Joint 3) and ``PSM3`` (Joint 10), reporting:
    - Tracking Yield (%) out of 1,001 frames per trial (14,014 frames per arm)
    - 3D Euclidean Error: Mean, Median, Standard Deviation, and Max (mm)
    - Axis-specific Mean Absolute Errors: X, Y, and Z (mm)
    - Instantaneous ADD Accuracy @ 1.0 mm, 2.5 mm, and 5.0 mm thresholds (%)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from .geometry import calibrate_trial_spatial_transform, load_stereo_config
from .tracker_3d import (
    RESCUE_MODES,
    SafeguardConfig,
    evaluate_trial_3d,
    extract_trial_predictions,
    load_predictions_json,
)

logger = logging.getLogger(__name__)

# SurgPose bimanual dVRK arms in api_cp_data.yaml and their tracked wrist pitch/yaw joints (1-indexed)
DEFAULT_EVAL_ARMS: tuple[tuple[str, int], ...] = (
    ("PSM1", 3),
    ("PSM3", 10),
)


def _parse_arm_spec(spec: str) -> tuple[str, int]:
    """Parse ``ARM:JID`` (e.g. ``PSM1:3``) or bare ``PSM1`` / ``PSM3``."""
    token = spec.strip()
    if ":" in token:
        arm_str, jid_str = token.split(":", 1)
        return arm_str.strip(), int(jid_str)
    upper = token.upper()
    if upper == "PSM1":
        return "PSM1", 3
    if upper == "PSM3":
        return "PSM3", 10
    raise ValueError(
        f"Invalid arm specification '{spec}'. Use 'PSM1', 'PSM3', or 'ARM_NAME:JOINT_ID'."
    )


def evaluate_dataset_3d(
    data_root: Path,
    left_predictions: list[dict[str, Any]],
    right_predictions: list[dict[str, Any]],
    trials: Sequence[int] = range(20, 34),
    arms: Sequence[tuple[str, int]] = DEFAULT_EVAL_ARMS,
    rescue_modes: Sequence[str] = ("cross_cam_3d",),
    frames_per_trial: int = 1001,
    config: SafeguardConfig | None = None,
    left_gt_coco: dict[str, Any] | None = None,
    right_gt_coco: dict[str, Any] | None = None,
    output_dir: Path | None = None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run batch stereo 3D evaluation across ``trials``, ``arms``, and ``rescue_modes``.

    Returns:
        ``(per_trial_df, global_summary_df)``
    """
    cfg = config or SafeguardConfig()
    trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    # Cache loaded YAML/INI per trial so multi-arm / multi-mode ablations avoid re-reading disk
    trial_cache: dict[int, dict[str, Any]] = {}

    for trial_idx in trials:
        trial_id = f"{trial_idx:06d}"
        trial_folder = data_root / trial_id
        if not trial_folder.is_dir():
            raise FileNotFoundError(f"Trial directory not found: {trial_folder}")

        cam_l, cam_r = load_stereo_config(trial_folder / "StereoCalibrationDVRK.ini")
        with (trial_folder / "api_cp_data.yaml").open("r", encoding="utf-8") as fh:
            gt_pose_data = yaml.safe_load(fh)
        with (trial_folder / "keypoints_left.yaml").open("r", encoding="utf-8") as fh:
            gt_kp_l_data = yaml.safe_load(fh)
        with (trial_folder / "keypoints_right.yaml").open("r", encoding="utf-8") as fh:
            gt_kp_r_data = yaml.safe_load(fh)

        pred_left_trial = extract_trial_predictions(
            left_predictions,
            target_trial=trial_idx,
            frames_per_trial=frames_per_trial,
            gt_coco=left_gt_coco,
        )
        pred_right_trial = extract_trial_predictions(
            right_predictions,
            target_trial=trial_idx,
            frames_per_trial=frames_per_trial,
            gt_coco=right_gt_coco,
        )

        trial_cache[trial_idx] = {
            "trial_id": trial_id,
            "cam_l": cam_l,
            "cam_r": cam_r,
            "gt_pose": gt_pose_data,
            "gt_kp_l": gt_kp_l_data,
            "gt_kp_r": gt_kp_r_data,
            "pred_l": pred_left_trial,
            "pred_r": pred_right_trial,
        }

    for target_arm, target_joint in arms:
        # Calibrate camera-to-robot rigid transform once per (trial, arm)
        transforms: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for trial_idx in trials:
            bundle = trial_cache[trial_idx]
            transforms[trial_idx] = calibrate_trial_spatial_transform(
                kp_gt_l=bundle["gt_kp_l"],
                kp_gt_r=bundle["gt_kp_r"],
                gt_pose=bundle["gt_pose"],
                cam_params_l=bundle["cam_l"],
                cam_params_r=bundle["cam_r"],
                jid=target_joint,
                arm_name=target_arm,
            )

        for mode in rescue_modes:
            global_errors_3d: list[float] = []
            global_errors_x: list[float] = []
            global_errors_y: list[float] = []
            global_errors_z: list[float] = []
            total_frames_tracked = 0
            total_frames_possible = len(trials) * frames_per_trial
            total_rescues = 0

            add_count_1mm = 0
            add_count_2_5mm = 0
            add_count_5mm = 0

            if verbose:
                print(f"\nRUNNING MODE: '{mode.upper()}' | {target_arm} (Joint {target_joint})")
                print("-" * 115)
                print(
                    f"{'TRIAL ID':<10} | {'TRACKED':<8} | {'YIELD %':<8} | "
                    f"{'3D MEAN':<8} | {'3D MEDIAN':<10} | {'X MEAN':<8} | "
                    f"{'Y MEAN':<8} | {'Z MEAN':<8}"
                )
                print("-" * 115)

            for trial_idx in trials:
                bundle = trial_cache[trial_idx]
                trial_id = bundle["trial_id"]
                trial_R, trial_t = transforms[trial_idx]

                eval_res = evaluate_trial_3d(
                    pred_l_src=bundle["pred_l"],
                    pred_r_src=bundle["pred_r"],
                    kp_gt_l=bundle["gt_kp_l"],
                    kp_gt_r=bundle["gt_kp_r"],
                    gt_pose=bundle["gt_pose"],
                    cam_params_l=bundle["cam_l"],
                    cam_params_r=bundle["cam_r"],
                    trial_R=trial_R,
                    trial_t=trial_t,
                    jid=target_joint,
                    arm_name=target_arm,
                    rescue_mode=mode,
                    frames_per_trial=frames_per_trial,
                    config=cfg,
                )

                err_3d = np.asarray(eval_res["errors_3d"], dtype=np.float64)
                err_x = np.asarray(eval_res["errors_x"], dtype=np.float64)
                err_y = np.asarray(eval_res["errors_y"], dtype=np.float64)
                err_z = np.asarray(eval_res["errors_z"], dtype=np.float64)
                tracked_count = int(err_3d.size)
                rescues = int(eval_res["diagnostics"]["rescues_performed"])
                total_rescues += rescues

                if tracked_count == 0:
                    if verbose:
                        print(
                            f"{trial_id:<10} | {'0':<8} | {'0.0%':<8} | {'N/A':<8} | "
                            f"{'N/A':<10} | {'N/A':<8} | {'N/A':<8} | {'N/A':<8}"
                        )
                    trial_rows.append(
                        {
                            "Arm": target_arm,
                            "Joint": target_joint,
                            "Rescue_Mode": mode,
                            "Trial": trial_id,
                            "Tracked_Frames": 0,
                            "Yield_Pct": 0.0,
                            "Mean_3D_mm": np.nan,
                            "Median_3D_mm": np.nan,
                            "Std_3D_mm": np.nan,
                            "Mean_X_mm": np.nan,
                            "Mean_Y_mm": np.nan,
                            "Mean_Z_mm": np.nan,
                            "ADD_1.0mm_Pct": 0.0,
                            "ADD_2.5mm_Pct": 0.0,
                            "ADD_5.0mm_Pct": 0.0,
                            "Rescues_Performed": rescues,
                        }
                    )
                    continue

                t_add_1 = int(np.sum(err_3d < 1.0))
                t_add_2_5 = int(np.sum(err_3d < 2.5))
                t_add_5 = int(np.sum(err_3d < 5.0))
                add_count_1mm += t_add_1
                add_count_2_5mm += t_add_2_5
                add_count_5mm += t_add_5

                mean_3d = float(np.mean(err_3d))
                med_3d = float(np.median(err_3d))
                std_3d = float(np.std(err_3d))
                mean_x = float(np.mean(err_x))
                mean_y = float(np.mean(err_y))
                mean_z = float(np.mean(err_z))
                yield_pct = (tracked_count / frames_per_trial) * 100.0

                global_errors_3d.extend(err_3d.tolist())
                global_errors_x.extend(err_x.tolist())
                global_errors_y.extend(err_y.tolist())
                global_errors_z.extend(err_z.tolist())
                total_frames_tracked += tracked_count

                if verbose:
                    print(
                        f"{trial_id:<10} | {tracked_count:<8} | {yield_pct:<7.1f}% | "
                        f"{mean_3d:<8.2f} | {med_3d:<10.2f} | {mean_x:<8.2f} | "
                        f"{mean_y:<8.2f} | {mean_z:<8.2f}"
                    )

                trial_rows.append(
                    {
                        "Arm": target_arm,
                        "Joint": target_joint,
                        "Rescue_Mode": mode,
                        "Trial": trial_id,
                        "Tracked_Frames": tracked_count,
                        "Yield_Pct": round(yield_pct, 4),
                        "Mean_3D_mm": round(mean_3d, 4),
                        "Median_3D_mm": round(med_3d, 4),
                        "Std_3D_mm": round(std_3d, 4),
                        "Mean_X_mm": round(mean_x, 4),
                        "Mean_Y_mm": round(mean_y, 4),
                        "Mean_Z_mm": round(mean_z, 4),
                        "ADD_1.0mm_Pct": round((t_add_1 / frames_per_trial) * 100.0, 4),
                        "ADD_2.5mm_Pct": round((t_add_2_5 / frames_per_trial) * 100.0, 4),
                        "ADD_5.0mm_Pct": round((t_add_5 / frames_per_trial) * 100.0, 4),
                        "Rescues_Performed": rescues,
                    }
                )

            global_yield = (total_frames_tracked / total_frames_possible) * 100.0
            add_1mm_pct = (add_count_1mm / total_frames_possible) * 100.0
            add_2_5mm_pct = (add_count_2_5mm / total_frames_possible) * 100.0
            add_5mm_pct = (add_count_5mm / total_frames_possible) * 100.0

            if global_errors_3d:
                g_err = np.asarray(global_errors_3d, dtype=np.float64)
                g_mean = float(np.mean(g_err))
                g_med = float(np.median(g_err))
                g_std = float(np.std(g_err))
                g_max = float(np.max(g_err))
                gx = float(np.mean(global_errors_x))
                gy = float(np.mean(global_errors_y))
                gz = float(np.mean(global_errors_z))
            else:
                g_mean = g_med = g_std = g_max = gx = gy = gz = float("nan")

            if verbose:
                print("-" * 115)
                print(f"\n{'=' * 32} GLOBAL REPORT: {target_arm} ({mode}) {'=' * 32}")
                print(f"Total Trials Processed : {len(trials)}")
                print(
                    f"Total Frames Tracked   : {total_frames_tracked} / "
                    f"{total_frames_possible} ({global_yield:.2f}% Yield)"
                )
                print("-" * 90)
                print(f"ADD @ 1.0mm Accuracy   : {add_1mm_pct:.2f}%  ({add_count_1mm} frames)")
                print(f"ADD @ 2.5mm Accuracy   : {add_2_5mm_pct:.2f}%  ({add_count_2_5mm} frames)")
                print(f"ADD @ 5.0mm Accuracy   : {add_5mm_pct:.2f}%  ({add_count_5mm} frames)")
                print("-" * 90)
                if global_errors_3d:
                    print(f"Global Mean 3D Error   : {g_mean:.2f} mm")
                    print(f"Global Median 3D Error : {g_med:.2f} mm")
                    print(f"Global Std Deviation   : {g_std:.2f} mm")
                    print(f"Global Mean X Error    : {gx:.2f} mm")
                    print(f"Global Mean Y Error    : {gy:.2f} mm")
                    print(f"Global Mean Z Error    : {gz:.2f} mm")
                    print(f"Max 3D Error Recorded  : {g_max:.2f} mm")
                print("=" * 90)

            summary_rows.append(
                {
                    "Arm": target_arm,
                    "Joint": target_joint,
                    "Rescue_Mode": mode,
                    "Trials": len(trials),
                    "Tracked_Frames": total_frames_tracked,
                    "Possible_Frames": total_frames_possible,
                    "Yield_Pct": round(global_yield, 4),
                    "ADD_1.0mm_Pct": round(add_1mm_pct, 4),
                    "ADD_2.5mm_Pct": round(add_2_5mm_pct, 4),
                    "ADD_5.0mm_Pct": round(add_5mm_pct, 4),
                    "Mean_3D_mm": round(g_mean, 4),
                    "Median_3D_mm": round(g_med, 4),
                    "Std_3D_mm": round(g_std, 4),
                    "Mean_X_mm": round(gx, 4),
                    "Mean_Y_mm": round(gy, 4),
                    "Mean_Z_mm": round(gz, 4),
                    "Max_3D_mm": round(g_max, 4),
                    "Total_Rescues": total_rescues,
                }
            )

    per_trial_df = pd.DataFrame(trial_rows)
    global_summary_df = pd.DataFrame(summary_rows)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        trial_csv = output_dir / "per_trial_3d_metrics.csv"
        summary_csv = output_dir / "global_3d_summary.csv"
        per_trial_df.to_csv(trial_csv, index=False)
        global_summary_df.to_csv(summary_csv, index=False)
        logger.info("Saved per-trial 3D metrics -> %s", trial_csv)
        logger.info("Saved global 3D summary   -> %s", summary_csv)

    return per_trial_df, global_summary_df


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate stereo 2D-to-3D surgical tool pose reconstruction on SurgPose."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to SurgPose Data directory containing trial folders 000020..000033.",
    )
    parser.add_argument(
        "--left-pred-json",
        type=Path,
        required=True,
        help="Stage 3 smoothed COCO keypoint predictions JSON for the left camera.",
    )
    parser.add_argument(
        "--right-pred-json",
        type=Path,
        required=True,
        help="Stage 3 smoothed COCO keypoint predictions JSON for the right camera.",
    )
    parser.add_argument(
        "--left-gt-coco",
        type=Path,
        default=None,
        help="Optional left-camera COCO test JSON for explicit image_id-to-trial mapping.",
    )
    parser.add_argument(
        "--right-gt-coco",
        type=Path,
        default=None,
        help="Optional right-camera COCO test JSON for explicit image_id-to-trial mapping.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/evaluation_3d"),
        help="Directory to write per-trial and global 3D evaluation CSVs.",
    )
    parser.add_argument(
        "--rescue-modes",
        nargs="+",
        choices=RESCUE_MODES,
        default=["cross_cam_3d"],
        help="One or more rescue modes to evaluate (default: cross_cam_3d).",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["PSM1:3", "PSM3:10"],
        help="Robotic arms and 1-indexed joint IDs to evaluate (default: PSM1:3 PSM3:10).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        nargs="+",
        default=list(range(20, 34)),
        help="Test trial indices to evaluate (default: 20..33).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.75,
        help="Minimum SimCC keypoint confidence before triggering rescue (default: 0.75).",
    )
    parser.add_argument(
        "--jump-threshold",
        type=float,
        default=50.0,
        help="Max allowed 2D frame-to-frame jump in pixels (default: 50.0).",
    )
    parser.add_argument(
        "--min-disparity",
        type=float,
        default=2.0,
        help="Minimum stereo disparity in pixels (default: 2.0).",
    )
    parser.add_argument(
        "--freeze-budget",
        type=int,
        default=25,
        help="Max consecutive symmetric-failure momentum frames (default: 25).",
    )
    parser.add_argument(
        "--disable-gt-outlier-guard",
        action="store_true",
        help="Disable the 1300 mm ground-truth outlier guard during evaluation.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    left_preds = load_predictions_json(args.left_pred_json)
    right_preds = load_predictions_json(args.right_pred_json)

    left_coco = None
    if args.left_gt_coco is not None:
        with args.left_gt_coco.open("r", encoding="utf-8") as fh:
            left_coco = json.load(fh)

    right_coco = None
    if args.right_gt_coco is not None:
        with args.right_gt_coco.open("r", encoding="utf-8") as fh:
            right_coco = json.load(fh)

    arms = [_parse_arm_spec(spec) for spec in args.arms]
    cfg = SafeguardConfig(
        jump_threshold_px=args.jump_threshold,
        min_disparity_px=args.min_disparity,
        min_confidence=args.min_confidence,
        freeze_budget=args.freeze_budget,
        use_gt_outlier_guard=not args.disable_gt_outlier_guard,
    )

    evaluate_dataset_3d(
        data_root=args.data_root,
        left_predictions=left_preds,
        right_predictions=right_preds,
        trials=args.trials,
        arms=arms,
        rescue_modes=args.rescue_modes,
        config=cfg,
        left_gt_coco=left_coco,
        right_gt_coco=right_coco,
        output_dir=args.output_dir,
        verbose=True,
    )


if __name__ == "__main__":
    main()
