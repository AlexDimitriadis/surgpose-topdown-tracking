"""Diagnostic 2D/3D rescue dashboards and true-scale 3D trajectory plots (CRAS 2026)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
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


def plot_trial_dashboard(
    results: dict[str, Any],
    trial_label: str,
    output_path: Path | None = None,
    show: bool = False,
) -> Path | None:
    """Plot the 8-panel 2D/3D rescue diagnostic dashboard for a single trial.

    Compares Ground Truth vs. Raw Stage 3 predictions vs. Cross-Camera Rescued
    coordinates across both cameras, alongside 3D Euclidean error and Robot X/Y/Z
    trajectories, shading rescued frames in green.
    """
    frames = results["frames_plotted"]
    if not frames:
        logger.warning("No frames passed safeguards for %s; skipping dashboard.", trial_label)
        return None

    rc_overrides = {
        "font.size": 16,
        "axes.labelsize": 18,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 14,
        "legend.frameon": True,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "gray",
    }

    with plt.rc_context(rc_overrides):
        fig, axs = plt.subplots(8, 1, figsize=(18, 28), sharex=True)
        fig.suptitle(
            f"Evaluation Dashboard: Trial {trial_label}",
            fontsize=28,
            y=1.01,
            fontweight="bold",
        )

        raw_kwargs = {
            "color": "red",
            "linestyle": ":",
            "linewidth": 2.2,
            "alpha": 0.7,
            "label": "Raw 2D (Pre-Rescue)",
        }
        gt_kwargs = {"color": "black", "linewidth": 2.5}
        pr_kwargs = {"linestyle": "--", "linewidth": 3.2}

        # 2D pixel traces (Left X/Y, Right X/Y)
        axs[0].plot(frames, results["px_l"]["gt"][0], **gt_kwargs, label="GT L-X")
        if "raw" in results["px_l"]:
            axs[0].plot(frames, results["px_l"]["raw"][0], **raw_kwargs)
        axs[0].plot(
            frames, results["px_l"]["pr"][0], color="orange", label="Rescued L-X", **pr_kwargs
        )
        axs[0].set_title("Left Camera: Pixel X", fontweight="bold")
        axs[0].legend(loc="upper right")

        axs[1].plot(frames, results["px_l"]["gt"][1], **gt_kwargs, label="GT L-Y")
        if "raw" in results["px_l"]:
            axs[1].plot(frames, results["px_l"]["raw"][1], **raw_kwargs)
        axs[1].plot(
            frames, results["px_l"]["pr"][1], color="purple", label="Rescued L-Y", **pr_kwargs
        )
        axs[1].set_title("Left Camera: Pixel Y", fontweight="bold")
        axs[1].legend(loc="upper right")

        axs[2].plot(frames, results["px_r"]["gt"][0], **gt_kwargs, label="GT R-X")
        if "raw" in results["px_r"]:
            axs[2].plot(frames, results["px_r"]["raw"][0], **raw_kwargs)
        axs[2].plot(
            frames, results["px_r"]["pr"][0], color="cyan", label="Rescued R-X", **pr_kwargs
        )
        axs[2].set_title("Right Camera: Pixel X", fontweight="bold")
        axs[2].legend(loc="upper right")

        axs[3].plot(frames, results["px_r"]["gt"][1], **gt_kwargs, label="GT R-Y")
        if "raw" in results["px_r"]:
            axs[3].plot(frames, results["px_r"]["raw"][1], **raw_kwargs)
        axs[3].plot(
            frames, results["px_r"]["pr"][1], color="magenta", label="Rescued R-Y", **pr_kwargs
        )
        axs[3].set_title("Right Camera: Pixel Y", fontweight="bold")
        axs[3].legend(loc="upper right")

        # 3D Euclidean error
        axs[4].plot(frames, results["errors_3d"], color="red", linewidth=2.5)
        axs[4].axhline(
            y=float(np.mean(results["errors_3d"])),
            color="darkred",
            linestyle=":",
            linewidth=2.5,
            label="Mean Error",
        )
        axs[4].set_title("3D Euclidean Error (mm)", fontweight="bold")
        axs[4].legend(loc="upper right")

        # Robot 3D axes (X, Y, Z in mm)
        axes_names = ("X", "Y", "Z")
        axis_colors = ("forestgreen", "royalblue", "darkorange")
        for i in range(3):
            idx = i + 5
            axs[idx].plot(
                frames, results["gt_3d_axes"][i], **gt_kwargs, label=f"Robot GT {axes_names[i]}"
            )
            axs[idx].plot(
                frames,
                results["pr_3d_axes"][i],
                color=axis_colors[i],
                label=f"Predicted {axes_names[i]}",
                **pr_kwargs,
            )
            axs[idx].set_title(f"Robot Space: {axes_names[i]}-Axis (mm)", fontweight="bold")
            axs[idx].legend(loc="upper right")

        axs[-1].set_xlabel("Frame Index", fontweight="bold", labelpad=12)

        # Highlight frames where cross-camera rescue modified either camera's coordinates
        if "raw" in results["px_r"] and "raw" in results["px_l"]:
            raw_lx = np.asarray(results["px_l"]["raw"][0])
            pr_lx = np.asarray(results["px_l"]["pr"][0])
            raw_rx = np.asarray(results["px_r"]["raw"][0])
            pr_rx = np.asarray(results["px_r"]["pr"][0])
            rescued_mask = (np.abs(raw_lx - pr_lx) > 0.1) | (np.abs(raw_rx - pr_rx) > 0.1)
            for idx in np.where(rescued_mask)[0]:
                f_val = frames[int(idx)]
                for j in range(4):
                    axs[j].axvspan(f_val - 0.5, f_val + 0.5, color="lime", alpha=0.12, lw=0)

        fig.tight_layout(pad=3.0)
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output_path, bbox_inches="tight", dpi=300)
            logger.info("Saved 8-panel trial dashboard -> %s", output_path)
        if show:
            plt.show()
        plt.close(fig)

    return output_path


def plot_3d_trajectory_clean(
    results: dict[str, Any],
    trial_label: str,
    output_path: Path | None = None,
    downsample_rate: int = 5,
    show: bool = False,
) -> Path | None:
    """Plot a true-scale ``1:1:1`` 3D tool trajectory with temporal alpha fading."""
    frames = np.asarray(results["frames_plotted"])
    if frames.size == 0:
        logger.warning("No frames passed safeguards for %s; skipping 3D trajectory.", trial_label)
        return None

    x_pr = np.asarray(results["pr_3d_axes"][0], dtype=np.float64)
    y_pr = np.asarray(results["pr_3d_axes"][1], dtype=np.float64)
    z_pr = np.asarray(results["pr_3d_axes"][2], dtype=np.float64)

    step = max(1, int(downsample_rate))
    idx = np.arange(0, frames.size, step)
    if idx[-1] != frames.size - 1:
        idx = np.append(idx, frames.size - 1)

    x_s, y_s, z_s, f_s = x_pr[idx], y_pr[idx], z_pr[idx], frames[idx]

    fig, ax = plt.subplots(subplot_kw={"projection": "3d"}, figsize=(10, 8))

    num_segments = max(1, len(x_s) - 1)
    for i in range(len(x_s) - 1):
        alpha_val = 0.15 + 0.65 * (i / num_segments)
        ax.plot(
            x_s[i : i + 2],
            y_s[i : i + 2],
            z_s[i : i + 2],
            color="royalblue",
            linewidth=2.0,
            alpha=alpha_val,
            solid_capstyle="round",
        )

    sc = ax.scatter(x_s, y_s, z_s, c=f_s, cmap="viridis", s=6, alpha=0.7, edgecolors="none")
    ax.scatter(
        x_pr[0],
        y_pr[0],
        z_pr[0],
        color="forestgreen",
        s=100,
        marker="^",
        depthshade=False,
        label="Start Frame",
    )
    ax.scatter(
        x_pr[-1],
        y_pr[-1],
        z_pr[-1],
        color="crimson",
        s=100,
        marker="v",
        depthshade=False,
        label="End Frame",
    )

    # Enforce true 1:1:1 physical aspect ratio
    ax.set_box_aspect([1, 1, 1])
    spans = np.array(
        [x_pr.max() - x_pr.min(), y_pr.max() - y_pr.min(), z_pr.max() - z_pr.min()]
    )
    half_range = max(float(spans.max()) / 2.0, 1.0)
    mid_x = 0.5 * float(x_pr.max() + x_pr.min())
    mid_y = 0.5 * float(y_pr.max() + y_pr.min())
    mid_z = 0.5 * float(z_pr.max() + z_pr.min())
    ax.set_xlim(mid_x - half_range, mid_x + half_range)
    ax.set_ylim(mid_y - half_range, mid_y + half_range)
    ax.set_zlim(mid_z - half_range, mid_z + half_range)

    ax.view_init(elev=20, azim=-55)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("w")
    ax.yaxis.pane.set_edgecolor("w")
    ax.zaxis.pane.set_edgecolor("w")

    ax.set_xlabel("Robot X (mm)", labelpad=8)
    ax.set_ylabel("Robot Y (mm)", labelpad=8)
    ax.set_zlabel("Robot Z (mm)", labelpad=8)
    ax.set_title(f"Reconstructed 3D Tool Trajectory (Trial {trial_label})", fontsize=13, pad=10)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.4, pad=0.08)
    cbar.set_label("Timeline (Frame ID)", rotation=270, labelpad=12)
    cbar.ax.tick_params(labelsize=9)

    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=300)
        logger.info("Saved true-scale 3D trajectory plot -> %s", output_path)
    if show:
        plt.show()
    plt.close(fig)

    return output_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 2D/3D rescue diagnostic dashboards and 3D trajectory plots."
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
        help="Stage 3 smoothed COCO predictions JSON for the left camera.",
    )
    parser.add_argument(
        "--right-pred-json",
        type=Path,
        required=True,
        help="Stage 3 smoothed COCO predictions JSON for the right camera.",
    )
    parser.add_argument(
        "--trial",
        type=int,
        default=26,
        help="Test trial index to visualize (20..33, default: 26).",
    )
    parser.add_argument(
        "--arm",
        choices=("PSM1", "PSM3"),
        default="PSM1",
        help="Robotic arm to visualize (default: PSM1).",
    )
    parser.add_argument(
        "--joint",
        type=int,
        default=None,
        help="Optional 1-indexed joint ID override (defaults to 3 for PSM1, 10 for PSM3).",
    )
    parser.add_argument(
        "--rescue-mode",
        choices=RESCUE_MODES,
        default="cross_cam_3d",
        help="Stereo rescue mode to visualize (default: cross_cam_3d).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/figures_3d"),
        help="Directory where PNG figures will be saved.",
    )
    parser.add_argument(
        "--downsample-rate",
        type=int,
        default=5,
        help="Frame subsampling stride for the clean 3D trajectory plot (default: 5).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    target_joint = args.joint if args.joint is not None else (10 if args.arm == "PSM3" else 3)
    trial_id = f"{args.trial:06d}"
    trial_folder = args.data_root / trial_id

    cam_l, cam_r = load_stereo_config(trial_folder / "StereoCalibrationDVRK.ini")
    with (trial_folder / "api_cp_data.yaml").open("r", encoding="utf-8") as fh:
        gt_pose = yaml.safe_load(fh)
    with (trial_folder / "keypoints_left.yaml").open("r", encoding="utf-8") as fh:
        gt_kp_l = yaml.safe_load(fh)
    with (trial_folder / "keypoints_right.yaml").open("r", encoding="utf-8") as fh:
        gt_kp_r = yaml.safe_load(fh)

    left_preds = load_predictions_json(args.left_pred_json)
    right_preds = load_predictions_json(args.right_pred_json)
    pred_l = extract_trial_predictions(left_preds, target_trial=args.trial)
    pred_r = extract_trial_predictions(right_preds, target_trial=args.trial)

    trial_R, trial_t = calibrate_trial_spatial_transform(
        kp_gt_l=gt_kp_l,
        kp_gt_r=gt_kp_r,
        gt_pose=gt_pose,
        cam_params_l=cam_l,
        cam_params_r=cam_r,
        jid=target_joint,
        arm_name=args.arm,
    )

    eval_res = evaluate_trial_3d(
        pred_l_src=pred_l,
        pred_r_src=pred_r,
        kp_gt_l=gt_kp_l,
        kp_gt_r=gt_kp_r,
        gt_pose=gt_pose,
        cam_params_l=cam_l,
        cam_params_r=cam_r,
        trial_R=trial_R,
        trial_t=trial_t,
        jid=target_joint,
        arm_name=args.arm,
        rescue_mode=args.rescue_mode,
        config=SafeguardConfig(),
    )

    label = f"{trial_id} - {args.arm} (Joint {target_joint})"
    stem = f"trial_{trial_id}_{args.arm.lower()}_j{target_joint}_{args.rescue_mode}"
    plot_trial_dashboard(
        eval_res,
        trial_label=label,
        output_path=args.output_dir / f"{stem}_dashboard.png",
    )
    plot_3d_trajectory_clean(
        eval_res,
        trial_label=label,
        output_path=args.output_dir / f"{stem}_trajectory_3d.png",
        downsample_rate=args.downsample_rate,
    )


if __name__ == "__main__":
    main()
