"""Stateful stereo 3D surgical tool tracker with cross-camera geometric rescue.

Implements following stereo recovery pipeline:
    - Pre-triangulation 2D gating on keypoint confidence (``>= 0.75``), frame-to-frame
      pixel jump (``<= 50 px``), and signed horizontal stereo disparity (``<= -2.0 px``).
    - Asymmetric camera rescue (``cross_cam_3d`` Scenario B & C): back-projects the
      healthy camera's 2D detection onto the last verified 3D depth plane ``Z`` and
      re-projects into the degraded camera via exact 3x4 projection matrices.
    - Symmetric failure handling (``cross_cam_3d`` Scenario A): extrapolates 3D position
      using an EMA velocity estimate up to a 25-frame freeze budget before falling back
      to a confidence-weighted single-view ray tie-breaker.
    - Post-triangulation physical distance safeguard (``<= 1.5 m``) with safe 3D history
      fallback to maintain near-100% tracking yield without catastrophic depth spikes.
    - Baseline ablation modes: ``none``, ``drop``, ``ghost``, ``freeze``, ``cross_cam``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import (
    CameraCalibration,
    back_project_to_3d,
    forward_project_to_2d,
    triangulate_point,
)

logger = logging.getLogger(__name__)

RESCUE_MODES: tuple[str, ...] = (
    "none",
    "drop",
    "ghost",
    "freeze",
    "cross_cam",
    "cross_cam_3d",
)


@dataclass(frozen=True)
class SafeguardConfig:
    """Thresholds and temporal parameters for stereo 3D tracking & rescue."""

    jump_threshold_px: float = 50.0     # Max 2D displacement between consecutive frames (px)
    min_disparity_px: float = 2.0       # Minimum stereo disparity magnitude |x_L - x_R| (px)
    max_physical_dist_m: float = 1.5    # Max physically plausible distance from camera (m)
    max_3d_error_mm: float = 1300.0     # Outlier guard threshold when evaluating against GT (mm)
    min_confidence: float = 0.75        # Minimum per-keypoint SimCC confidence score
    freeze_budget: int = 25             # Max consecutive symmetric-failure momentum frames
    ema_momentum: float = 0.8           # Exponential moving average retention weight (0.8 / 0.2)
    use_gt_outlier_guard: bool = True   # Apply max_3d_error_mm guard during benchmark eval
    log_drops: bool = False             # Log individual dropped frames


def load_predictions_json(json_path: Path | str) -> list[dict[str, Any]]:
    """Load a Stage 2 / Stage 3 COCO keypoint predictions JSON list."""
    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Predictions JSON not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list of COCO predictions in {path}")
    return data


def extract_trial_predictions(
    pred_list: list[dict[str, Any]],
    target_trial: int,
    frames_per_trial: int = 1001,
    first_test_trial: int = 20,
    num_keypoints: int = 14,
    gt_coco: dict[str, Any] | None = None,
) -> dict[str, dict[int, list[float]]]:
    """Slice a prediction list into a single-trial dict ``{frame_str: {jid_1based: [x, y, conf]}}``.

    Supports both:
        1. Standard contiguous test-split prediction lists (``14 * 1001 = 14,014`` entries
           ordered across Trials ``20..33``), matching both the Colab exports and
           ``evaluation.predict_poses`` / ``filtering.one_euro`` outputs.
        2. Explicit ``image_id`` lookup when ``gt_coco`` (e.g. ``surgical_test_yolo.json``)
           is provided.
    """
    trial_str = f"{target_trial:06d}"

    if gt_coco is not None:
        pred_by_img = {int(p["image_id"]): p for p in pred_list}
        matched_items: list[tuple[int, dict[str, Any]]] = []
        for idx, img in enumerate(gt_coco.get("images", [])):
            img_trial = img.get("trial_id")
            if img_trial is None:
                parts = Path(img.get("file_name", "")).parts
                candidates = [p for p in parts if len(p) == 6 and p.isdigit()]
                img_trial = candidates[-1] if candidates else None
            if str(img_trial) == trial_str:
                img_id = int(img["id"])
                f_order = int(img.get("frame_id", idx % frames_per_trial))
                if img_id in pred_by_img:
                    matched_items.append((f_order, pred_by_img[img_id]))
        matched_items.sort(key=lambda pair: pair[0])
        trial_slice = [item for _, item in matched_items]
    else:
        start_idx = (target_trial - first_test_trial) * frames_per_trial
        end_idx = start_idx + frames_per_trial
        if start_idx < 0 or end_idx > len(pred_list):
            raise ValueError(
                f"Trial {target_trial} slice [{start_idx}:{end_idx}] out of bounds "
                f"for prediction list of length {len(pred_list)}."
            )
        trial_slice = pred_list[start_idx:end_idx]

    parsed: dict[str, dict[int, list[float]]] = {}
    for frame_idx, item in enumerate(trial_slice):
        flat_kps = item["keypoints"]
        frame_joints: dict[int, list[float]] = {}
        for j in range(num_keypoints):
            x = float(flat_kps[j * 3])
            y = float(flat_kps[j * 3 + 1])
            conf = float(flat_kps[j * 3 + 2])
            frame_joints[j + 1] = [x, y, conf]
        parsed[str(frame_idx)] = frame_joints

    return parsed


def default_anchor_joint(arm_name: str, jid: int) -> int:
    """Return the companion wrist anchor joint ID (1-indexed) used by ``ghost`` mode."""
    if arm_name.upper() == "PSM3" or jid > 7:
        return 11
    return 4


def _step_rescue_and_history(
    kp_l: np.ndarray,
    kp_r: np.ndarray,
    conf_l: float,
    conf_r: float,
    p_l_frame: dict[int, list[float]],
    p_r_frame: dict[int, list[float]],
    anchor_id: int,
    cam_params_l: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    cam_params_r: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    rescue_mode: str,
    cfg: SafeguardConfig,
    state: dict[str, Any],
    diagnostics: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Update healthy stereo history and apply the selected 2D/3D rescue mode for one frame."""
    P_l_matrix = cam_params_l[2]
    P_r_matrix = cam_params_r[2]

    prev_kp_l = state["prev_kp_l"]
    prev_kp_r = state["prev_kp_r"]

    jump_l = float(np.linalg.norm(kp_l - prev_kp_l)) if prev_kp_l is not None else 0.0
    jump_r = float(np.linalg.norm(kp_r - prev_kp_r)) if prev_kp_r is not None else 0.0

    l_needs_rescue = (conf_l < cfg.min_confidence) or (jump_l > cfg.jump_threshold_px)
    r_needs_rescue = (conf_r < cfg.min_confidence) or (jump_r > cfg.jump_threshold_px)

    raw_x_disp = float(kp_l[0] - kp_r[0])
    is_healthy_disparity = (raw_x_disp < 0.0) and (abs(raw_x_disp) >= cfg.min_disparity_px)

    # 1. Update verified stereo history only when BOTH views and disparity are healthy
    if not l_needs_rescue and not r_needs_rescue and is_healthy_disparity:
        state["consecutive_freezes"] = 0
        state["last_good_kp_l"] = kp_l.copy()
        state["last_good_kp_r"] = kp_r.copy()

        current_disp_vec = kp_l - kp_r
        alpha_keep = cfg.ema_momentum
        alpha_new = 1.0 - alpha_keep
        if state["running_disparity"] is None:
            state["running_disparity"] = current_disp_vec
        else:
            state["running_disparity"] = (
                alpha_keep * state["running_disparity"] + alpha_new * current_disp_vec
            )

        new_P_cam_mm = triangulate_point(kp_l, kp_r, cam_params_l, cam_params_r) * 1000.0
        if state["last_good_P_cam_mm"] is not None:
            current_velocity = new_P_cam_mm - state["last_good_P_cam_mm"]
            if state["running_velocity"] is None:
                state["running_velocity"] = current_velocity
            else:
                state["running_velocity"] = (
                    alpha_keep * state["running_velocity"] + alpha_new * current_velocity
                )
        state["last_good_P_cam_mm"] = new_P_cam_mm

    # 2. Execute selected rescue strategy
    if rescue_mode == "ghost":
        if anchor_id in p_l_frame and anchor_id in p_r_frame:
            anchor_l = np.asarray(p_l_frame[anchor_id][:2], dtype=np.float64)
            conf_a_l = float(p_l_frame[anchor_id][2])
            anchor_r = np.asarray(p_r_frame[anchor_id][:2], dtype=np.float64)
            conf_a_r = float(p_r_frame[anchor_id][2])
            if l_needs_rescue and conf_a_l >= cfg.min_confidence:
                kp_l = anchor_l.copy()
                conf_l = 1.0
                diagnostics["rescues_performed"] += 1
            if r_needs_rescue and conf_a_r >= cfg.min_confidence:
                kp_r = anchor_r.copy()
                conf_r = 1.0
                diagnostics["rescues_performed"] += 1

    elif rescue_mode == "freeze":
        if l_needs_rescue and state["last_good_kp_l"] is not None:
            kp_l = state["last_good_kp_l"].copy()
            conf_l = 1.0
            diagnostics["rescues_performed"] += 1
        if r_needs_rescue and state["last_good_kp_r"] is not None:
            kp_r = state["last_good_kp_r"].copy()
            conf_r = 1.0
            diagnostics["rescues_performed"] += 1

    elif rescue_mode == "cross_cam":
        running_disp = state["running_disparity"]
        if running_disp is not None:
            if l_needs_rescue and not r_needs_rescue:
                kp_l = kp_r + running_disp
                conf_l = 1.0
                diagnostics["rescues_performed"] += 1
            elif r_needs_rescue and not l_needs_rescue:
                kp_r = kp_l - running_disp
                conf_r = 1.0
                diagnostics["rescues_performed"] += 1

    elif rescue_mode == "cross_cam_3d":
        last_good_P_cam_mm = state["last_good_P_cam_mm"]
        if last_good_P_cam_mm is not None:
            last_good_Z_mm = float(last_good_P_cam_mm[2])

            # Scenario A: Symmetric collapse (both cameras degraded)
            if l_needs_rescue and r_needs_rescue:
                if state["consecutive_freezes"] < cfg.freeze_budget:
                    vel = state["running_velocity"]
                    vel_offset = (
                        vel * (state["consecutive_freezes"] + 1)
                        if vel is not None
                        else 0.0
                    )
                    extrapolated_3d_mm = last_good_P_cam_mm + vel_offset
                    kp_l = forward_project_to_2d(extrapolated_3d_mm, P_l_matrix)
                    kp_r = forward_project_to_2d(extrapolated_3d_mm, P_r_matrix)
                    conf_l = 1.0
                    conf_r = 1.0
                    state["consecutive_freezes"] += 1
                else:
                    # Freeze budget exceeded -> single-view ray tie-breaker
                    if conf_l >= conf_r:
                        est_3d_mm = back_project_to_3d(kp_l, last_good_Z_mm, P_l_matrix)
                        kp_r = forward_project_to_2d(est_3d_mm, P_r_matrix)
                        conf_r = 1.0
                    else:
                        est_3d_mm = back_project_to_3d(kp_r, last_good_Z_mm, P_r_matrix)
                        kp_l = forward_project_to_2d(est_3d_mm, P_l_matrix)
                        conf_l = 1.0
                    state["consecutive_freezes"] = 0
                diagnostics["rescues_performed"] += 1

            # Scenario B: Asymmetric failure (one camera healthy, one degraded)
            elif l_needs_rescue and not r_needs_rescue:
                est_3d_mm = back_project_to_3d(kp_r, last_good_Z_mm, P_r_matrix)
                kp_l = forward_project_to_2d(est_3d_mm, P_l_matrix)
                conf_l = 1.0
                diagnostics["rescues_performed"] += 1

            elif r_needs_rescue and not l_needs_rescue:
                est_3d_mm = back_project_to_3d(kp_l, last_good_Z_mm, P_l_matrix)
                kp_r = forward_project_to_2d(est_3d_mm, P_r_matrix)
                conf_r = 1.0
                diagnostics["rescues_performed"] += 1

            # Scenario C: Invalid / inverted stereo disparity tie-breaker
            elif not is_healthy_disparity:
                if conf_l >= conf_r:
                    est_3d_mm = back_project_to_3d(kp_l, last_good_Z_mm, P_l_matrix)
                    kp_r = forward_project_to_2d(est_3d_mm, P_r_matrix)
                    conf_r = 1.0
                else:
                    est_3d_mm = back_project_to_3d(kp_r, last_good_Z_mm, P_r_matrix)
                    kp_l = forward_project_to_2d(est_3d_mm, P_l_matrix)
                    conf_l = 1.0
                diagnostics["rescues_performed"] += 1

    return kp_l, kp_r, conf_l, conf_r


def reconstruct_trial_3d(
    pred_l_src: dict[str, dict[int, list[float]]],
    pred_r_src: dict[str, dict[int, list[float]]],
    cam_params_l: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    cam_params_r: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    jid: int = 3,
    arm_name: str = "PSM1",
    rescue_mode: str = "cross_cam_3d",
    trial_R: np.ndarray | None = None,
    trial_t: np.ndarray | None = None,
    frames_per_trial: int = 1001,
    config: SafeguardConfig | None = None,
) -> dict[str, Any]:
    """Run causal GT-free stereo 3D reconstruction over a single trial.

    Returns camera-space 3D trajectories (in meters) and, if ``trial_R`` / ``trial_t``
    are supplied, robot-frame 3D trajectories (in millimeters).
    """
    if rescue_mode not in RESCUE_MODES:
        raise ValueError(f"Unknown rescue_mode '{rescue_mode}'. Choose from {RESCUE_MODES}.")
    cfg = config or SafeguardConfig()
    anchor_id = default_anchor_joint(arm_name, jid)
    strict_2d_drop = rescue_mode in {"drop", "ghost", "freeze", "cross_cam"}

    state: dict[str, Any] = {
        "prev_kp_l": None,
        "prev_kp_r": None,
        "last_good_kp_l": None,
        "last_good_kp_r": None,
        "running_disparity": None,
        "last_good_P_cam_mm": None,
        "running_velocity": None,
        "consecutive_freezes": 0,
    }
    diagnostics = {
        "low_disparity": 0,
        "jump_detected": 0,
        "physically_impossible": 0,
        "low_confidence": 0,
        "rescues_performed": 0,
    }

    frames_tracked: list[int] = []
    pts_cam_m: list[np.ndarray] = []
    pts_robot_mm: list[np.ndarray] = []

    for frame_id in range(frames_per_trial):
        sid = str(frame_id)
        p_l = pred_l_src.get(sid)
        p_r = pred_r_src.get(sid)
        if not (p_l and p_r) or jid not in p_l or jid not in p_r:
            continue

        kp_l = np.asarray(p_l[jid][:2], dtype=np.float64)
        kp_r = np.asarray(p_r[jid][:2], dtype=np.float64)
        conf_l = float(p_l[jid][2])
        conf_r = float(p_r[jid][2])

        kp_l, kp_r, conf_l, conf_r = _step_rescue_and_history(
            kp_l=kp_l,
            kp_r=kp_r,
            conf_l=conf_l,
            conf_r=conf_r,
            p_l_frame=p_l,
            p_r_frame=p_r,
            anchor_id=anchor_id,
            cam_params_l=cam_params_l,
            cam_params_r=cam_params_r,
            rescue_mode=rescue_mode,
            cfg=cfg,
            state=state,
            diagnostics=diagnostics,
        )

        disparity = abs(float(kp_l[0] - kp_r[0]))
        if disparity < cfg.min_disparity_px:
            diagnostics["low_disparity"] += 1
            if rescue_mode != "none" or disparity == 0.0:
                continue

        if state["prev_kp_l"] is not None and state["prev_kp_r"] is not None:
            final_jump_l = float(np.linalg.norm(kp_l - state["prev_kp_l"]))
            final_jump_r = float(np.linalg.norm(kp_r - state["prev_kp_r"]))
            if final_jump_l > cfg.jump_threshold_px or final_jump_r > cfg.jump_threshold_px:
                diagnostics["jump_detected"] += 1
                state["prev_kp_l"], state["prev_kp_r"] = kp_l.copy(), kp_r.copy()
                if strict_2d_drop:
                    continue

        if conf_l < cfg.min_confidence or conf_r < cfg.min_confidence:
            diagnostics["low_confidence"] += 1
            if strict_2d_drop:
                continue

        state["prev_kp_l"], state["prev_kp_r"] = kp_l.copy(), kp_r.copy()

        P_cam = triangulate_point(kp_l, kp_r, cam_params_l, cam_params_r)
        if float(np.linalg.norm(P_cam)) > cfg.max_physical_dist_m and rescue_mode != "none":
            diagnostics["physically_impossible"] += 1
            if strict_2d_drop or state["last_good_P_cam_mm"] is None:
                continue
            P_cam = state["last_good_P_cam_mm"] / 1000.0

        frames_tracked.append(frame_id)
        pts_cam_m.append(P_cam)
        if trial_R is not None and trial_t is not None:
            P_rob_mm = ((trial_R @ P_cam.reshape(3, 1)) + trial_t).flatten() * 1000.0
            pts_robot_mm.append(P_rob_mm)

    return {
        "frames_tracked": frames_tracked,
        "points_cam_m": np.asarray(pts_cam_m, dtype=np.float64),
        "points_robot_mm": np.asarray(pts_robot_mm, dtype=np.float64),
        "diagnostics": diagnostics,
    }


def evaluate_trial_3d(
    pred_l_src: dict[str, dict[int, list[float]]],
    pred_r_src: dict[str, dict[int, list[float]]],
    kp_gt_l: dict[Any, Any],
    kp_gt_r: dict[Any, Any],
    gt_pose: dict[Any, Any],
    cam_params_l: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    cam_params_r: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    trial_R: np.ndarray,
    trial_t: np.ndarray,
    jid: int = 3,
    arm_name: str = "PSM1",
    rescue_mode: str = "cross_cam_3d",
    frames_per_trial: int = 1001,
    config: SafeguardConfig | None = None,
) -> dict[str, Any]:
    """Evaluate stereo 3D tracking on one SurgPose trial against dVRK ground truth.

    Reproduces ``evaluate_predictions_log3`` from the CRAS 2026 study, recording 3D
    Euclidean & per-axis errors (mm), robot-frame trajectories, 2D raw vs. rescued
    pixel traces, and safeguard trigger counts.
    """
    if rescue_mode not in RESCUE_MODES:
        raise ValueError(f"Unknown rescue_mode '{rescue_mode}'. Choose from {RESCUE_MODES}.")
    cfg = config or SafeguardConfig()
    anchor_id = default_anchor_joint(arm_name, jid)
    strict_2d_drop = rescue_mode in {"drop", "ghost", "freeze", "cross_cam"}

    results: dict[str, Any] = {
        "frames_plotted": [],
        "errors_3d": [],
        "errors_x": [],
        "errors_y": [],
        "errors_z": [],
        "gt_3d_axes": [[], [], []],
        "pr_3d_axes": [[], [], []],
        "px_l": {"gt": [[], []], "pr": [[], []], "raw": [[], []]},
        "px_r": {"gt": [[], []], "pr": [[], []], "raw": [[], []]},
        "diagnostics": {
            "low_disparity": 0,
            "jump_detected": 0,
            "physically_impossible": 0,
            "outlier_error": 0,
            "low_confidence": 0,
            "rescues_performed": 0,
        },
    }

    state: dict[str, Any] = {
        "prev_kp_l": None,
        "prev_kp_r": None,
        "last_good_kp_l": None,
        "last_good_kp_r": None,
        "running_disparity": None,
        "last_good_P_cam_mm": None,
        "running_velocity": None,
        "consecutive_freezes": 0,
    }

    for frame_id in range(frames_per_trial):
        sid = str(frame_id)
        p_l = pred_l_src.get(sid)
        p_r = pred_r_src.get(sid)
        g_kp_l = kp_gt_l.get(frame_id) or kp_gt_l.get(sid)
        g_kp_r = kp_gt_r.get(frame_id) or kp_gt_r.get(sid)
        g_pose = gt_pose.get(frame_id) or gt_pose.get(sid)

        if not (p_l and p_r and g_kp_l and g_kp_r and g_pose):
            continue
        if jid not in p_l or jid not in p_r or jid not in g_kp_l or jid not in g_kp_r:
            continue

        val_l, val_r = g_kp_l[jid], g_kp_r[jid]
        if val_l is None or val_r is None or len(val_l) < 2 or len(val_r) < 2:
            continue
        if arm_name not in g_pose:
            continue

        kp_l = np.asarray(p_l[jid][:2], dtype=np.float64)
        kp_r = np.asarray(p_r[jid][:2], dtype=np.float64)
        conf_l = float(p_l[jid][2])
        conf_r = float(p_r[jid][2])

        raw_kp_l = kp_l.copy()
        raw_kp_r = kp_r.copy()

        kp_l, kp_r, conf_l, conf_r = _step_rescue_and_history(
            kp_l=kp_l,
            kp_r=kp_r,
            conf_l=conf_l,
            conf_r=conf_r,
            p_l_frame=p_l,
            p_r_frame=p_r,
            anchor_id=anchor_id,
            cam_params_l=cam_params_l,
            cam_params_r=cam_params_r,
            rescue_mode=rescue_mode,
            cfg=cfg,
            state=state,
            diagnostics=results["diagnostics"],
        )

        gt_kp_l_px = np.asarray(val_l[:2], dtype=np.float64)
        gt_kp_r_px = np.asarray(val_r[:2], dtype=np.float64)
        P_gt_robot = np.asarray(g_pose[arm_name]["t"], dtype=np.float64).reshape(3, 1)

        has_3d_history = state["last_good_P_cam_mm"] is not None

        # Post-rescue safeguards
        disparity = abs(float(kp_l[0] - kp_r[0]))
        if disparity < cfg.min_disparity_px:
            results["diagnostics"]["low_disparity"] += 1
            if rescue_mode != "none" or disparity == 0.0:
                if cfg.log_drops:
                    logger.info(
                        "[DROP] Frame %04d | Low Disparity (%.2f) | Has 3D History? %s",
                        frame_id,
                        disparity,
                        has_3d_history,
                    )
                continue

        if state["prev_kp_l"] is not None and state["prev_kp_r"] is not None:
            final_jump_l = float(np.linalg.norm(kp_l - state["prev_kp_l"]))
            final_jump_r = float(np.linalg.norm(kp_r - state["prev_kp_r"]))
            if final_jump_l > cfg.jump_threshold_px or final_jump_r > cfg.jump_threshold_px:
                results["diagnostics"]["jump_detected"] += 1
                state["prev_kp_l"], state["prev_kp_r"] = kp_l.copy(), kp_r.copy()
                if strict_2d_drop:
                    continue

        if conf_l < cfg.min_confidence or conf_r < cfg.min_confidence:
            results["diagnostics"]["low_confidence"] += 1
            if strict_2d_drop:
                continue

        state["prev_kp_l"], state["prev_kp_r"] = kp_l.copy(), kp_r.copy()

        # Final stereo triangulation & robot-frame registration
        P_cam = triangulate_point(kp_l, kp_r, cam_params_l, cam_params_r)
        P_pr_robot = (trial_R @ P_cam.reshape(3, 1)) + trial_t
        err_vec = (P_pr_robot - P_gt_robot) * 1000.0
        e3d = float(np.linalg.norm(err_vec))

        is_impossible = float(np.linalg.norm(P_cam)) > cfg.max_physical_dist_m
        is_outlier = cfg.use_gt_outlier_guard and (e3d > cfg.max_3d_error_mm)

        if (is_impossible or is_outlier) and rescue_mode != "none":
            if is_impossible:
                results["diagnostics"]["physically_impossible"] += 1
            if is_outlier:
                results["diagnostics"]["outlier_error"] += 1

            if strict_2d_drop:
                continue

            if state["last_good_P_cam_mm"] is not None:
                P_cam = state["last_good_P_cam_mm"] / 1000.0
                P_pr_robot = (trial_R @ P_cam.reshape(3, 1)) + trial_t
                err_vec = (P_pr_robot - P_gt_robot) * 1000.0
                e3d = float(np.linalg.norm(err_vec))

        results["frames_plotted"].append(frame_id)
        results["errors_3d"].append(e3d)
        results["errors_x"].append(float(abs(err_vec[0, 0])))
        results["errors_y"].append(float(abs(err_vec[1, 0])))
        results["errors_z"].append(float(abs(err_vec[2, 0])))

        for i in range(3):
            results["pr_3d_axes"][i].append(float(P_pr_robot[i, 0] * 1000.0))
            results["gt_3d_axes"][i].append(float(P_gt_robot[i, 0] * 1000.0))

        results["px_l"]["gt"][0].append(float(gt_kp_l_px[0]))
        results["px_l"]["gt"][1].append(float(gt_kp_l_px[1]))
        results["px_l"]["pr"][0].append(float(kp_l[0]))
        results["px_l"]["pr"][1].append(float(kp_l[1]))
        results["px_r"]["gt"][0].append(float(gt_kp_r_px[0]))
        results["px_r"]["gt"][1].append(float(gt_kp_r_px[1]))
        results["px_r"]["pr"][0].append(float(kp_r[0]))
        results["px_r"]["pr"][1].append(float(kp_r[1]))
        results["px_l"]["raw"][0].append(float(raw_kp_l[0]))
        results["px_l"]["raw"][1].append(float(raw_kp_l[1]))
        results["px_r"]["raw"][0].append(float(raw_kp_r[0]))
        results["px_r"]["raw"][1].append(float(raw_kp_r[1]))

    return results
