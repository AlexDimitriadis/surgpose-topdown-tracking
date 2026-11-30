"""Stereo 2D-to-3D geometric reconstruction and cross-camera rescue."""

from .evaluate_3d import DEFAULT_EVAL_ARMS, evaluate_dataset_3d
from .geometry import (
    CameraCalibration,
    back_project_to_3d,
    calibrate_trial_spatial_transform,
    forward_project_to_2d,
    load_stereo_config,
    solve_rigid_transform,
    triangulate_point,
)
from .tracker_3d import (
    RESCUE_MODES,
    SafeguardConfig,
    evaluate_trial_3d,
    extract_trial_predictions,
    load_predictions_json,
    reconstruct_trial_3d,
)

__all__ = [
    "CameraCalibration",
    "DEFAULT_EVAL_ARMS",
    "RESCUE_MODES",
    "SafeguardConfig",
    "back_project_to_3d",
    "calibrate_trial_spatial_transform",
    "evaluate_dataset_3d",
    "evaluate_trial_3d",
    "extract_trial_predictions",
    "forward_project_to_2d",
    "load_predictions_json",
    "load_stereo_config",
    "reconstruct_trial_3d",
    "solve_rigid_transform",
    "triangulate_point",
]
