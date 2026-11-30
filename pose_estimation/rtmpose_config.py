"""Parameterized MMEngine/MMPose configuration builder for RTMPose-m (SimCC).

Centralizes the exact RTMPose-m architecture, CSPNeXt-m backbone with channel
attention, 512-bin SimCC head (``256 * 2.0``), KL Discretization Loss, and
14-keypoint SurgPose metadata so training and evaluation scripts share one
definition.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from pose_estimation.prepare_coco_data import KEYPOINT_NAMES, SKELETON_LINKS

INPUT_SIZE: tuple[int, int] = (256, 256)
SIMCC_SPLIT_RATIO: float = 2.0
SIMCC_SIGMA: tuple[float, float] = (4.9, 5.66)


def build_surgpose_metainfo(
    oks_sigma: float = 0.05,
    include_skeleton: bool = False,
) -> dict[str, Any]:
    """Return MMPose dataset ``metainfo`` dictionary for the 14 SurgPose keypoints."""
    keypoint_info = {}
    for idx, name in enumerate(KEYPOINT_NAMES):
        color = [0, 255, 0] if idx < 7 else [255, 0, 0]
        keypoint_info[idx] = {
            "name": name,
            "id": idx,
            "color": color,
            "type": "",
            "swap": "",
        }

    skeleton_info = {}
    if include_skeleton:
        for idx, link in enumerate(SKELETON_LINKS):
            skeleton_info[idx] = {
                "link": link,
                "id": idx,
                "color": [0, 100, 255],
            }

    return {
        "dataset_name": "surgpose",
        "classes": ("surgical_tool",),
        "keypoint_info": keypoint_info,
        "skeleton_info": skeleton_info,
        "joint_weights": [1.0] * len(KEYPOINT_NAMES),
        "sigmas": [float(oks_sigma)] * len(KEYPOINT_NAMES),
    }


def build_rtmpose_model_dict(
    pretrained_backbone: Path | str | None = None,
    norm_type: str = "SyncBN",
) -> dict[str, Any]:
    """Build the ``TopdownPoseEstimator`` (RTMPose-m / SimCC) model config dictionary."""
    backbone_cfg: dict[str, Any] = {
        "type": "mmdet.CSPNeXt",
        "arch": "P5",
        "expand_ratio": 0.5,
        "deepen_factor": 0.67,
        "widen_factor": 0.75,
        "out_indices": (4,),
        "channel_attention": True,
        "norm_cfg": {"type": norm_type},
        "act_cfg": {"type": "SiLU", "inplace": True},
    }
    if pretrained_backbone is not None:
        backbone_cfg["init_cfg"] = {
            "type": "Pretrained",
            "checkpoint": str(pretrained_backbone),
            "prefix": "backbone.",
        }

    return {
        "type": "TopdownPoseEstimator",
        "data_preprocessor": {
            "type": "PoseDataPreprocessor",
            "mean": [123.675, 116.28, 103.53],
            "std": [58.395, 57.12, 57.375],
            "bgr_to_rgb": True,
        },
        "backbone": backbone_cfg,
        "head": {
            "type": "RTMCCHead",
            "in_channels": 768,
            "out_channels": len(KEYPOINT_NAMES),
            "input_size": INPUT_SIZE,
            "in_featuremap_size": (8, 8),
            "simcc_split_ratio": SIMCC_SPLIT_RATIO,
            "gau_cfg": {
                "hidden_dims": 256,
                "s": 128,
                "expansion_factor": 2,
                "dropout_rate": 0.0,
                "drop_path": 0.0,
                "act_fn": "SiLU",
                "use_rel_bias": False,
                "pos_enc": False,
            },
            "loss": {
                "type": "KLDiscretLoss",
                "use_target_weight": True,
                "beta": 10.0,
                "label_softmax": True,
            },
            "decoder": {
                "type": "SimCCLabel",
                "input_size": INPUT_SIZE,
                "sigma": SIMCC_SIGMA,
                "simcc_split_ratio": SIMCC_SPLIT_RATIO,
                "normalize": False,
            },
        },
        "test_cfg": {"flip_test": False},
    }


def _default_mp_start_method() -> str:
    return "spawn" if os.name == "nt" else "fork"


def build_rtmpose_train_config(
    train_json: Path,
    val_json: Path,
    work_dir: Path,
    data_root: Path | str = "",
    pretrained_backbone: Path | str | None = None,
    batch_size: int = 32,
    num_workers: int = 2,
    max_epochs: int = 20,
    lr: float = 4e-3,
    weight_decay: float = 0.05,
    val_interval: int = 5,
    checkpoint_interval: int = 5,
    oks_sigma: float = 0.05,
    norm_type: str = "SyncBN",
    resume: bool = False,
    load_from: Path | str | None = None,
) -> Any:
    """Construct a complete MMEngine ``Config`` for RTMPose-m training & validation."""
    from mmengine.config import Config

    metainfo = build_surgpose_metainfo(oks_sigma=oks_sigma, include_skeleton=False)
    model_cfg = build_rtmpose_model_dict(
        pretrained_backbone=pretrained_backbone,
        norm_type=norm_type,
    )

    train_pipeline = [
        {"type": "LoadImage", "backend_args": None},
        {"type": "GetBBoxCenterScale"},
        {"type": "RandomBBoxTransform"},
        {"type": "TopdownAffine", "input_size": INPUT_SIZE},
        {
            "type": "GenerateTarget",
            "encoder": {
                "type": "SimCCLabel",
                "input_size": INPUT_SIZE,
                "sigma": SIMCC_SIGMA,
                "simcc_split_ratio": SIMCC_SPLIT_RATIO,
                "normalize": False,
            },
        },
        {"type": "PackPoseInputs"},
    ]

    val_pipeline = [
        {"type": "LoadImage", "backend_args": None},
        {"type": "GetBBoxCenterScale"},
        {"type": "TopdownAffine", "input_size": INPUT_SIZE},
        {"type": "PackPoseInputs"},
    ]

    data_root_str = str(data_root) if data_root else ""

    cfg_dict: dict[str, Any] = {
        "work_dir": str(work_dir),
        "default_scope": "mmpose",
        "env_cfg": {
            "cudnn_benchmark": False,
            "mp_cfg": {"mp_start_method": _default_mp_start_method(), "opencv_num_threads": 0},
            "dist_cfg": {"backend": "nccl"},
        },
        "log_level": "INFO",
        "log_processor": {"type": "LogProcessor", "window_size": 50, "by_epoch": True, "num_digits": 6},
        "load_from": str(load_from) if load_from is not None else None,
        "resume": resume,
        "model": model_cfg,
        "train_dataloader": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "persistent_workers": num_workers > 0,
            "sampler": {"type": "DefaultSampler", "shuffle": True},
            "dataset": {
                "type": "CocoDataset",
                "data_root": data_root_str,
                "ann_file": str(train_json),
                "data_prefix": {"img": ""},
                "metainfo": metainfo,
                "pipeline": train_pipeline,
            },
        },
        "val_dataloader": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "persistent_workers": num_workers > 0,
            "sampler": {"type": "DefaultSampler", "shuffle": False},
            "dataset": {
                "type": "CocoDataset",
                "data_root": data_root_str,
                "ann_file": str(val_json),
                "data_prefix": {"img": ""},
                "metainfo": metainfo,
                "pipeline": val_pipeline,
            },
        },
        "val_evaluator": {
            "type": "CocoMetric",
            "ann_file": str(val_json),
            "score_mode": "bbox",
            "nms_mode": "none",
        },
        "optim_wrapper": {
            "optimizer": {"type": "AdamW", "lr": lr, "weight_decay": weight_decay},
            "paramwise_cfg": {"norm_decay_mult": 0, "bias_decay_mult": 0, "bypass_duplicate": True},
        },
        "param_scheduler": [
            {"type": "LinearLR", "start_factor": 0.001, "by_epoch": False, "begin": 0, "end": 1000},
            {
                "type": "CosineAnnealingLR",
                "eta_min": lr * 0.05,
                "begin": 0,
                "end": max_epochs,
                "T_max": max_epochs,
                "by_epoch": True,
                "convert_to_iter_based": True,
            },
        ],
        "default_hooks": {
            "checkpoint": {
                "type": "CheckpointHook",
                "interval": checkpoint_interval,
                "max_keep_ckpts": 2,
                "save_best": "coco/AP",
                "rule": "greater",
            },
            "logger": {"type": "LoggerHook", "interval": 10},
            "timer": {"type": "IterTimerHook"},
            "param_scheduler": {"type": "ParamSchedulerHook"},
            "sampler_seed": {"type": "DistSamplerSeedHook"},
            "visualization": {"type": "PoseVisualizationHook", "enable": False},
        },
        "train_cfg": {"by_epoch": True, "max_epochs": max_epochs, "val_interval": val_interval},
        "val_cfg": {},
        "test_cfg": None,
        "visualizer": {
            "type": "PoseLocalVisualizer",
            "vis_backends": [{"type": "LocalVisBackend"}],
            "name": "visualizer",
        },
    }

    return Config(cfg_dict)


def build_rtmpose_test_config(
    test_json: Path,
    checkpoint_path: Path,
    work_dir: Path,
    data_root: Path | str = "",
    outfile_prefix: Path | str | None = None,
    batch_size: int = 32,
    num_workers: int = 2,
    oks_sigma: float = 0.05,
    norm_type: str = "SyncBN",
) -> Any:
    """Construct an MMEngine ``Config`` for evaluating RTMPose-m and dumping predictions."""
    from mmengine.config import Config

    metainfo = build_surgpose_metainfo(oks_sigma=oks_sigma, include_skeleton=True)
    model_cfg = build_rtmpose_model_dict(pretrained_backbone=None, norm_type=norm_type)

    test_pipeline = [
        {"type": "LoadImage"},
        {"type": "GetBBoxCenterScale"},
        {"type": "TopdownAffine", "input_size": INPUT_SIZE},
        {"type": "PackPoseInputs"},
    ]

    evaluator: dict[str, Any] = {
        "type": "CocoMetric",
        "ann_file": str(test_json),
    }
    if outfile_prefix is not None:
        evaluator["outfile_prefix"] = str(outfile_prefix)

    data_root_str = str(data_root) if data_root else ""

    cfg_dict: dict[str, Any] = {
        "work_dir": str(work_dir),
        "default_scope": "mmpose",
        "env_cfg": {
            "cudnn_benchmark": False,
            "mp_cfg": {"mp_start_method": _default_mp_start_method(), "opencv_num_threads": 0},
            "dist_cfg": {"backend": "nccl"},
        },
        "load_from": str(checkpoint_path),
        "model": model_cfg,
        "test_dataloader": {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "persistent_workers": num_workers > 0,
            "sampler": {"type": "DefaultSampler", "shuffle": False},
            "dataset": {
                "type": "CocoDataset",
                "data_root": data_root_str,
                "ann_file": str(test_json),
                "data_prefix": {"img": ""},
                "metainfo": metainfo,
                "pipeline": test_pipeline,
            },
        },
        "test_evaluator": evaluator,
        "test_cfg": {},
    }
    return Config(cfg_dict)
