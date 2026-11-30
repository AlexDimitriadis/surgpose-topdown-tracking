"""Run Stage 2 RTMPose-m test inference and export raw & smoothed keypoint JSONs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from filtering import AdaptivePoseOneEuroFilter, smooth_coco_predictions
from pose_estimation.rtmpose_config import build_rtmpose_test_config

logger = logging.getLogger(__name__)


def run_rtmpose_inference(
    test_json: Path,
    checkpoint_path: Path,
    output_dir: Path,
    data_root: Path | str = "",
    batch_size: int = 32,
    num_workers: int = 2,
    oks_sigma: float = 0.05,
    norm_type: str = "SyncBN",
    apply_filter: bool = True,
    filter_mode: str = "zones",
    freq: float = 30.0,
) -> tuple[Path, Path | None]:
    """Run RTMPose-m over ``test_json`` once and export COCO keypoint predictions.

    Returns:
        ``(raw_keypoints_json_path, smoothed_keypoints_json_path_or_None)``
    """
    from mmengine.runner import Runner
    from mmpose.utils import register_all_modules

    if not test_json.is_file():
        raise FileNotFoundError(f"Test COCO JSON not found: {test_json}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"RTMPose checkpoint not found: {checkpoint_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    outfile_prefix = output_dir / "raw_predictions"

    register_all_modules()

    cfg = build_rtmpose_test_config(
        test_json=test_json,
        checkpoint_path=checkpoint_path,
        work_dir=output_dir / "mmengine_logs",
        data_root=data_root,
        outfile_prefix=outfile_prefix,
        batch_size=batch_size,
        num_workers=num_workers,
        oks_sigma=oks_sigma,
        norm_type=norm_type,
    )

    try:
        _ = cfg.pretty_text
    except Exception:  # noqa: BLE001
        from mmengine.config import Config

        Config.pretty_text = property(lambda self: str(self._cfg_dict))

    runner = Runner.from_cfg(cfg)
    runner.test()

    raw_pred_path = Path(f"{outfile_prefix}.keypoints.json")
    if not raw_pred_path.is_file():
        raise RuntimeError(f"Expected MMPose output file was not created: {raw_pred_path}")

    logger.info("Saved raw Stage 2 keypoint predictions -> %s", raw_pred_path)

    if not apply_filter:
        return raw_pred_path, None

    with test_json.open("r", encoding="utf-8") as fh:
        gt_coco = json.load(fh)
    with raw_pred_path.open("r", encoding="utf-8") as fh:
        raw_preds = json.load(fh)

    pose_filter = AdaptivePoseOneEuroFilter(freq=freq, mode=filter_mode)
    smoothed_preds = smooth_coco_predictions(raw_preds, gt_coco, pose_filter=pose_filter)

    smooth_pred_path = output_dir / "smoothed_predictions.keypoints.json"
    with smooth_pred_path.open("w", encoding="utf-8") as fh:
        json.dump(smoothed_preds, fh)

    logger.info("Saved Stage 3 smoothed keypoint predictions -> %s", smooth_pred_path)
    return raw_pred_path, smooth_pred_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 2 RTMPose-m inference (and Stage 3 One Euro smoothing) on test JSON."
    )
    parser.add_argument(
        "--test-json",
        type=Path,
        required=True,
        help="Path to surgical_test_yolo.json (or surgical_test.json).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Trained RTMPose-m checkpoint (.pth).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pose_predictions"),
        help="Directory where raw and smoothed prediction JSONs will be written.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="",
        help="Optional root prefix for relative image paths in --test-json (default: '').",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size (default: 32).")
    parser.add_argument("--workers", type=int, default=2, help="Dataloader workers (default: 2).")
    parser.add_argument("--oks-sigma", type=float, default=0.05, help="OKS sigma (default: 0.05).")
    parser.add_argument(
        "--norm-type",
        choices=("SyncBN", "BN"),
        default="SyncBN",
        help="Backbone norm layer type matching training (default: SyncBN).",
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Skip Stage 3 Adaptive One Euro smoothing.",
    )
    parser.add_argument(
        "--filter-mode",
        choices=("zones", "quadratic", "linear", "static"),
        default="zones",
        help="Adaptive One Euro confidence mode (default: zones).",
    )
    parser.add_argument("--freq", type=float, default=30.0, help="Video FPS for One Euro Filter (default: 30.0).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    run_rtmpose_inference(
        test_json=args.test_json,
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        data_root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        oks_sigma=args.oks_sigma,
        norm_type=args.norm_type,
        apply_filter=not args.no_filter,
        filter_mode=args.filter_mode,
        freq=args.freq,
    )


if __name__ == "__main__":
    main()
