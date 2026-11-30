"""Evaluate a trained YOLOv8 detector and export per-trial bounding boxes for Stage 2.

Exports one JSON file per trial (``<output_dir>/<trial_id>.json``) with pixel-space
COCO top-left bounding boxes ``[x_tl, y_tl, width, height]`` sorted by confidence,
ready to be consumed by ``pose_estimation.prepare_coco_data``.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

from data_prep import DEFAULT_IMAGE_H, DEFAULT_IMAGE_W, load_surgpose_pkl
from detection.prepare_yolo_data import compute_padded_bbox_xyxy

logger = logging.getLogger(__name__)


def evaluate_yolo(
    weights_path: Path,
    data_yaml: Path,
    split: str = "test",
    imgsz: int = 640,
    batch: int = 16,
    conf: float = 0.001,
    iou: float = 0.6,
    device: str = "0",
) -> dict[str, float]:
    """Run Ultralytics validation on ``split`` and return summary metrics."""
    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        conf=conf,
        iou=iou,
        device=device,
        plots=True,
    )

    summary = {
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "precision": float(metrics.box.p.mean()),
        "recall": float(metrics.box.r.mean()),
    }
    logger.info(
        "YOLO %s metrics | mAP50=%.4f | mAP50-95=%.4f | P=%.4f | R=%.4f (saved to %s)",
        split,
        summary["mAP50"],
        summary["mAP50_95"],
        summary["precision"],
        summary["recall"],
        metrics.save_dir,
    )
    return summary


def export_trial_detections(
    weights_path: Path,
    dataset_pkl: Path,
    output_dir: Path,
    data_root: Path | None = None,
    conf: float = 0.25,
    imgsz: int = 640,
    device: str = "0",
    gt_padding_px: float = 40.0,
) -> Path:
    """Run YOLOv8 inference over all trials in ``dataset_pkl`` and save per-trial JSONs.

    Predicted and GT boxes are stored in standard COCO pixel format:
    ``[x_top_left, y_top_left, width, height]`` with ``bbox_format = "xywh_topleft"``.
    """
    from ultralytics import YOLO

    if not weights_path.is_file():
        raise FileNotFoundError(f"YOLO checkpoint not found: {weights_path}")

    dataset = load_surgpose_pkl(dataset_pkl, data_root=data_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    logger.info("Exporting Stage 1 detections for %d trials -> %s", len(dataset), output_dir)

    for trial_id in tqdm(sorted(dataset.keys()), desc="Exporting trials"):
        frames_dict = dataset[trial_id]
        trial_payload: dict[str, Any] = {
            "trial_id": trial_id,
            "bbox_format": "xywh_topleft",
            "frames": {},
        }

        for frame_id in sorted(frames_dict.keys()):
            frame_data = frames_dict[frame_id]
            img_path = Path(frame_data["image_path"])
            w_default, h_default = frame_data.get("dims", (DEFAULT_IMAGE_W, DEFAULT_IMAGE_H))

            results = model.predict(
                source=str(img_path),
                conf=conf,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )[0]
            h_img, w_img = results.orig_shape if results.orig_shape else (h_default, w_default)

            boxes_xyxy = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy()

            # Sort predictions by confidence descending
            order = confs.argsort()[::-1]
            pred_list = []
            for idx in order:
                x1, y1, x2, y2 = boxes_xyxy[idx]
                pred_list.append(
                    {
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(confs[idx]),
                        "class_id": int(clss[idx]),
                    }
                )

            gt_list = []
            gt_xyxy = compute_padded_bbox_xyxy(
                keypoints=frame_data["keypoints"],
                padding_px=gt_padding_px,
                img_w=int(w_img),
                img_h=int(h_img),
            )
            if gt_xyxy is not None:
                gx1, gy1, gx2, gy2 = gt_xyxy
                gt_list.append(
                    {
                        "bbox": [gx1, gy1, gx2 - gx1, gy2 - gy1],
                        "class_id": 0,
                    }
                )

            trial_payload["frames"][str(frame_id)] = {
                "gt": gt_list,
                "pred": pred_list,
                "img_size": [int(w_img), int(h_img)],
            }

        out_json = output_dir / f"{trial_id}.json"
        with out_json.open("w", encoding="utf-8") as fh:
            json.dump(trial_payload, fh, indent=2)

    logger.info("Saved %d trial detection JSON files in %s", len(dataset), output_dir)
    return output_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLOv8 detector and/or export per-trial bounding boxes."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Path to trained YOLO weights (e.g. runs/detect/surgpose_yolov8m/weights/best.pt).",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=None,
        help="Optional path to YOLO data.yaml to run Ultralytics .val() metrics.",
    )
    parser.add_argument(
        "--val-split",
        type=str,
        default="test",
        help="Dataset split in data.yaml to evaluate when --data-yaml is provided (default: test).",
    )
    parser.add_argument(
        "--test-pkl",
        type=Path,
        default=None,
        help="Path to surgpose_test_clean_final.pkl to export per-trial JSON detections.",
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
        default=None,
        help="Output folder for per-trial detection JSONs (required with --test-pkl).",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Inference confidence threshold (default: 0.25).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument("--device", type=str, default="0", help="CUDA device id or 'cpu' (default: '0').")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    if args.data_yaml is None and args.test_pkl is None:
        raise SystemExit("Provide at least one of --data-yaml (for metrics) or --test-pkl (for export).")

    if args.data_yaml is not None:
        evaluate_yolo(
            weights_path=args.weights,
            data_yaml=args.data_yaml,
            split=args.val_split,
            imgsz=args.imgsz,
            device=args.device,
        )

    if args.test_pkl is not None:
        if args.output_dir is None:
            raise SystemExit("--output-dir is required when exporting detections with --test-pkl.")
        export_trial_detections(
            weights_path=args.weights,
            dataset_pkl=args.test_pkl,
            output_dir=args.output_dir,
            data_root=args.data_root,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
        )


if __name__ == "__main__":
    main()
