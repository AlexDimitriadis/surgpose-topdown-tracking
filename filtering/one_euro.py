"""Confidence-weighted Adaptive One Euro Filter for 2D surgical keypoint tracking.

Implements the Stage 3 temporal smoothing module from the HMSR paper:
    - High-confidence SimCC predictions prioritize low-latency responsiveness.
    - Low-confidence predictions increase filter "viscosity" (lower cutoff & beta)
      to suppress jitter and hold geometric tool structure during rapid motion blur
      or partial occlusions.
    - Filter state resets cleanly at trial boundaries while leaving raw keypoint
      confidence scores unmodified.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViscosityZone:
    """Confidence threshold zone mapping ``conf >= min_conf`` to ``(min_cutoff, beta)``."""

    min_conf: float
    min_cutoff: float
    beta: float


# Default step-based Confidence-Weighted Viscosity Zones from EvaluateSimCCand1EuroDynamic
DEFAULT_VISCOSITY_ZONES: tuple[ViscosityZone, ...] = (
    ViscosityZone(min_conf=0.85, min_cutoff=5.0, beta=1.0),     # Zone 1: High confidence (low latency)
    ViscosityZone(min_conf=0.65, min_cutoff=1.0, beta=0.1),     # Zone 2: Confident (standard smoothing)
    ViscosityZone(min_conf=0.50, min_cutoff=0.1, beta=0.01),    # Zone 3: Marginal (high viscosity transition)
    ViscosityZone(min_conf=0.00, min_cutoff=0.0001, beta=0.0),  # Zone 4: Low confidence (pseudo-hold)
)


class OneEuroFilter:
    """1D One Euro low-pass filter with speed-adaptive cutoff frequency."""

    def __init__(
        self,
        freq: float = 30.0,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
    ) -> None:
        if freq <= 0:
            raise ValueError(f"Sampling frequency must be positive, got {freq}")
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x_prev: float | None = None
        self.dx_prev: float = 0.0

    def reset(self) -> None:
        """Clear temporal filter state (call between independent video trials)."""
        self.x_prev = None
        self.dx_prev = 0.0

    def _alpha(self, cutoff: float) -> float:
        safe_cutoff = max(cutoff, 1e-8)
        tau = 1.0 / (2.0 * np.pi * safe_cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def filter(self, x: float) -> float:
        """Filter a single scalar observation ``x`` at the configured sampling rate."""
        x_val = float(x)
        if self.x_prev is None:
            self.x_prev = x_val
            self.dx_prev = 0.0
            return x_val

        dx = x_val - self.x_prev
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x_val + (1.0 - a) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


class AdaptivePoseOneEuroFilter:
    """Multi-keypoint 2D One Euro Filter with confidence-weighted parameter adaptation.

    Supported modes:
        - ``"zones"`` (default): Discrete confidence-weighted viscosity zones (HMSR paper).
        - ``"quadratic"``: Continuous ``conf**2`` interpolation across cutoff/beta ranges.
        - ``"linear"``: Continuous linear ``conf`` interpolation across cutoff/beta ranges.
        - ``"static"``: Constant ``static_min_cutoff`` and ``static_beta`` (standard 1-Euro).
    """

    def __init__(
        self,
        num_keypoints: int = 14,
        freq: float = 30.0,
        d_cutoff: float = 1.0,
        mode: str = "zones",
        zones: Sequence[ViscosityZone] = DEFAULT_VISCOSITY_ZONES,
        min_cutoff_range: tuple[float, float] = (0.01, 1.0),
        beta_range: tuple[float, float] = (0.0, 1.0),
        static_min_cutoff: float = 1.0,
        static_beta: float = 0.3,
    ) -> None:
        if mode not in ("zones", "quadratic", "linear", "static"):
            raise ValueError(f"Unsupported filter mode: {mode!r}")

        self.num_keypoints = num_keypoints
        self.freq = freq
        self.d_cutoff = d_cutoff
        self.mode = mode
        self.zones = tuple(sorted(zones, key=lambda z: z.min_conf, reverse=True))
        self.min_cutoff_range = min_cutoff_range
        self.beta_range = beta_range
        self.static_min_cutoff = static_min_cutoff
        self.static_beta = static_beta

        self._filters: list[tuple[OneEuroFilter, OneEuroFilter]] = [
            (
                OneEuroFilter(freq=freq, min_cutoff=static_min_cutoff, beta=static_beta, d_cutoff=d_cutoff),
                OneEuroFilter(freq=freq, min_cutoff=static_min_cutoff, beta=static_beta, d_cutoff=d_cutoff),
            )
            for _ in range(num_keypoints)
        ]

    def reset(self) -> None:
        """Reset all keypoint ``(x, y)`` filters at the start of a new sequence."""
        for fx, fy in self._filters:
            fx.reset()
            fy.reset()

    def _params_for_confidence(self, conf: float) -> tuple[float, float]:
        c = float(np.clip(conf, 0.0, 1.0))

        if self.mode == "static":
            return self.static_min_cutoff, self.static_beta

        if self.mode == "zones":
            for zone in self.zones:
                if c >= zone.min_conf:
                    return zone.min_cutoff, zone.beta
            last = self.zones[-1]
            return last.min_cutoff, last.beta

        weight = c * c if self.mode == "quadratic" else c
        mc0, mc1 = self.min_cutoff_range
        b0, b1 = self.beta_range
        return mc0 + weight * (mc1 - mc0), b0 + weight * (b1 - b0)

    def filter_frame(self, keypoints: np.ndarray) -> np.ndarray:
        """Filter a single frame's ``(K, 3)`` ``[x, y, score]`` array.

        Coordinates ``x`` and ``y`` are filtered causally; ``score`` is preserved raw.
        """
        kpts = np.asarray(keypoints, dtype=np.float64).reshape(self.num_keypoints, 3)
        smoothed = np.empty_like(kpts)

        for i in range(self.num_keypoints):
            raw_x, raw_y, conf = kpts[i]
            min_cutoff, beta = self._params_for_confidence(conf)

            fx, fy = self._filters[i]
            fx.min_cutoff = min_cutoff
            fx.beta = beta
            fy.min_cutoff = min_cutoff
            fy.beta = beta

            smoothed[i, 0] = fx.filter(raw_x)
            smoothed[i, 1] = fy.filter(raw_y)
            smoothed[i, 2] = conf

        return smoothed.astype(np.float32)

    def filter_sequence(self, sequence: np.ndarray) -> np.ndarray:
        """Reset state and filter a full single-trial ``(T, K, 3)`` trajectory."""
        seq = np.asarray(sequence, dtype=np.float32)
        if seq.ndim != 3 or seq.shape[1:] != (self.num_keypoints, 3):
            raise ValueError(
                f"Expected sequence shape (T, {self.num_keypoints}, 3), got {seq.shape}"
            )
        self.reset()
        out = np.empty_like(seq)
        for t in range(seq.shape[0]):
            out[t] = self.filter_frame(seq[t])
        return out


def _group_image_ids_by_trial(
    gt_coco: dict[str, Any],
    fallback_frames_per_trial: int = 1001,
) -> dict[str, list[int]]:
    """Group ordered ``image_id``s by trial using ``trial_id`` or parent path."""
    images = gt_coco.get("images", [])
    trials: dict[str, list[tuple[int, int]]] = {}

    for idx, img in enumerate(images):
        img_id = int(img["id"])
        if "trial_id" in img:
            t_key = str(img["trial_id"])
            f_order = int(img.get("frame_id", idx))
        else:
            # Fallback for legacy COCO JSONs: extract 6-digit trial folder from file_name
            parts = Path(img.get("file_name", "")).parts
            trial_candidates = [p for p in parts if len(p) == 6 and p.isdigit()]
            if trial_candidates:
                t_key = trial_candidates[-1]
            else:
                t_key = f"trial_{idx // fallback_frames_per_trial:02d}"
            f_order = idx
        trials.setdefault(t_key, []).append((f_order, img_id))

    grouped: dict[str, list[int]] = {}
    for t_key in sorted(trials.keys()):
        sorted_pairs = sorted(trials[t_key], key=lambda item: item[0])
        grouped[t_key] = [img_id for _, img_id in sorted_pairs]
    return grouped


def smooth_coco_predictions(
    predictions: list[dict[str, Any]],
    gt_coco: dict[str, Any],
    pose_filter: AdaptivePoseOneEuroFilter | None = None,
) -> list[dict[str, Any]]:
    """Apply trial-aware temporal smoothing to a list of COCO keypoint predictions.

    Resets the One Euro Filter state cleanly at the start of every trial so no state
    bleeds across separate surgical recordings.
    """
    if pose_filter is None:
        pose_filter = AdaptivePoseOneEuroFilter()

    pred_by_img: dict[int, dict[str, Any]] = {
        int(p["image_id"]): p for p in predictions
    }
    trial_groups = _group_image_ids_by_trial(gt_coco)

    smoothed_list: list[dict[str, Any]] = []
    for trial_id, img_ids in trial_groups.items():
        pose_filter.reset()
        for img_id in img_ids:
            pred = pred_by_img.get(img_id)
            if pred is None:
                continue
            kpts = np.asarray(pred["keypoints"], dtype=np.float32).reshape(
                pose_filter.num_keypoints, 3
            )
            smoothed_kpts = pose_filter.filter_frame(kpts)

            entry = dict(pred)
            entry["keypoints"] = smoothed_kpts.flatten().tolist()
            smoothed_list.append(entry)

    logger.info(
        "Smoothed %d frame predictions across %d trials (mode=%s).",
        len(smoothed_list),
        len(trial_groups),
        pose_filter.mode,
    )
    return smoothed_list


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply Stage 3 Adaptive One Euro Filter to COCO keypoint predictions."
    )
    parser.add_argument(
        "--gt-json",
        type=Path,
        required=True,
        help="Ground-truth / test COCO JSON (used to group frames sequentially by trial).",
    )
    parser.add_argument(
        "--pred-json",
        type=Path,
        required=True,
        help="Raw RTMPose COCO keypoint predictions JSON.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        required=True,
        help="Path where smoothed COCO keypoint predictions JSON will be written.",
    )
    parser.add_argument(
        "--mode",
        choices=("zones", "quadratic", "linear", "static"),
        default="zones",
        help="Confidence adaptation strategy (default: zones).",
    )
    parser.add_argument(
        "--freq",
        type=float,
        default=30.0,
        help="Video frame rate in Hz (default: 30.0).",
    )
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
    with args.pred_json.open("r", encoding="utf-8") as fh:
        raw_preds = json.load(fh)

    pose_filter = AdaptivePoseOneEuroFilter(freq=args.freq, mode=args.mode)
    smoothed = smooth_coco_predictions(raw_preds, gt_coco, pose_filter=pose_filter)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as fh:
        json.dump(smoothed, fh)
    logger.info("Saved smoothed predictions -> %s", args.output_json)


if __name__ == "__main__":
    main()
