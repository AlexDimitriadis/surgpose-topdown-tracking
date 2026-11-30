"""Consolidate raw SurgPose YAML annotations into clean pickle datasets.

Reads per-trial ``keypoints_<camera>.yaml`` (and optionally ``api_cp_data.yaml``)
and produces the standardized nested dictionary format used by the YOLOv8
detector, RTMPose/SimCC keypoint estimator, and temporal filtering evaluators:

    {
        "000000": {
            0: {
                "keypoints": np.ndarray((14, 3), dtype=float32),  # [x, y, vis]
                "image_path": "<path>/000000/extracted_images/left_frames/frame-000000.color.png",
                "dims": (1440, 986),
                "pose_3d": np.ndarray((14,), dtype=float32),      # optional: [t1, q1, t3, q3]
            },
            1: { ... },
            ...
        },
        ...
    }

Visibility convention (COCO / RTMPose):
    - ``0.0`` (with ``x=0.0, y=0.0``): missing / unlabeled / occluded at origin
    - ``2.0``: labeled and visible
"""

from __future__ import annotations

import argparse
import logging
import pickle
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)

# SurgPose dataset constants
TRAIN_TRIAL_RANGE = range(0, 20)   # 000000 to 000019 (20 trials)
TEST_TRIAL_RANGE = range(20, 34)   # 000020 to 000033 (14 trials)

DEFAULT_IMAGE_W = 1440
DEFAULT_IMAGE_H = 986
NUM_KEYPOINTS = 14                 # Keypoints 1..7 (PSM1) and 8..14 (PSM3)
BIMANUAL_INSTRUMENTS = ("PSM1", "PSM3")


def load_yaml_data(file_path: Path) -> dict[Any, Any] | None:
    """Safely load a YAML file and return its dictionary contents."""
    if not file_path.is_file():
        logger.warning("YAML file not found: %s", file_path)
        return None

    try:
        with file_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        if not isinstance(data, dict):
            logger.warning("YAML file %s is empty or not a mapping.", file_path)
            return None
        return data
    except yaml.YAMLError as exc:
        logger.error("Error parsing YAML %s: %s", file_path, exc)
        return None


def keypoints_dict_to_rtmpose(
    kp_dict: dict[Any, Any] | None,
    num_keypoints: int = NUM_KEYPOINTS,
) -> np.ndarray:
    """Convert raw 1-indexed SurgPose keypoint dict to ``(14, 3)`` ``[x, y, vis]``.

    Missing, ``NaN``, or ``(0, 0)`` coordinates are sanitized to ``[0.0, 0.0, 0.0]``.
    Valid coordinates are marked visible with ``visibility = 2.0``.
    """
    kpts = np.zeros((num_keypoints, 3), dtype=np.float32)
    if not kp_dict:
        return kpts

    for raw_id, coords in kp_dict.items():
        try:
            kp_id = int(raw_id)
        except (TypeError, ValueError):
            continue

        if not (1 <= kp_id <= num_keypoints) or coords is None or len(coords) < 2:
            continue

        x = float(coords[0])
        y = float(coords[1])
        if np.isnan(x) or np.isnan(y) or (x == 0.0 and y == 0.0):
            kpts[kp_id - 1] = (0.0, 0.0, 0.0)
        else:
            kpts[kp_id - 1] = (x, y, 2.0)

    return kpts


def preprocess_bimanual_pose(
    pose_data_raw: dict[str, Any] | None,
    instruments: Sequence[str] = BIMANUAL_INSTRUMENTS,
) -> np.ndarray:
    """Convert bimanual ``R`` (3x3) and ``t`` (3,) pose dict to a flat 14D array.

    Format: ``[tx_1, ty_1, tz_1, qx_1, qy_1, qz_1, qw_1, tx_3, ty_3, tz_3, qx_3, qy_3, qz_3, qw_3]``
    """
    pose_vector: list[float] = []
    if not pose_data_raw:
        return np.zeros(7 * len(instruments), dtype=np.float32)

    for inst in instruments:
        raw_pose = pose_data_raw.get(inst)
        if raw_pose is not None and "R" in raw_pose and "t" in raw_pose:
            r_mat = np.asarray(raw_pose["R"], dtype=np.float64).reshape((3, 3))
            t_vec = np.asarray(raw_pose["t"], dtype=np.float32).reshape((3,))
            quat_xyzw = Rotation.from_matrix(r_mat).as_quat().astype(np.float32)
            pose_vector.extend(t_vec.tolist())
            pose_vector.extend(quat_xyzw.tolist())
        else:
            logger.debug("Missing 3D pose for %s; filling 7D slot with zeros.", inst)
            pose_vector.extend([0.0] * 7)

    return np.asarray(pose_vector, dtype=np.float32)


def _lookup_frame_entry(mapping: dict[Any, Any], frame_id: int) -> Any:
    """Look up ``frame_id`` supporting both integer and string YAML keys."""
    if frame_id in mapping:
        return mapping[frame_id]
    str_id = str(frame_id)
    if str_id in mapping:
        return mapping[str_id]
    return None


def _detect_image_dims(
    image_path: Path,
    default_dims: tuple[int, int],
) -> tuple[int, int]:
    """Read image ``(width, height)`` if present on disk, otherwise return default."""
    if image_path.is_file():
        img = cv2.imread(str(image_path))
        if img is not None:
            h, w = img.shape[:2]
            return (w, h)
    return default_dims


def consolidate_trials(
    data_root: Path,
    trial_ids: Iterable[int],
    camera: str = "left",
    set_name: str = "DATASET",
    default_dims: tuple[int, int] = (DEFAULT_IMAGE_W, DEFAULT_IMAGE_H),
    include_3d_pose: bool = True,
    relative_paths: bool = False,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Consolidate a sequence of SurgPose trials into the clean RTMPose dictionary.

    Args:
        data_root: Path to raw SurgPose ``Data/`` folder.
        trial_ids: Trial numbers to include (e.g., ``range(0, 20)``).
        camera: ``"left"`` or ``"right"``.
        set_name: Label used in log messages (e.g., ``"TRAIN"`` or ``"TEST"``).
        default_dims: Fallback ``(width, height)`` when image files are not on disk.
        include_3d_pose: Parse ``api_cp_data.yaml`` into ``"pose_3d"`` when present.
        relative_paths: Store ``image_path`` relative to ``data_root`` for portability.

    Returns:
        Nested dictionary ``{trial_str: {int_frame_id: frame_dict}}``.
    """
    if camera not in ("left", "right"):
        raise ValueError(f"camera must be 'left' or 'right', got {camera!r}")

    trial_list = list(trial_ids)
    if not trial_list:
        return {}

    logger.info(
        "Consolidating %s (%s camera) | Trials %06d..%06d (%d trials)",
        set_name,
        camera,
        min(trial_list),
        max(trial_list),
        len(trial_list),
    )

    dataset: dict[str, dict[int, dict[str, Any]]] = {}

    for trial_num in trial_list:
        trial_str = f"{trial_num:06d}"
        trial_dir = data_root / trial_str

        kp_file = trial_dir / f"keypoints_{camera}.yaml"
        kd = load_yaml_data(kp_file)
        if kd is None:
            logger.warning("Skipping trial %s: missing/invalid %s", trial_str, kp_file)
            continue

        pd: dict[Any, Any] | None = None
        if include_3d_pose:
            poses_file = trial_dir / "api_cp_data.yaml"
            pd = load_yaml_data(poses_file)
            if pd is None:
                logger.warning(
                    "Trial %s: api_cp_data.yaml not found; proceeding with 2D keypoints only.",
                    trial_str,
                )

        # Collect numeric frame IDs in sorted order
        frame_ids_set: set[int] = set()
        for k in kd.keys():
            if str(k).isdigit():
                frame_ids_set.add(int(k))
        if pd is not None:
            for k in pd.keys():
                if str(k).isdigit():
                    frame_ids_set.add(int(k))

        sorted_frame_ids = sorted(frame_ids_set)
        frames_dir = trial_dir / "extracted_images" / f"{camera}_frames"

        # Detect actual resolution from the first frame of the trial if available
        trial_dims = default_dims
        if sorted_frame_ids:
            first_img = frames_dir / f"frame-{sorted_frame_ids[0]:06d}.color.png"
            trial_dims = _detect_image_dims(first_img, default_dims)
            if trial_dims != default_dims:
                logger.info(
                    "Trial %s: detected image resolution %s (differs from default %s).",
                    trial_str,
                    trial_dims,
                    default_dims,
                )

        trial_records: dict[int, dict[str, Any]] = {}
        for frame_id in sorted_frame_ids:
            kp_raw = _lookup_frame_entry(kd, frame_id)
            if kp_raw is None:
                continue

            pose_raw = _lookup_frame_entry(pd, frame_id) if pd is not None else None
            if pd is not None and pose_raw is None:
                # Match original behavior: skip frames missing synchronized pose entry
                logger.debug(
                    "Trial %s frame %d: missing pose entry in api_cp_data.yaml; skipping.",
                    trial_str,
                    frame_id,
                )
                continue

            img_abs = frames_dir / f"frame-{frame_id:06d}.color.png"
            stored_path = (
                str(img_abs.relative_to(data_root))
                if relative_paths
                else str(img_abs)
            )

            record: dict[str, Any] = {
                "keypoints": keypoints_dict_to_rtmpose(kp_raw),
                "image_path": stored_path,
                "dims": trial_dims,
            }
            if pd is not None and pose_raw is not None:
                record["pose_3d"] = preprocess_bimanual_pose(pose_raw)

            trial_records[frame_id] = record

        dataset[trial_str] = trial_records
        logger.info("  Trial %s: consolidated %d frames", trial_str, len(trial_records))

    total_frames = sum(len(t) for t in dataset.values())
    logger.info(
        "Completed %s (%s): %d trials, %d total frames.",
        set_name,
        camera,
        len(dataset),
        total_frames,
    )
    return dataset


def audit_dataset(
    dataset: dict[str, dict[int, dict[str, Any]]],
    data_root: Path | None = None,
    strict_images: bool = False,
) -> dict[str, int]:
    """Validate visibility flags, coordinate sanity, and image path existence.

    Raises ``ValueError`` if any ``(0, 0)`` keypoint has ``visibility > 0``, or if
    ``strict_images=True`` and any referenced image file is missing.
    """
    stats = {
        "trials": len(dataset),
        "frames": 0,
        "total_keypoints": 0,
        "visible_keypoints": 0,
        "hidden_at_origin": 0,
        "dangerous_visible_at_origin": 0,
        "suspicious_nonzero_hidden": 0,
        "missing_images": 0,
    }

    for trial_id in sorted(dataset.keys()):
        for frame_id, data in dataset[trial_id].items():
            stats["frames"] += 1
            kpts = np.asarray(data["keypoints"])
            stats["total_keypoints"] += len(kpts)

            at_origin = (kpts[:, 0] == 0.0) & (kpts[:, 1] == 0.0)
            visible = kpts[:, 2] > 0.0

            bad_origin = int(np.sum(at_origin & visible))
            stats["dangerous_visible_at_origin"] += bad_origin
            stats["hidden_at_origin"] += int(np.sum(at_origin & ~visible))
            stats["visible_keypoints"] += int(np.sum(visible))
            stats["suspicious_nonzero_hidden"] += int(np.sum(~at_origin & ~visible))

            if bad_origin > 0:
                logger.error(
                    "Visibility error in trial %s frame %d: %d point(s) at (0,0) with v > 0!",
                    trial_id,
                    frame_id,
                    bad_origin,
                )

            img_path = Path(data["image_path"])
            if not img_path.is_absolute() and data_root is not None:
                img_path = data_root / img_path
            if not img_path.is_file():
                stats["missing_images"] += 1

    logger.info(
        "Audit summary: %d trials | %d frames | %d visible kpts | %d hidden kpts | %d missing images",
        stats["trials"],
        stats["frames"],
        stats["visible_keypoints"],
        stats["hidden_at_origin"],
        stats["missing_images"],
    )

    if stats["dangerous_visible_at_origin"] > 0:
        raise ValueError(
            f"Dataset failed audit: {stats['dangerous_visible_at_origin']} keypoints at (0,0) marked visible."
        )
    if strict_images and stats["missing_images"] > 0:
        raise FileNotFoundError(
            f"Dataset failed image check: {stats['missing_images']} image files were not found."
        )
    if stats["missing_images"] > 0:
        logger.warning(
            "%d image paths were not found on disk (run extract_frames.py or remap data_root at load time).",
            stats["missing_images"],
        )

    return stats


def save_surgpose_pkl(
    dataset: dict[str, dict[int, dict[str, Any]]],
    output_path: Path,
) -> None:
    """Serialize a consolidated SurgPose dataset dictionary to a pickle file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as fh:
        pickle.dump(dataset, fh, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info("Saved dataset pickle -> %s", output_path)


def load_surgpose_pkl(
    pkl_path: Path,
    data_root: Path | None = None,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Load a SurgPose pickle file and optionally remap ``image_path`` to ``data_root``.

    Handles pickles originally generated on Google Colab or another machine by
    preserving the trailing ``<trial_id>/extracted_images/<cam>_frames/<file>.png``
    path segments under ``data_root``.
    """
    with Path(pkl_path).open("rb") as fh:
        dataset: dict[str, dict[int, dict[str, Any]]] = pickle.load(fh)

    if data_root is not None:
        data_root = Path(data_root)
        for trial_data in dataset.values():
            for frame_data in trial_data.values():
                raw_path = Path(frame_data["image_path"])
                parts = raw_path.parts
                if len(parts) >= 4:
                    remapped = data_root.joinpath(*parts[-4:])
                else:
                    remapped = data_root / raw_path
                frame_data["image_path"] = str(remapped)

    return dataset


def _default_pkl_filename(split: str, camera: str) -> str:
    if camera == "left":
        return f"surgpose_{split}_clean_final.pkl"
    return f"surgpose_{split}_{camera}_clean_final.pkl"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build clean SurgPose train/test pickle datasets from raw YAML files."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to raw SurgPose Data/ directory containing 000000..000033 folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where output .pkl files will be saved.",
    )
    parser.add_argument(
        "--splits",
        choices=("train", "test", "both"),
        default="both",
        help="Which dataset split(s) to build (default: both).",
    )
    parser.add_argument(
        "--camera",
        choices=("left", "right", "both"),
        default="left",
        help="Camera stream(s) to consolidate (default: left).",
    )
    parser.add_argument(
        "--image-width",
        type=int,
        default=DEFAULT_IMAGE_W,
        help=f"Fallback image width in pixels (default: {DEFAULT_IMAGE_W}).",
    )
    parser.add_argument(
        "--image-height",
        type=int,
        default=DEFAULT_IMAGE_H,
        help=f"Fallback image height in pixels (default: {DEFAULT_IMAGE_H}).",
    )
    parser.add_argument(
        "--no-3d-pose",
        action="store_true",
        help="Skip parsing api_cp_data.yaml 3D instrument poses.",
    )
    parser.add_argument(
        "--relative-paths",
        action="store_true",
        help="Store image paths relative to --data-root instead of absolute paths.",
    )
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Fail if any referenced frame PNG does not exist on disk.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)

    cameras = ["left", "right"] if args.camera == "both" else [args.camera]
    splits: list[tuple[str, range]] = []
    if args.splits in ("train", "both"):
        splits.append(("train", TRAIN_TRIAL_RANGE))
    if args.splits in ("test", "both"):
        splits.append(("test", TEST_TRIAL_RANGE))

    default_dims = (args.image_width, args.image_height)

    for cam in cameras:
        for split_name, trial_range in splits:
            dataset = consolidate_trials(
                data_root=args.data_root,
                trial_ids=trial_range,
                camera=cam,
                set_name=split_name.upper(),
                default_dims=default_dims,
                include_3d_pose=not args.no_3d_pose,
                relative_paths=args.relative_paths,
            )
            audit_dataset(
                dataset=dataset,
                data_root=args.data_root,
                strict_images=args.verify_images,
            )
            out_file = args.output_dir / _default_pkl_filename(split_name, cam)
            save_surgpose_pkl(dataset, out_file)


if __name__ == "__main__":
    main()
