"""Extract left/right video frames from the raw SurgPose dataset.

Expected raw SurgPose directory layout:
    <data_root>/
        000000/
            regular/
                left_video.mp4
                right_video.mp4
            keypoints_left.yaml
            keypoints_right.yaml
            api_cp_data.yaml
        000001/
        ...
        000033/

Extracted frames are written to:
    <data_root>/<trial_id>/extracted_images/<camera>_frames/frame-XXXXXX.color.png
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Iterable, Sequence

import cv2
from tqdm import tqdm

logger = logging.getLogger(__name__)

DEFAULT_FPS = 30.0
DEFAULT_START_TRIAL = 0
DEFAULT_END_TRIAL = 33  # Inclusive: trials 000000 through 000033


def extract_video_frames(
    video_path: Path,
    output_dir: Path,
    desired_fps: float = DEFAULT_FPS,
    start_frame: int = 0,
    end_frame: int = -1,
    overwrite: bool = False,
    show_progress: bool = True,
) -> int:
    """Extract frames from a single video file into ``output_dir``.

    Args:
        video_path: Path to the input ``.mp4`` video file.
        output_dir: Directory where ``frame-XXXXXX.color.png`` images are saved.
        desired_fps: Target sampling frame rate (must be 30 FPS for SurgPose).
        start_frame: First video frame index (0-based) to consider.
        end_frame: Stop when reaching this frame index (exclusive); ``-1`` reads all.
        overwrite: Re-extract even if ``output_dir`` already contains PNG frames.
        show_progress: Show a ``tqdm`` progress bar while reading frames.

    Returns:
        Number of frames written (or existing frames if skipped).
    """
    if desired_fps <= 0:
        raise ValueError(f"desired_fps must be positive, got {desired_fps}.")

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    existing_pngs = list(output_dir.glob("frame-*.color.png"))
    if existing_pngs and not overwrite:
        logger.info(
            "Skipping %s (%d frames already exist in %s; pass --overwrite to re-extract).",
            video_path.name,
            len(existing_pngs),
            output_dir,
        )
        return len(existing_pngs)

    vidcap = cv2.VideoCapture(str(video_path))
    if not vidcap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    try:
        native_fps = float(vidcap.get(cv2.CAP_PROP_FPS))
        total_frames_est = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))

        if native_fps <= 0:
            logger.warning(
                "Could not read native FPS for %s; defaulting frame_interval=1.",
                video_path,
            )
            frame_interval = 1
        elif native_fps < desired_fps:
            frame_interval = 1
            logger.warning(
                "Native FPS (%.2f) is lower than desired FPS (%.2f) for %s; saving every frame.",
                native_fps,
                desired_fps,
                video_path.name,
            )
        else:
            frame_interval = max(1, math.ceil(native_fps / desired_fps))

        total_to_read = (
            min(total_frames_est, end_frame)
            if (end_frame > 0 and total_frames_est > 0)
            else (total_frames_est if total_frames_est > 0 else None)
        )

        count = 0
        frames_saved = 0
        pbar = tqdm(
            total=total_to_read,
            desc=f"{video_path.parent.parent.name}/{video_path.name}",
            unit="frame",
            disable=not show_progress,
            leave=False,
        )

        try:
            while True:
                if end_frame > 0 and count >= end_frame:
                    break

                success, image = vidcap.read()
                if not success:
                    break

                if count >= start_frame and (count - start_frame) % frame_interval == 0:
                    frame_name = f"frame-{frames_saved:06d}.color.png"
                    out_file = output_dir / frame_name
                    if not cv2.imwrite(str(out_file), image):
                        raise IOError(f"Failed to write frame to {out_file}")
                    frames_saved += 1

                count += 1
                pbar.update(1)
        finally:
            pbar.close()

        logger.info(
            "Extracted %d frames (read %d, native %.2f FPS -> step %d) to %s",
            frames_saved,
            count,
            native_fps,
            frame_interval,
            output_dir,
        )
        return frames_saved
    finally:
        vidcap.release()


def extract_dataset_frames(
    data_root: Path,
    trial_ids: Iterable[int],
    cameras: Sequence[str] = ("left",),
    desired_fps: float = DEFAULT_FPS,
    start_frame: int = 0,
    end_frame: int = -1,
    overwrite: bool = False,
    show_progress: bool = True,
) -> dict[str, dict[str, int]]:
    """Extract frames across multiple SurgPose trials and camera streams.

    Returns:
        Summary mapping ``{trial_str: {camera: frames_count}}``.
    """
    summary: dict[str, dict[str, int]] = {}
    failed: list[tuple[str, str, str]] = []

    for trial_num in trial_ids:
        trial_str = f"{trial_num:06d}"
        trial_dir = data_root / trial_str
        if not trial_dir.is_dir():
            logger.warning("Trial directory not found, skipping: %s", trial_dir)
            continue

        summary[trial_str] = {}
        for cam in cameras:
            video_path = trial_dir / "regular" / f"{cam}_video.mp4"
            output_dir = trial_dir / "extracted_images" / f"{cam}_frames"
            try:
                n_frames = extract_video_frames(
                    video_path=video_path,
                    output_dir=output_dir,
                    desired_fps=desired_fps,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    overwrite=overwrite,
                    show_progress=show_progress,
                )
                summary[trial_str][cam] = n_frames
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed on trial %s (%s): %s", trial_str, cam, exc)
                failed.append((trial_str, cam, str(exc)))

    total_frames = sum(
        cam_count for cam_map in summary.values() for cam_count in cam_map.values()
    )
    logger.info(
        "Extraction finished: %d trials processed, %d total frames available, %d failures.",
        len(summary),
        total_frames,
        len(failed),
    )
    if failed:
        for trial_str, cam, msg in failed:
            logger.warning("  Failure [%s / %s]: %s", trial_str, cam, msg)

    return summary


def _parse_cameras(camera_arg: str) -> list[str]:
    if camera_arg == "both":
        return ["left", "right"]
    return [camera_arg]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract video frames from the SurgPose dataset."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to raw SurgPose Data/ directory containing 000000..000033 folders.",
    )
    parser.add_argument(
        "--camera",
        choices=("left", "right", "both"),
        default="left",
        help="Which stereo camera stream(s) to extract (default: left).",
    )
    parser.add_argument(
        "--start-trial",
        type=int,
        default=DEFAULT_START_TRIAL,
        help=f"First trial number, inclusive (default: {DEFAULT_START_TRIAL}).",
    )
    parser.add_argument(
        "--end-trial",
        type=int,
        default=DEFAULT_END_TRIAL,
        help=f"Last trial number, inclusive (default: {DEFAULT_END_TRIAL}).",
    )
    parser.add_argument(
        "--trials",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit list of trial IDs (e.g. --trials 0 31); overrides start/end.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"Desired extraction FPS (default: {DEFAULT_FPS}, required for SurgPose sync).",
    )
    parser.add_argument(
        "--start-frame",
        type=int,
        default=0,
        help="First frame index to extract per video (default: 0).",
    )
    parser.add_argument(
        "--end-frame",
        type=int,
        default=-1,
        help="Stop frame index (exclusive); -1 extracts full video (default: -1).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract frames even if output folders already contain images.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args(argv)
    trial_ids = (
        args.trials
        if args.trials is not None
        else range(args.start_trial, args.end_trial + 1)
    )
    cameras = _parse_cameras(args.camera)

    extract_dataset_frames(
        data_root=args.data_root,
        trial_ids=trial_ids,
        cameras=cameras,
        desired_fps=args.fps,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
        overwrite=args.overwrite,
        show_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
