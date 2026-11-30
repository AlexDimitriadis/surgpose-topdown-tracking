"""Stereo camera calibration, DLT triangulation, 2D<->3D ray projection, and Kabsch SVD.

Implements the geometric solvers for the stereo 3D surgical tool tracking
extension on SurgPose:
    - Parsing ``StereoCalibrationDVRK.ini`` (intrinsics ``K``, radial/tangential
      distortion ``kc_0..kc_4``, extrinsics ``R, t``, and projection matrix ``P = K[R|t]``).
    - Lens undistortion + linear DLT stereo triangulation into 3D camera space (meters).
    - Forward 3D->2D projection and single-view 2D->3D back-projection at known depth ``Z``
      used by the ``cross_cam_3d`` stereo rescue module.
    - Closed-form Kabsch / SVD rigid point-set registration (``solve_rigid_transform``)
      aligning stereo camera coordinates to the dVRK robot frame (``PSM1`` / ``PSM3``).
"""

from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraCalibration:
    """Calibrated single-camera intrinsics, distortion coefficients, and 3x4 projection matrix.

    Supports tuple unpacking ``K, dist, P = cam`` for backward compatibility with notebook code.
    """

    K: np.ndarray     # (3, 3) intrinsic matrix (pixels)
    dist: np.ndarray  # (5,) distortion coefficients [kc_0 .. kc_4]
    R: np.ndarray     # (3, 3) rotation matrix
    t: np.ndarray     # (3, 1) translation vector (mm)
    P: np.ndarray     # (3, 4) projection matrix P = K @ [R | t]

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self.K
        yield self.dist
        yield self.P

    def __getitem__(self, idx: int) -> np.ndarray:
        return (self.K, self.dist, self.P)[idx]


def _unpack_cam(
    cam: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(cam, CameraCalibration):
        return cam.K, cam.dist, cam.P
    return cam[0], cam[1], cam[2]


def load_stereo_config(
    config_path: Path | str,
) -> tuple[CameraCalibration, CameraCalibration]:
    """Parse ``StereoCalibrationDVRK.ini`` into left and right ``CameraCalibration`` objects."""
    ini_path = Path(config_path)
    if not ini_path.is_file():
        raise FileNotFoundError(f"Stereo calibration INI not found: {ini_path}")

    config = configparser.ConfigParser()
    config.read(ini_path, encoding="utf-8")

    def _parse_section(section_name: str) -> CameraCalibration:
        if not config.has_section(section_name):
            raise KeyError(f"Missing [{section_name}] section in {ini_path}")
        p = dict(config.items(section_name))
        K = np.array(
            [
                [float(p["fc_x"]), 0.0, float(p["cc_x"])],
                [0.0, float(p["fc_y"]), float(p["cc_y"])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        R = np.array(
            [
                [float(p["r_0"]), float(p["r_1"]), float(p["r_2"])],
                [float(p["r_3"]), float(p["r_4"]), float(p["r_5"])],
                [float(p["r_6"]), float(p["r_7"]), float(p["r_8"])],
            ],
            dtype=np.float64,
        )
        t = np.array(
            [[float(p["t_0"])], [float(p["t_1"])], [float(p["t_2"])]],
            dtype=np.float64,
        )
        dist = np.array([float(p[f"kc_{i}"]) for i in range(5)], dtype=np.float64)
        P = K @ np.hstack((R, t))
        return CameraCalibration(K=K, dist=dist, R=R, t=t, P=P)

    return _parse_section("StereoLeft"), _parse_section("StereoRight")


def triangulate_point(
    pt_l: np.ndarray,
    pt_r: np.ndarray,
    cam_params_l: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    cam_params_r: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Undistort a stereo 2D pixel pair and triangulate into 3D camera coordinates (meters).

    Args:
        pt_l: Left camera ``[u, v]`` pixel coordinates.
        pt_r: Right camera ``[u, v]`` pixel coordinates.
        cam_params_l: Left camera calibration ``(K_l, dist_l, P_l)``.
        cam_params_r: Right camera calibration ``(K_r, dist_r, P_r)``.

    Returns:
        ``(3,)`` float64 array ``[X, Y, Z]`` in camera space, expressed in **meters**.
    """
    K_l, dist_l, P_l = _unpack_cam(cam_params_l)
    K_r, dist_r, P_r = _unpack_cam(cam_params_r)

    u_l = cv2.undistortPoints(
        np.asarray(pt_l, dtype=np.float32).reshape(-1, 1, 2), K_l, dist_l, P=K_l
    )
    u_r = cv2.undistortPoints(
        np.asarray(pt_r, dtype=np.float32).reshape(-1, 1, 2), K_r, dist_r, P=K_r
    )

    p4d = cv2.triangulatePoints(P_l, P_r, u_l.T, u_r.T)
    # Convert homogeneous coordinates to Euclidean and scale mm -> meters
    p_cam_meters = (p4d[:3] / p4d[3]).flatten().astype(np.float64) / 1000.0
    return p_cam_meters


def forward_project_to_2d(P_3d_mm: np.ndarray, P_matrix: np.ndarray) -> np.ndarray:
    """Project a 3D camera-space point (in **millimeters**) to 2D pixel ``[u, v]``."""
    P_homog = np.array(
        [float(P_3d_mm[0]), float(P_3d_mm[1]), float(P_3d_mm[2]), 1.0],
        dtype=np.float64,
    )
    p_2d_homog = P_matrix @ P_homog
    u = p_2d_homog[0] / p_2d_homog[2]
    v = p_2d_homog[1] / p_2d_homog[2]
    return np.array([u, v], dtype=np.float64)


def back_project_to_3d(
    kp_uv: np.ndarray,
    Z_mm: float,
    P_matrix: np.ndarray,
) -> np.ndarray:
    """Back-project a 2D pixel ``[u, v]`` onto known depth plane ``Z_mm`` via ``P_matrix``.

    Solves the exact 2x2 linear ray-plane intersection system ``A @ [X, Y]^T = B``
    derived from ``s * [u, v, 1]^T = P_matrix @ [X, Y, Z_mm, 1]^T``.

    Returns:
        ``(3,)`` float64 array ``[X, Y, Z_mm]`` in camera space (**millimeters**).
    """
    u, v = float(kp_uv[0]), float(kp_uv[1])
    p11, p12, p13, p14 = P_matrix[0, :]
    p21, p22, p23, p24 = P_matrix[1, :]
    p31, p32, p33, p34 = P_matrix[2, :]

    A = np.array(
        [
            [p31 * u - p11, p32 * u - p12],
            [p31 * v - p21, p32 * v - p22],
        ],
        dtype=np.float64,
    )
    B = np.array(
        [
            p13 * Z_mm + p14 - p33 * u * Z_mm - p34 * u,
            p23 * Z_mm + p24 - p33 * v * Z_mm - p34 * v,
        ],
        dtype=np.float64,
    )
    xy = np.linalg.solve(A, B)
    return np.array([xy[0], xy[1], float(Z_mm)], dtype=np.float64)


def solve_rigid_transform(
    pts_cam: np.ndarray,
    pts_robot: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid 3D registration ``(R, t)`` from camera to robot space via Kabsch SVD.

    Args:
        pts_cam: ``(N, 3)`` array of 3D points in camera coordinates (meters).
        pts_robot: ``(N, 3)`` array of corresponding 3D points in robot coordinates (meters).

    Returns:
        ``(R, t)`` where ``R`` has shape ``(3, 3)`` (``det(R) == +1``) and ``t`` has shape ``(3, 1)``.
    """
    cam_arr = np.asarray(pts_cam, dtype=np.float64)
    rob_arr = np.asarray(pts_robot, dtype=np.float64)
    if cam_arr.shape != rob_arr.shape or cam_arr.ndim != 2 or cam_arr.shape[1] != 3:
        raise ValueError(
            f"Expected matching (N, 3) point arrays, got {cam_arr.shape} and {rob_arr.shape}"
        )
    if cam_arr.shape[0] < 3:
        raise ValueError(
            f"At least 3 point correspondences are required, got {cam_arr.shape[0]}"
        )

    centroid_cam = np.mean(cam_arr, axis=0)
    centroid_robot = np.mean(rob_arr, axis=0)

    cam_centered = cam_arr - centroid_cam
    robot_centered = rob_arr - centroid_robot

    H = cam_centered.T @ robot_centered
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Enforce right-handed rotation (prevent reflection)
    if np.linalg.det(R) < 0:
        Vt = Vt.copy()
        Vt[2, :] *= -1.0
        R = Vt.T @ U.T

    t = centroid_robot - (R @ centroid_cam)
    return R, t.reshape(3, 1)


def is_valid_gt_keypoint(val: Any) -> bool:
    """Return True if a raw SurgPose YAML keypoint entry has valid ``[x, y]`` coordinates.

    Handles ``None`` entries and malformed 1-element placeholders (e.g. ``[-1]`` for Joint 10
    in right-camera YAML files of Trials 000031-000033).
    """
    if val is None or not hasattr(val, "__len__") or len(val) < 2:
        return False
    return float(val[0]) >= 0.0 and float(val[1]) >= 0.0


def calibrate_trial_spatial_transform(
    kp_gt_l: dict[Any, Any],
    kp_gt_r: dict[Any, Any],
    gt_pose: dict[Any, Any],
    cam_params_l: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    cam_params_r: CameraCalibration | tuple[np.ndarray, np.ndarray, np.ndarray],
    jid: int = 3,
    arm_name: str = "PSM1",
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrate per-trial camera-to-robot rigid transform ``(TRIAL_R, TRIAL_t)``.

    Triangulates valid ground-truth stereo keypoints for joint ``jid`` (1-indexed: ``3`` for
    ``PSM1``, ``10`` for ``PSM3``) and aligns them to ``api_cp_data.yaml`` Cartesian positions.
    """
    gt_cam_3d: list[np.ndarray] = []
    gt_robot_3d: list[np.ndarray] = []

    all_frames = set(kp_gt_l.keys()) | set(gt_pose.keys())
    frame_indices = sorted(int(f) for f in all_frames)

    for f in frame_indices:
        sid = str(f)
        g_kp_l = kp_gt_l.get(f) or kp_gt_l.get(sid)
        g_kp_r = kp_gt_r.get(f) or kp_gt_r.get(sid)
        g_pose = gt_pose.get(f) or gt_pose.get(sid)

        if not (g_kp_l and g_kp_r and g_pose):
            continue
        if jid not in g_kp_l or jid not in g_kp_r or arm_name not in g_pose:
            continue

        val_l = g_kp_l[jid]
        val_r = g_kp_r[jid]
        if val_l is None or val_r is None:
            continue
        if len(val_l) < 2 or len(val_r) < 2:
            continue

        pt_l = np.asarray(val_l[:2], dtype=np.float64)
        pt_r = np.asarray(val_r[:2], dtype=np.float64)
        p_robot = np.asarray(g_pose[arm_name]["t"], dtype=np.float64).reshape(3)
        p_cam = triangulate_point(pt_l, pt_r, cam_params_l, cam_params_r)

        gt_cam_3d.append(p_cam)
        gt_robot_3d.append(p_robot)

    if len(gt_cam_3d) < 3:
        raise ValueError(
            f"Spatial calibration failed for {arm_name} (joint {jid}): "
            f"only {len(gt_cam_3d)} valid stereo GT frames found."
        )

    return solve_rigid_transform(np.asarray(gt_cam_3d), np.asarray(gt_robot_3d))
