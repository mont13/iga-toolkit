"""Pinhole camera model in the robot base frame (OpenCV conventions).

Pixel convention: OpenCV, pixel centres at integer coordinates (u, v);
u to the right, v down. Camera frame: x right, y down, z forward.
Extrinsics: X_cam = R @ X_base + t   (R = Rodrigues(rvec)).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from common.util import read_json
from geometry.planes import Plane

CALIBRATION_SCHEMA = 'iga-toolkit/camera-calibration/v1'
INTRINSICS_SCHEMA = 'iga-toolkit/intrinsics/v1'


@dataclass
class CameraModel:
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    rvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tvec: np.ndarray = field(default_factory=lambda: np.zeros(3))
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float).reshape(3, 3)
        self.dist = np.asarray(self.dist if self.dist is not None else [], dtype=float).ravel()
        self.rvec = np.asarray(self.rvec, dtype=float).reshape(3)
        self.tvec = np.asarray(self.tvec, dtype=float).reshape(3)
        self.width, self.height = int(self.width), int(self.height)

    # --- pose -------------------------------------------------------------
    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def center_base(self) -> np.ndarray:
        """Camera optical centre in the robot base frame."""
        return -self.R.T @ self.tvec

    @property
    def T_base_from_cam(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R.T
        T[:3, 3] = self.center_base
        return T

    def with_pose(self, rvec, tvec) -> 'CameraModel':
        return CameraModel(self.K.copy(), self.dist.copy(), self.width, self.height,
                           np.asarray(rvec, float).reshape(3), np.asarray(tvec, float).reshape(3), dict(self.meta))

    @staticmethod
    def pose_from_T_base_to_cam(T_base_to_cam) -> tuple[np.ndarray, np.ndarray]:
        T = np.asarray(T_base_to_cam, dtype=float)
        return cv2.Rodrigues(T[:3, :3])[0].ravel(), T[:3, 3].copy()

    # --- projection --------------------------------------------------------
    def to_camera(self, points_base) -> np.ndarray:
        pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
        return pts @ self.R.T + self.tvec

    def project(self, points_base) -> np.ndarray:
        """Base-frame points (N,3) -> pixels (N,2). Points behind the camera give NaN."""
        pts = np.asarray(points_base, dtype=float).reshape(-1, 3)
        uv, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), self.rvec, self.tvec, self.K, self.dist)
        uv = uv.reshape(-1, 2)
        behind = self.to_camera(pts)[:, 2] <= 1e-9
        uv[behind] = np.nan
        return uv

    def undistort_normalized(self, uv) -> np.ndarray:
        """Pixels (N,2) -> ideal normalized coordinates (N,2), exact inverse of project()."""
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        xn = cv2.undistortPoints(uv.reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        if not np.any(self.dist):
            return xn
        # Gauss-Newton refinement so that project(normalized) == uv to ~1e-9 px for any distortion model.
        zero = np.zeros(3)
        for _ in range(8):
            pts = np.c_[xn, np.ones(len(xn))].reshape(-1, 1, 3)
            proj, jac = cv2.projectPoints(pts, zero, zero, self.K, self.dist)
            res = uv - proj.reshape(-1, 2)
            if np.max(np.abs(res)) < 1e-10:
                break
            jac = np.asarray(jac).reshape(len(xn), 2, -1)[:, :, 3:5]   # d(uv)/d(tx,ty) == d(uv)/d(x,y) at z=1
            step = np.linalg.solve(jac, res[:, :, None])[:, :, 0]
            xn = xn + step
        return xn

    def pixel_to_ray(self, uv) -> tuple[np.ndarray, np.ndarray]:
        """Pixels -> (origin (3,), unit directions (N,3)) in the base frame."""
        xn = self.undistort_normalized(uv)
        d_cam = np.c_[xn, np.ones(len(xn))]
        d_base = d_cam @ self.R            # == (R.T @ d_cam.T).T
        d_base /= np.linalg.norm(d_base, axis=1, keepdims=True)
        return self.center_base, d_base

    def pixel_to_plane(self, uv, plane: Plane) -> np.ndarray:
        """Intersect pixel rays with a plane. Returns (N,3); NaN where the ray misses (parallel/behind)."""
        origin, dirs = self.pixel_to_ray(uv)
        n = plane.n
        denom = dirs @ n
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (plane.d - origin @ n) / denom
        pts = origin + s[:, None] * dirs
        bad = (np.abs(denom) < 1e-12) | ~(s > 0)
        pts[bad] = np.nan
        return pts

    def pixel_to_point_at_depth(self, uv, depth_z_m) -> np.ndarray:
        """Pixel + z-depth along the optical axis (ToF aligned to this camera) -> base-frame point."""
        xn = self.undistort_normalized(uv)
        z = np.asarray(depth_z_m, dtype=float).reshape(-1)
        p_cam = np.c_[xn * z[:, None], z]
        return (p_cam - self.tvec) @ self.R      # R.T @ (p - t)

    def in_image(self, uv, margin: float = 0.0) -> np.ndarray:
        uv = np.asarray(uv, dtype=float).reshape(-1, 2)
        return ((uv[:, 0] >= -0.5 + margin) & (uv[:, 0] <= self.width - 0.5 - margin)
                & (uv[:, 1] >= -0.5 + margin) & (uv[:, 1] <= self.height - 0.5 - margin))

    # --- serialisation --------------------------------------------------------
    def to_dict(self) -> dict:
        T = self.T_base_from_cam
        return {'image_size': [self.width, self.height], 'K': self.K.tolist(), 'dist': self.dist.tolist(),
                'rvec': self.rvec.tolist(), 'tvec': self.tvec.tolist(), 'R_cam_from_base': self.R.tolist(),
                'T_base_from_cam': T.tolist(), 'camera_center_base_m': self.center_base.tolist(),
                'pixel_convention': 'OpenCV: pixel centres at integer (u, v); u right, v down'}

    @staticmethod
    def from_dict(data: dict) -> 'CameraModel':
        w, h = data['image_size']
        return CameraModel(np.asarray(data['K']), np.asarray(data.get('dist') or []), w, h,
                           np.asarray(data.get('rvec', [0, 0, 0])), np.asarray(data.get('tvec', [0, 0, 0])),
                           {k: data[k] for k in ('schema', 'status', 'intrinsics_source') if k in data})


def load_intrinsics(path: str | Path) -> dict:
    data = read_json(path)
    for key in ('K', 'image_size'):
        if key not in data:
            raise ValueError(f'{path}: intrinsics without {key}')
    return {'K': np.asarray(data['K'], float), 'dist': np.asarray(data.get('dist') or [], float),
            'width': int(data['image_size'][0]), 'height': int(data['image_size'][1]),
            'source': data.get('source'), 'raw': data}


def load_calibration(path: str | Path) -> tuple[CameraModel, dict]:
    """Calibration JSON written by calib/pointer_calibration.py -> (camera, full record)."""
    data = read_json(path)
    if data.get('schema') != CALIBRATION_SCHEMA:
        raise ValueError(f'{path}: not a camera calibration file ({data.get("schema")})')
    return CameraModel.from_dict(data), data


def table_plane_from_record(record: dict, fallback_z: float | None = None) -> Plane | None:
    if record.get('table_plane'):
        return Plane.from_dict(record['table_plane'])
    if fallback_z is not None:
        return Plane.horizontal(fallback_z)
    return None


def object_center_plane(table: Plane, height_m: float) -> Plane:
    """Plane through the centre of an upright object of the given height standing on the table."""
    return table.shifted_up(height_m / 2.0)


def pixel_to_object_center(camera: CameraModel, uv, table: Plane, height_m: float) -> np.ndarray:
    """Fixed rule of the plan (4.5): ray from the camera to the plane at the object's centre height."""
    return camera.pixel_to_plane(np.asarray(uv, float).reshape(-1, 2), object_center_plane(table, height_m))
