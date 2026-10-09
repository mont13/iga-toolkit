"""Optional ToF support: depth aligned to the RGB camera (z-depth in mm, 0 = invalid).

Two uses:
  * point_from_depth: pixel + aligned depth -> 3D surface point in the robot frame;
  * estimate_top_height: robust height of the object's top surface around a pixel, so the
    centre-height plane can be computed without a ruler (centre = table + top_height / 2).
"""
from __future__ import annotations

import numpy as np

from geometry.camera import CameraModel
from geometry.planes import Plane


def depth_window(depth_mm: np.ndarray, u: float, v: float, radius: int = 4) -> np.ndarray:
    h, w = depth_mm.shape[:2]
    cu, cv = int(round(u)), int(round(v))
    u0, u1 = max(0, cu - radius), min(w, cu + radius + 1)
    v0, v1 = max(0, cv - radius), min(h, cv + radius + 1)
    if u0 >= u1 or v0 >= v1:
        return np.empty((0, 3))
    vv, uu = np.mgrid[v0:v1, u0:u1]
    z = depth_mm[v0:v1, u0:u1].astype(float)
    ok = (z > 0) & (z < 65535)
    return np.c_[uu[ok], vv[ok], z[ok] / 1000.0]


def point_from_depth(camera: CameraModel, depth_mm: np.ndarray, u: float, v: float, radius: int = 2) -> np.ndarray | None:
    """Median 3D surface point around (u, v), robot base frame; None if no valid depth."""
    win = depth_window(depth_mm, u, v, radius)
    if len(win) == 0:
        return None
    pts = camera.pixel_to_point_at_depth(win[:, :2], win[:, 2])
    return np.median(pts, axis=0)


def estimate_top_height(camera: CameraModel, depth_mm: np.ndarray, u: float, v: float, table: Plane,
                        radius: int = 20, min_points: int = 8, min_height_m: float = 0.005,
                        percentile: float = 95.0) -> dict:
    """Height of the object's top surface around (u, v): upper percentile of the heights of the
    object pixels (> min_height_m above the table) in a window about the object's projected size.
    (The pixel of the centre itself often sees a side face, not the top.)"""
    win = depth_window(depth_mm, u, v, radius)
    if len(win) < min_points:
        return {'ok': False, 'reason': 'not enough valid depth pixels', 'n': int(len(win))}
    pts = camera.pixel_to_point_at_depth(win[:, :2], win[:, 2])
    heights = table.signed_distance(pts)       # perpendicular height above the table
    obj = heights[heights > min_height_m]
    if len(obj) < min_points:
        return {'ok': False, 'reason': 'no object surface above the table near the point', 'n': int(len(obj))}
    top = float(np.percentile(obj, percentile))
    return {'ok': True, 'top_height_m': top, 'n': int(len(obj)),
            'spread_m': float(np.percentile(obj, 90) - np.percentile(obj, 10))}


def pixel_to_object_center_tof(camera: CameraModel, depth_mm: np.ndarray, uv, table: Plane) -> dict:
    """Centre estimate without known height: ToF top height -> plane at half height -> ray intersection."""
    u, v = float(uv[0]), float(uv[1])
    est = estimate_top_height(camera, depth_mm, u, v, table)
    if not est['ok']:
        return {'ok': False, 'reason': est['reason']}
    plane = table.shifted_up(est['top_height_m'] / 2.0)
    xyz = camera.pixel_to_plane(np.array([[u, v]]), plane)[0]
    return {'ok': bool(np.isfinite(xyz).all()), 'xyz_m': xyz.tolist(), 'top_height_m': est['top_height_m'],
            'n_depth_px': est['n']}
