"""Camera-to-robot calibration maths (no robot, no GUI): solvePnP from pointer-tip positions
(robot TCP, metres, base frame) and the clicked tip pixels; residuals; check-point errors in mm.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from geometry.camera import CameraModel
from geometry.planes import Plane


def solve_pnp(obj_pts, img_pts, K, dist) -> dict:
    obj = np.asarray(obj_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img_pts, dtype=np.float64).reshape(-1, 2)
    if len(obj) < 6:
        raise ValueError('calibration needs at least 6 points')
    K = np.asarray(K, float)
    dist = np.asarray(dist, float)
    candidates = []
    for flag in (getattr(cv2, 'SOLVEPNP_SQPNP', None), cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE):
        if flag is None:
            continue
        try:
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        res = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        z_cam = (cv2.Rodrigues(rvec)[0] @ obj.T + tvec.reshape(3, 1))[2]
        if np.all(z_cam > 0):
            candidates.append((float(np.sqrt(np.mean(res ** 2))), rvec.ravel(), tvec.ravel(), res, flag))
    if not candidates:
        raise RuntimeError('solvePnP failed (points degenerate or clicks wrong)')
    rms, rvec, tvec, res, flag = min(candidates, key=lambda c: c[0])
    return {'rvec': rvec, 'tvec': tvec, 'residuals_px': res, 'rms_px': rms, 'max_px': float(res.max()),
            'method': int(flag)}


def check_errors(camera: CameraModel, img_pts, robot_pts) -> list[dict]:
    """Back-project the clicked pixel onto the horizontal plane at the robot's z; compare in xy."""
    out = []
    for uv, xyz in zip(np.asarray(img_pts, float).reshape(-1, 2), np.asarray(robot_pts, float).reshape(-1, 3)):
        hit = camera.pixel_to_plane(uv[None, :], Plane.horizontal(xyz[2]))[0]
        reproj = camera.project(xyz[None, :])[0]
        out.append({'robot_xyz_m': xyz.tolist(), 'clicked_px': uv.tolist(), 'backprojected_xyz_m': hit.tolist(),
                    'error_mm': float(1000 * math.hypot(hit[0] - xyz[0], hit[1] - xyz[1])),
                    'reprojection_px': float(np.linalg.norm(reproj - uv))})
    return out


def fit_table(points) -> tuple[Plane, list[float]]:
    pts = np.asarray(points, float).reshape(-1, 3)
    plane = Plane.from_points(pts)
    res = (plane.signed_distance(pts) * 1000).tolist()
    return plane, res


def default_points(cfg: dict, table: Plane) -> tuple[list, list]:
    """8 calibration + 2 check pointer-tip positions spread over the workspace.

    4 low (just above the table) at the inset corners, 4 high at the inset edge midpoints
    (non-coplanar set), 2 checks at mid height inside the workspace.
    """
    c = cfg['calibration']
    if c.get('points_xyz_m') and c.get('check_points_xyz_m'):
        return [list(map(float, p)) for p in c['points_xyz_m']], [list(map(float, p)) for p in c['check_points_xyz_m']]
    ws = cfg['workspace']
    x0, x1 = ws['x_m']
    y0, y1 = ws['y_m']
    m = float(ws['edge_margin_m'])
    xa, xb, ya, yb = x0 + m, x1 - m, y0 + m, y1 - m
    xm, ym = (xa + xb) / 2, (ya + yb) / 2
    low = float(c['low_above_table_m'])
    high = float(c['high_above_table_m'])

    def at(x, y, dz):
        return [x, y, float(table.z_at(x, y)) + dz]
    pts = [at(xa, ya, low), at(xb, ya, low), at(xb, yb, low), at(xa, yb, low),
           at(xm, ya, high), at(xb, ym, high), at(xm, yb, high), at(xa, ym, high)]
    checks = [at(xa + (xb - xa) / 3, ym - (yb - ya) / 6, (low + high) / 2),
              at(xa + 2 * (xb - xa) / 3, ym + (yb - ya) / 6, (low + high) / 4)]
    return pts, checks
