"""Simple object shapes (upright box / cylinder) and their projected silhouettes."""
from __future__ import annotations

import math

import cv2
import numpy as np

from geometry.camera import CameraModel
from geometry.planes import Plane


def footprint_radius(obj: dict) -> float:
    """Radius of the circle that contains the object's footprint (conservative)."""
    size = obj['size_m']
    if obj['shape'] == 'cylinder':
        return size[0] / 2.0
    return math.hypot(size[0], size[1]) / 2.0


def object_vertices(obj: dict, x: float, y: float, yaw: float, table: Plane, n_circle: int = 32) -> np.ndarray:
    """3D vertices of an upright object standing on the table (base frame)."""
    z0 = float(table.z_at(x, y))
    h = obj['height_m']
    if obj['shape'] == 'cylinder':
        r = obj['size_m'][0] / 2.0
        ang = np.linspace(0, 2 * math.pi, n_circle, endpoint=False)
        ring = np.c_[r * np.cos(ang), r * np.sin(ang)]
    else:
        w, d = obj['size_m']
        ring = np.array([[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]])
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    ring = ring @ rot.T + [x, y]
    bottom = np.c_[ring, np.full(len(ring), z0)]
    top = np.c_[ring, np.full(len(ring), z0 + h)]
    return np.vstack([bottom, top])


def object_center(obj: dict, x: float, y: float, table: Plane) -> np.ndarray:
    return np.array([x, y, float(table.z_at(x, y)) + obj['height_m'] / 2.0])


def silhouette_mask(camera: CameraModel, vertices: np.ndarray, scale: float = 1.0) -> np.ndarray | None:
    """Filled convex hull of projected vertices (uint8 mask at image size * scale); None if behind camera."""
    uv = camera.project(vertices)
    if np.isnan(uv).any():
        return None
    w, h = int(round(camera.width * scale)), int(round(camera.height * scale))
    mask = np.zeros((h, w), np.uint8)
    pts = (uv + 0.5) * scale - 0.5
    hull = cv2.convexHull(np.round(pts * 16).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1, lineType=cv2.LINE_8, shift=4)
    return mask


def projected_bbox(camera: CameraModel, vertices: np.ndarray) -> list[float] | None:
    uv = camera.project(vertices)
    if np.isnan(uv).any():
        return None
    return [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]


def visibility_masks(camera: CameraModel, placed: list[dict], table: Plane, scale: float = 0.5) -> dict:
    """For objects [{'obj': cfg, 'x','y','yaw'}], full and visible (not occluded by nearer objects) masks.

    Returns {id: {'full': mask, 'visible': mask, 'full_px', 'visible_px', 'occluded_fraction',
    'inside_fraction'}} with pixel counts at the given scale converted to full resolution.
    """
    center = camera.center_base
    items = []
    for p in placed:
        verts = object_vertices(p['obj'], p['x'], p['y'], p['yaw'], table)
        mask = silhouette_mask(camera, verts, scale)
        dist = float(np.linalg.norm(object_center(p['obj'], p['x'], p['y'], table) - center))
        items.append((p['obj']['id'], mask, dist, verts))
    out = {}
    for oid, mask, dist, verts in items:
        if mask is None:
            out[oid] = {'full': None, 'visible': None, 'full_px': 0, 'visible_px': 0,
                        'occluded_fraction': 1.0, 'inside_fraction': 0.0}
            continue
        visible = mask.copy()
        for other_id, other_mask, other_dist, _ in items:
            if other_id != oid and other_mask is not None and other_dist < dist:
                visible[other_mask > 0] = 0
        full_px = int(mask.sum()) / (scale * scale)
        vis_px = int(visible.sum()) / (scale * scale)
        # fraction of the projected hull inside the image (the mask is clipped by the image border)
        uv = camera.project(verts)
        area = abs(cv2.contourArea(cv2.convexHull(uv.astype(np.float32)))) or 1e-9
        inside = float(min(1.0, full_px / area))
        out[oid] = {'full': mask, 'visible': visible, 'full_px': full_px, 'visible_px': vis_px,
                    'occluded_fraction': float(1.0 - vis_px / full_px) if full_px > 0 else 1.0,
                    'inside_fraction': inside}
    return out
