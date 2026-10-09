"""Synthetic camera for tests: renders upright boxes/cylinders on a textured table.

Uses the same CameraModel as the real pipeline (OpenCV pixel convention: pixel centres at
integer coordinates), a perspective-correct z-buffer and flat shading. The static part
(textured background + textured table) is rendered once; each grab() draws the objects
returned by scene_fn(), then blur, optional image shift (simulated bumped camera) and noise.
Vertices are projected with the camera's distortion, face interiors are interpolated in the
image (fine for small faces; keep distortion small or zero in tests).
"""
from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np

from capture.cameras import Camera, intrinsics_record
from capture.frames import Frame
from common.util import mono, utc_now
from geometry.camera import CameraModel
from geometry.planes import Plane
from geometry.shapes import object_vertices

DEFAULT_COLOR = (90.0, 90.0, 90.0)
TABLE_COLOR = np.array([176.0, 181.0, 186.0], np.float32)   # BGR, light grey


def _rasterize(p: np.ndarray, zc: np.ndarray, zbuf: np.ndarray, attrs: np.ndarray | None = None):
    """Rasterize one triangle into zbuf (camera z). p: (3,2) pixels, zc: (3,) camera z, attrs: (3,k).

    Returns (slices, visible mask, interpolated attrs or None) or None if nothing is visible.
    """
    H, W = zbuf.shape
    if not np.isfinite(p).all() or (zc <= 1e-6).any():
        return None
    xmin = max(int(np.ceil(p[:, 0].min())), 0)
    xmax = min(int(np.floor(p[:, 0].max())), W - 1)
    ymin = max(int(np.ceil(p[:, 1].min())), 0)
    ymax = min(int(np.floor(p[:, 1].max())), H - 1)
    if xmin > xmax or ymin > ymax:
        return None
    (x0, y0), (x1, y1), (x2, y2) = p
    den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(den) < 1e-12:
        return None
    X, Y = np.meshgrid(np.arange(xmin, xmax + 1, dtype=np.float64), np.arange(ymin, ymax + 1, dtype=np.float64))
    l0 = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / den
    l1 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / den
    l2 = 1.0 - l0 - l1
    eps = -1e-9
    inside = (l0 >= eps) & (l1 >= eps) & (l2 >= eps)
    if not inside.any():
        return None
    w0, w1, w2 = l0 / zc[0], l1 / zc[1], l2 / zc[2]
    inv_z = w0 + w1 + w2
    with np.errstate(divide='ignore', invalid='ignore'):
        z = 1.0 / inv_z
    sl = (slice(ymin, ymax + 1), slice(xmin, xmax + 1))
    region = zbuf[sl]
    vis = inside & (z > 0) & (z < region)
    if not vis.any():
        return None
    region[vis] = z[vis]
    out_attrs = None
    if attrs is not None:
        out_attrs = (w0[..., None] * attrs[0] + w1[..., None] * attrs[1] + w2[..., None] * attrs[2]) / inv_z[..., None]
    return sl, vis, out_attrs


class SyntheticCamera(Camera):
    kind = 'synthetic'

    def __init__(self, camera_model: CameraModel, table: Plane, scene_fn: Callable[[], list[dict]],
                 noise_sigma: float = 1.5, blur_sigma: float = 0.6, seed: int = 0, with_depth: bool = True,
                 table_rect_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
                 table_grid: int = 16, n_circle: int = 32):
        super().__init__({'type': 'synthetic'})
        self.model = camera_model
        self.table = table
        self.scene_fn = scene_fn
        self.noise_sigma = float(noise_sigma)
        self.blur_sigma = float(blur_sigma)
        self.with_depth = bool(with_depth)
        self.n_circle = int(n_circle)
        self.shift_px: tuple[float, float] = (0.0, 0.0)
        self.frame_index = 0
        self._rng = np.random.default_rng(seed)
        self.table_rect_xy = table_rect_xy or self._default_table_rect()
        center = np.array([np.mean(self.table_rect_xy[0]), np.mean(self.table_rect_xy[1]), 0.0])
        center[2] = float(table.z_at(center[0], center[1]))
        to_cam = self.model.center_base - center
        light = to_cam / max(np.linalg.norm(to_cam), 1e-9) + np.array([0.0, 0.0, 1.0])
        self.light = light / np.linalg.norm(light)
        self._base, self._base_z = self._render_static(seed, table_grid)

    # -- static scene ----------------------------------------------------------------
    def _default_table_rect(self):
        m = self.model
        hit = m.pixel_to_plane(np.array([[m.K[0, 2], m.K[1, 2]]]), self.table)[0]
        if not np.isfinite(hit).all():
            return (0.0, 0.8), (-0.4, 0.4)
        return (hit[0] - 0.45, hit[0] + 0.45), (hit[1] - 0.35, hit[1] + 0.35)

    def _valid_vertices(self, pts: np.ndarray) -> np.ndarray:
        """Vertices in front of the camera and within 1.5x the field of view (distortion stays sane)."""
        c = self.model.to_camera(pts)
        z = c[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            xn, yn = c[:, 0] / z, c[:, 1] / z
        hx = 1.5 * max(self.model.K[0, 2], self.model.width - self.model.K[0, 2]) / self.model.K[0, 0]
        hy = 1.5 * max(self.model.K[1, 2], self.model.height - self.model.K[1, 2]) / self.model.K[1, 1]
        return (z > 1e-3) & (np.abs(xn) < hx) & (np.abs(yn) < hy)

    def _render_static(self, seed: int, grid: int):
        W, H = self.model.width, self.model.height
        rng = np.random.default_rng(seed + 7919)
        low = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 25)
        low *= 35.0 / max(float(low.std()), 1e-6)
        img = np.repeat((118.0 + low)[:, :, None], 3, axis=2).astype(np.float32)
        img *= np.array([0.96, 1.0, 1.04], np.float32)
        for _ in range(45):
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            w, h = int(rng.integers(W // 40, W // 8)), int(rng.integers(H // 40, H // 8))
            col = [float(v) for v in rng.integers(35, 225, 3)]
            cv2.rectangle(img, (x, y), (x + w, y + h), col, -1)
        mid = cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 2.0)
        img += (mid * (16.0 / max(float(mid.std()), 1e-6)))[:, :, None]
        zbuf = np.full((H, W), np.inf)
        txy = np.full((H, W, 2), np.nan, np.float32)
        (x0, x1), (y0, y1) = self.table_rect_xy
        xs, ys = np.linspace(x0, x1, grid + 1), np.linspace(y0, y1, grid + 1)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.c_[gx.ravel(), gy.ravel(), self.table.z_at(gx.ravel(), gy.ravel())]
        uv = self.model.project(pts)
        zc = self.model.to_camera(pts)[:, 2]
        ok = self._valid_vertices(pts)
        n = grid + 1
        for j in range(grid):
            for i in range(grid):
                a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
                for tri in ((a, b, c), (a, c, d)):
                    idx = list(tri)
                    if not ok[idx].all():
                        continue
                    res = _rasterize(uv[idx], zc[idx], zbuf, pts[idx, :2])
                    if res is not None:
                        sl, vis, attr = res
                        txy[sl][vis] = attr[vis]
        table = np.isfinite(zbuf)
        # Texture attached to the table (fixed in table coordinates, so it does not move with objects).
        tex = cv2.GaussianBlur(rng.standard_normal((512, 512)).astype(np.float32), (0, 0), 1.5)
        tex = tex * (9.0 / max(float(tex.std()), 1e-6))
        tex_low = cv2.GaussianBlur(rng.standard_normal((512, 512)).astype(np.float32), (0, 0), 20)
        tex += tex_low * (5.0 / max(float(tex_low.std()), 1e-6))
        mx = ((txy[:, :, 0] - x0) / (x1 - x0) * 511.0).astype(np.float32)
        my = ((txy[:, :, 1] - y0) / (y1 - y0) * 511.0).astype(np.float32)
        mx[~table], my[~table] = -1, -1
        shade = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img[table] = TABLE_COLOR + shade[table][:, None]
        return img, zbuf

    # -- objects --------------------------------------------------------------------
    def _draw_object(self, img: np.ndarray, zbuf: np.ndarray, placed: dict) -> None:
        obj = placed['obj']
        color = np.asarray(obj.get('color_bgr', DEFAULT_COLOR), np.float32)
        verts = object_vertices(obj, float(placed['x']), float(placed['y']), float(placed.get('yaw', 0.0)),
                                self.table, n_circle=self.n_circle)
        n = len(verts) // 2
        top_center = verts[n:].mean(axis=0)
        pts = np.vstack([verts, top_center])
        uv = self.model.project(pts)
        zc = self.model.to_camera(pts)[:, 2]
        centroid = verts.mean(axis=0)
        cam = self.model.center_base
        faces: list[tuple[list[int], list[int]]] = []   # (quad/triangle vertex ids for normal, triangles)
        for i in range(n):
            j = (i + 1) % n
            faces.append(([i, j, n + j, n + i], [[i, j, n + j], [i, n + j, n + i]]))
        top = 2 * n
        faces.append((list(range(n, 2 * n)), [[top, n + i, n + (i + 1) % n] for i in range(n)]))
        for ring, tris in faces:
            fp = pts[ring]
            fc = fp.mean(axis=0)
            normal = np.cross(fp[1] - fp[0], fp[2] - fp[0])
            norm = np.linalg.norm(normal)
            if norm < 1e-12:
                continue
            normal /= norm
            if normal @ (fc - centroid) < 0:
                normal = -normal
            if normal @ (cam - fc) <= 0:
                continue                      # back face
            shade = 0.35 + 0.65 * max(0.0, float(normal @ self.light))
            col = np.clip(color * shade, 0, 255)
            for tri in tris:
                res = _rasterize(uv[tri], zc[tri], zbuf)
                if res is not None:
                    sl, vis, _ = res
                    img[sl][vis] = col

    def render(self, placed: list[dict], noise: bool = True) -> Frame:
        img = self._base.copy()
        zbuf = self._base_z.copy()
        for p in placed:
            self._draw_object(img, zbuf, p)
        if self.blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), self.blur_sigma)
        dx, dy = (float(v) for v in self.shift_px)
        if dx or dy:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            size = (img.shape[1], img.shape[0])
            img = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            zbuf = cv2.warpAffine(zbuf.astype(np.float32), M, size, flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=float('inf')).astype(np.float64)
        if noise and self.noise_sigma > 0:
            img = img + self._rng.standard_normal(img.shape, dtype=np.float32) * self.noise_sigma
        rgb = np.clip(np.round(img), 0, 255).astype(np.uint8)
        depth = None
        if self.with_depth:
            finite = np.isfinite(zbuf)
            depth = np.zeros(zbuf.shape, np.uint16)
            depth[finite] = np.clip(np.round(zbuf[finite] * 1000.0), 1, 65534).astype(np.uint16)
        meta: dict[str, Any] = {'camera': 'synthetic', 'frame_index': self.frame_index, 'n_objects': len(placed),
                                'noise_sigma': self.noise_sigma if noise else 0.0, 'blur_sigma': self.blur_sigma,
                                'shift_px': [dx, dy]}
        self.frame_index += 1
        return Frame(rgb=rgb, depth_mm=None, depth_aligned_mm=depth, amplitude=None,
                     t_utc=utc_now(), t_mono=mono(), meta=meta)

    def grab(self) -> Frame:
        return self.render(list(self.scene_fn() or []))

    def intrinsics(self) -> dict:
        return intrinsics_record(self.model.K, self.model.dist, (self.model.width, self.model.height), 'synthetic')

    def info(self) -> dict:
        return {'kind': self.kind, 'image_size': [self.model.width, self.model.height],
                'table_rect_xy': [list(map(float, r)) for r in self.table_rect_xy],
                'noise_sigma': self.noise_sigma, 'blur_sigma': self.blur_sigma, 'shift_px': list(self.shift_px)}
