"""Planes in the robot base frame: n . X = d (n unit, pointing up)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plane:
    normal: tuple[float, float, float]
    d: float

    @staticmethod
    def horizontal(z: float) -> 'Plane':
        return Plane((0.0, 0.0, 1.0), float(z))

    @staticmethod
    def from_points(points) -> 'Plane':
        """Least-squares plane through >= 3 points (SVD); normal oriented +z."""
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(pts) < 3:
            raise ValueError('plane needs at least 3 points')
        centroid = pts.mean(axis=0)
        _, sing, vt = np.linalg.svd(pts - centroid)
        if sing[1] < 1e-6:
            raise ValueError('points are (nearly) collinear')
        n = vt[2]
        if n[2] < 0:
            n = -n
        n = n / np.linalg.norm(n)
        return Plane(tuple(float(v) for v in n), float(n @ centroid))

    @staticmethod
    def from_dict(data: dict) -> 'Plane':
        n = np.asarray(data['normal'], dtype=float)
        norm = np.linalg.norm(n)
        return Plane(tuple(float(v) for v in n / norm), float(data['d']) / norm)

    def to_dict(self) -> dict:
        return {'normal': list(self.normal), 'd': self.d}

    @property
    def n(self) -> np.ndarray:
        return np.asarray(self.normal, dtype=float)

    def z_at(self, x, y):
        """Height of the plane above (x, y)."""
        nx, ny, nz = self.normal
        if abs(nz) < 1e-9:
            raise ValueError('vertical plane has no z(x, y)')
        return (self.d - nx * np.asarray(x) - ny * np.asarray(y)) / nz

    def shifted_up(self, dz: float) -> 'Plane':
        """The same plane moved vertically by dz (e.g. table -> object centre height)."""
        return Plane(self.normal, self.d + self.normal[2] * float(dz))

    def signed_distance(self, points) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return pts @ self.n - self.d

    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.normal[2], -1, 1))))
