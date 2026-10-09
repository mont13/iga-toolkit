"""Shared helpers for pipeline tests (offline mock robot and URSim)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from common.config import load_config
from geometry.planes import Plane

ROOT = Path(__file__).resolve().parents[1]


def write_cfg(base: str | Path, out: Path, **overrides) -> Path:
    data = yaml.safe_load(Path(base).read_text())
    for dotted, value in overrides.items():
        node = data
        keys = dotted.split('__')
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    out.write_text(yaml.safe_dump(data, sort_keys=False))
    return out


def synthetic_clicker(true_cam, noise_px: float, seed: int = 0):
    """Simulated operator: clicks the projection of the robot's actual pointer tip + Gaussian noise."""
    rng = np.random.default_rng(seed)
    log = []

    def click(img, title, hint, robot_xyz):
        uv = true_cam.project(np.asarray(robot_xyz, float)[None, :])[0] + rng.normal(0, noise_px, 2)
        log.append({'title': title, 'uv': uv.tolist(), 'robot_xyz': list(robot_xyz)})
        return float(uv[0]), float(uv[1])
    click.log = log
    return click


def calibration_camera(cfg_path: Path):
    """Synthetic camera without objects (for the calibration step) + its true model."""
    from capture.synthetic import SyntheticCamera
    from collect.world_sim import synthetic_camera_from_cfg
    cfg = load_config(cfg_path)
    true_cam = synthetic_camera_from_cfg(cfg)
    table = Plane.horizontal(cfg['table']['z_m'])
    return SyntheticCamera(true_cam, table, lambda: [], seed=1), true_cam
