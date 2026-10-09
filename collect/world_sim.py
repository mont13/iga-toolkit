"""Virtual world for tests without hardware: objects move with the (mock) gripper.

The gripper is mocked (there is none in URSim); its open/close events use the TCP pose
reported by the controller (URSim RTDE or MockBackend), so object positions in the world
come from the robot's own kinematics. A parallel-gripper close centres the object along
the closing axis, like the real gripper. Faults can be injected to test the stop logic.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from geometry.camera import CameraModel
from geometry.planes import Plane


def synthetic_camera_from_cfg(cfg: dict) -> CameraModel:
    s = cfg['camera'].get('synthetic') or {}
    w, h = s.get('size', [1280, 800])
    f = float(s.get('f_px', 900.0))
    origin = np.asarray(s.get('origin_m', [0.33, -0.62, 0.62]), float)
    aim = np.asarray(s.get('aim_m', [0.33, 0.0, 0.10]), float)
    fwd = (aim - origin) / np.linalg.norm(aim - origin)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    K = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    dist = np.asarray(s.get('dist', [0.0, 0.0, 0.0, 0.0, 0.0]), float)
    return CameraModel(K, dist, w, h, cv2.Rodrigues(R)[0].ravel(), -R @ origin, {'source': 'synthetic'})


class WorldSim:
    def __init__(self, cfg: dict, table: Plane, seed: int = 0, place_noise_m: float = 0.0003):
        self.cfg = cfg
        self.table = table
        self.objects = {o['id']: o for o in cfg['objects']}
        self.pos: dict[str, dict] = {}            # id -> {'x','y','yaw','where'}
        self.held: dict | None = None             # {'id', 'off_u', 'off_w', 'rho'}
        self.rng = np.random.default_rng(seed)
        self.place_noise = place_noise_m
        self.inject: dict = {}                    # e.g. {'drop_on_place': 'red_box'} -> next release falls over
        self.log: list[dict] = []
        self.closing_offset = math.radians(float(cfg['gripper']['closing_axis_deg']))
        self.base_rot = Rotation.from_rotvec(cfg['robot']['tool_down_rotvec'])

    # --- operator actions ---------------------------------------------------------------
    def operator_insert(self, oid: str, x: float, y: float, sloppy_m: float = 0.008) -> None:
        dx, dy = self.rng.uniform(-sloppy_m, sloppy_m, 2)
        yaw = float(self.rng.uniform(-0.15, 0.15)) if self.objects[oid]['shape'] == 'box' else 0.0
        self.pos[oid] = {'x': x + dx, 'y': y + dy, 'yaw': yaw, 'where': 'table'}

    def operator_remove_all(self) -> None:
        self.pos.clear()
        self.held = None

    # --- gripper -------------------------------------------------------------------------
    def _tcp(self, state: dict) -> tuple[float, float, float, float]:
        p = state['actual_TCP_pose']
        rot = Rotation.from_rotvec(p[3:]) * self.base_rot.inv()
        yaw = float(rot.as_euler('zyx')[0])
        return p[0], p[1], p[2], yaw + self.closing_offset

    def on_gripper(self, action: str, state: dict) -> int:
        x, y, z, alpha = self._tcp(state)
        c, s = math.cos(alpha), math.sin(alpha)
        if action == 'close':
            if self.held is not None:
                return 2
            opening = float(self.cfg['gripper']['max_opening_m'])
            for oid, p in self.pos.items():
                obj = self.objects[oid]
                dx, dy = p['x'] - x, p['y'] - y
                u, w = dx * c + dy * s, -dx * s + dy * c
                z0 = float(self.table.z_at(p['x'], p['y']))
                half = obj['size_m'][0] / 2 if obj['shape'] == 'cylinder' else max(obj['size_m']) / 2
                if abs(u) <= opening / 2 - half + 1e-9 and abs(w) <= 0.012 and z0 < z < z0 + obj['height_m']:
                    rho = 0.0
                    if obj['shape'] == 'box':
                        d = (alpha - p['yaw']) % math.pi
                        rho = 0.0 if min(d, math.pi - d) < math.pi / 4 else math.pi / 2
                    # closing centres the object along the closing axis; box squares up to the fingers
                    self.held = {'id': oid, 'off_w': w, 'rho': rho}
                    del self.pos[oid]
                    self.log.append({'event': 'grasp', 'id': oid, 'u_mm': u * 1000, 'w_mm': w * 1000})
                    return 2
            self.log.append({'event': 'grasp_empty', 'tcp': [x, y, z]})
            return 3
        if action == 'open':
            if self.held is not None:
                oid = self.held['id']
                ox = x + self.held['off_w'] * -s
                oy = y + self.held['off_w'] * c
                nx, ny = self.rng.normal(0, self.place_noise, 2)
                yaw = (alpha - self.held['rho']) % math.pi if self.objects[oid]['shape'] == 'box' else 0.0
                where = 'table'
                if self.inject.get('drop_on_place') == oid:
                    ox, oy, where = ox + 0.06, oy + 0.02, 'table'
                    self.inject.pop('drop_on_place')
                    self.log.append({'event': 'injected_drop', 'id': oid})
                self.pos[oid] = {'x': ox + nx, 'y': oy + ny, 'yaw': yaw, 'where': where}
                self.held = None
            return 3
        return 3

    def placed(self) -> list[dict]:
        return [{'obj': self.objects[oid], 'x': p['x'], 'y': p['y'], 'yaw': p['yaw']} for oid, p in self.pos.items()]
