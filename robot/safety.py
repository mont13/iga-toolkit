"""Software safety checks applied to EVERY motion command before it is sent.

This is not a safety function in the sense of the robot's safety system: the reduced
mode, safety planes and the emergency stop button on the robot stay the primary
protection. These checks stop obviously wrong commands (out of workspace, too low,
too fast, tilted tool) before they reach the controller.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

from common.config import HARD_CAPS
from geometry.planes import Plane


class SafetyError(RuntimeError):
    pass


class SafetyGuard:
    def __init__(self, cfg: dict, table: Plane | None):
        self.cfg = cfg
        self.table = table
        box = cfg['safety']['motion_box_m']
        self.box = {k: tuple(box[k]) for k in ('x', 'y', 'z')} if box.get('x') else None
        self.min_above_table = float(cfg['safety']['min_tcp_above_table_m'])
        self.max_tilt = math.radians(float(cfg['robot']['max_tilt_deg']))
        self.home_q = cfg['robot'].get('home_q_rad')
        self.extra_joint_targets: list[list[float]] = [q for q in [cfg['robot'].get('ready_q_rad')] if q is not None]
        self.camera_center = None           # set by tools that know the calibration (path keeps away from it)
        ws = cfg['workspace']
        self.ws = (tuple(ws['x_m']), tuple(ws['y_m'])) if ws.get('x_m') and ws.get('y_m') else None
        self.max_obj_h = max((o['height_m'] for o in cfg.get('objects') or [] if isinstance(o.get('height_m'), (int, float))),
                             default=0.0)

    def min_z(self, x: float, y: float) -> float:
        if self.table is None:
            raise SafetyError('výška stolu není známá (chybí rovina stolu z kalibrace i table.z_m)')
        return float(self.table.z_at(x, y)) + self.min_above_table

    def check_pose(self, pose, purpose: str = '') -> None:
        p = [float(v) for v in pose]
        if len(p) != 6 or not all(math.isfinite(v) for v in p):
            raise SafetyError(f'{purpose}: neplatná poloha {pose}')
        x, y, z = p[:3]
        if self.box is None:
            raise SafetyError('safety.motion_box_m není nastavený')
        for name, value in (('x', x), ('y', y), ('z', z)):
            lo, hi = self.box[name]
            if not lo - 1e-9 <= value <= hi + 1e-9:
                raise SafetyError(f'{purpose}: {name}={value:.4f} m je mimo povolený prostor [{lo}, {hi}]')
        if z < self.min_z(x, y) - 1e-9:
            raise SafetyError(f'{purpose}: z={z:.4f} m je pod minimální výškou {self.min_z(x, y):.4f} m')
        tool_z = Rotation.from_rotvec(p[3:]).as_matrix()[:, 2]
        tilt = math.acos(max(-1.0, min(1.0, -tool_z[2])))
        if tilt > self.max_tilt + 1e-9:
            raise SafetyError(f'{purpose}: nástroj je odkloněn {math.degrees(tilt):.1f}° od svislice')

    def check_linear_speed(self, v: float, cap: float, purpose: str = '') -> None:
        hard = HARD_CAPS['collect_speed_mps']
        if not (0 < v <= min(cap, hard) + 1e-12):
            raise SafetyError(f'{purpose}: rychlost {v} m/s překračuje limit {min(cap, hard)} m/s')

    def check_joint_target(self, q, purpose: str = '') -> None:
        allowed = [self.home_q] + self.extra_joint_targets if self.home_q is not None else list(self.extra_joint_targets)
        q = np.asarray(q, dtype=float)
        if not any(a is not None and np.max(np.abs(q - np.asarray(a))) < 1e-6 for a in allowed):
            raise SafetyError(f'{purpose}: kloubový pohyb je povolen jen do domácí polohy')

    def check_joint_path(self, points, purpose: str = '') -> None:
        """Swept TCP path of a joint move: above the table everywhere inside the motion box, above the
        objects over the workspace, and at least 0.20 m from the camera."""
        if self.table is None:
            raise SafetyError('výška stolu není známá')
        for x, y, z in np.asarray(points, float):
            zt = float(self.table.z_at(x, y))
            if self.box and self.box['x'][0] <= x <= self.box['x'][1] and self.box['y'][0] <= y <= self.box['y'][1]:
                if z < zt + self.min_above_table:
                    raise SafetyError(f'{purpose}: dráha kloubového pohybu jde příliš nízko ({z:.3f} m) nad stolem')
            if self.ws and self.ws[0][0] - 0.05 <= x <= self.ws[0][1] + 0.05 and self.ws[1][0] - 0.05 <= y <= self.ws[1][1] + 0.05:
                if z < zt + self.max_obj_h + 0.02:
                    raise SafetyError(f'{purpose}: dráha kloubového pohybu jde nad pracovním prostorem níž než 2 cm '
                                      'nad nejvyšším předmětem - posuň HOME/READY výš')
            if self.camera_center is not None and np.linalg.norm(np.array([x, y, z]) - self.camera_center) < 0.20:
                raise SafetyError(f'{purpose}: dráha kloubového pohybu jde blíž než 20 cm ke kameře')

    def check_joint_speed(self, v_rad: float, purpose: str = '') -> None:
        reach = float(self.cfg['motion']['max_reach_m'])
        if not (0 < v_rad * reach <= HARD_CAPS['collect_speed_mps'] + 1e-9):
            raise SafetyError(f'{purpose}: kloubová rychlost {v_rad} rad/s může dát >0,25 m/s na nástroji')


def tool_down_pose(cfg: dict, x: float, y: float, z: float, yaw_rad: float = 0.0) -> list[float]:
    """TCP pose pointing down (robot.tool_down_rotvec) rotated by yaw about the base z axis."""
    base = Rotation.from_rotvec(cfg['robot']['tool_down_rotvec'])
    rot = Rotation.from_euler('z', yaw_rad) * base
    return [float(x), float(y), float(z)] + [float(v) for v in rot.as_rotvec()]


def wrap_yaw(yaw: float, period: float = math.pi) -> float:
    """Map yaw to (-period/2, period/2]."""
    y = (yaw + period / 2) % period - period / 2
    return y if y != -period / 2 else period / 2
