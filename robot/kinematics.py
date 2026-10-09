"""Nominal forward kinematics of UR arms (manufacturer DH parameters) for checks of joint moves.

Used to bound the TCP speed of a joint move (movej interpolates joints linearly, so the TCP speed
depends on the path) and to check the swept TCP path against the table, the objects and the camera.
Real controllers use calibrated kinematics (differences of a few mm); that is fine for these bounds.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation

# Universal Robots DH parameters (d1, a2, a3, d4, d5, d6) in metres
DH = {
    'UR3e': (0.15185, -0.24355, -0.2132, 0.13105, 0.08535, 0.0921),
    'UR5e': (0.1625, -0.425, -0.3922, 0.1333, 0.0997, 0.0996),
    'UR10e': (0.1807, -0.6127, -0.57155, 0.17415, 0.11985, 0.11655),
    'UR16e': (0.1807, -0.4784, -0.36, 0.17415, 0.11985, 0.11655),
    'UR3': (0.1519, -0.24365, -0.21325, 0.11235, 0.08535, 0.0819),
    'UR5': (0.089159, -0.425, -0.39225, 0.10915, 0.09465, 0.0823),
    'UR10': (0.1273, -0.612, -0.5723, 0.163941, 0.1157, 0.0922),
}
ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)


def _dh(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct],
                     [st, ct * ca, -ct * sa, a * st],
                     [0.0, sa, ca, d],
                     [0.0, 0.0, 0.0, 1.0]])


def flange(q, model: str) -> np.ndarray:
    if model not in DH:
        raise ValueError(f'unknown kinematics model {model!r}; known: {sorted(DH)}')
    d1, a2, a3, d4, d5, d6 = DH[model]
    ds = (d1, 0.0, 0.0, d4, d5, d6)
    as_ = (0.0, a2, a3, 0.0, 0.0, 0.0)
    T = np.eye(4)
    for i in range(6):
        T = T @ _dh(float(q[i]), ds[i], as_[i], ALPHA[i])
    return T


def tcp_transform(tcp_offset) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(tcp_offset[3:6]).as_matrix()
    T[:3, 3] = tcp_offset[:3]
    return T


def tcp_pose(q, model: str, tcp_offset=(0, 0, 0, 0, 0, 0)) -> list[float]:
    T = flange(q, model) @ tcp_transform(tcp_offset)
    return list(T[:3, 3]) + list(Rotation.from_matrix(T[:3, :3]).as_rotvec())


def joint_path(q0, q1, model: str, tcp_offset, n: int = 80) -> dict:
    """TCP positions along the linear joint interpolation q0 -> q1 and the TCP-speed factor:
    peak TCP speed = factor * (speed of the leading joint)."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dq = q1 - q0
    lead = float(np.max(np.abs(dq)))
    s = np.linspace(0.0, 1.0, n + 1)
    pts = np.array([(flange(q0 + si * dq, model) @ tcp_transform(tcp_offset))[:3, 3] for si in s])
    if lead < 1e-9:
        return {'points': pts, 'lead_rad': 0.0, 'factor_m_per_rad': 0.0}
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1) * n      # |dX/ds|
    return {'points': pts, 'lead_rad': lead, 'factor_m_per_rad': float(seg.max() / lead)}


def ik_near(pose, q_near, model: str, tcp_offset=(0, 0, 0, 0, 0, 0)) -> np.ndarray:
    """Numerical IK starting from q_near (same branch as the controller's get_inverse_kin(qnear))."""
    from scipy.optimize import least_squares
    target = np.asarray(pose, float)
    R_t = Rotation.from_rotvec(target[3:])

    def res(q):
        p = tcp_pose(q, model, tcp_offset)
        rot = (R_t.inv() * Rotation.from_rotvec(p[3:])).as_rotvec()
        return np.r_[np.asarray(p[:3]) - target[:3], 0.1 * rot]
    sol = least_squares(res, np.asarray(q_near, float), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if np.linalg.norm(res(sol.x)) > 1e-6:
        raise ValueError('IK did not converge')
    return sol.x
