"""Policy layer used by all tools: every motion passes the SafetyGuard, speed caps,
operator stop and logging, then goes to a backend (real UR controller / URSim / mock).
"""
from __future__ import annotations

import math
import threading
import time
from typing import Callable

import numpy as np

from common.config import HARD_CAPS
from common.keys import KeyListener
from common.util import say
from robot.safety import SafetyError, SafetyGuard
from robot.ur_backend import ProgramFailed, RobotError, pose_error_m


class Gripper:
    """Robotiq 2F-140 (Robotiq URCap XML-RPC interface on the controller) or a mock."""

    def __init__(self, cfg: dict, backend, on_mock: Callable[[str, dict], int] | None = None, log=None):
        self.cfg = cfg['gripper']
        self.backend = backend
        self.on_mock = on_mock
        self.log = log or (lambda e: None)
        self.detected_flags = set(int(v) for v in self.cfg['object_detected_flags'])

    def _result(self, action: str, flag: int, extra: dict) -> dict:
        # open must reach the requested position (3); close ends on an object (2) or empty (3)
        ok = (action == 'open' and flag == 3) or (action == 'close' and flag in (2, 3)) or \
             (action == 'activate' and flag == 3)
        res = {'action': action, 'flag': int(flag), 'ok': ok,
               'object_detected': action == 'close' and flag in self.detected_flags, **extra}
        if flag == -2:
            res['error'] = 'chapadlo není aktivované - spusť aktivaci (prsty se pohnou)'
        elif flag == 1 and action == 'open':
            res['error'] = 'prsty narazily při otevírání'
        elif flag == 0:
            res['error'] = 'chapadlo nedojelo do časového limitu'
        self.log({'event': 'gripper', **res})
        return res

    def command(self, action: str, position_pct: float) -> dict:
        g = self.cfg
        if g['type'] == 'mock':
            state = self.backend.state()
            flag = self.on_mock(action, state) if self.on_mock else (2 if action == 'close' else 3)
            return self._result(action, flag, {'type': 'mock', 'tcp': state['actual_TCP_pose']})
        res = self.backend.gripper_command(position_pct, g['speed_pct'], g['force_pct'])
        return self._result(action, res['gripper_flag'], {'type': g['type'], 'duration_s': res['duration_s']})

    def activate(self) -> dict:
        if self.cfg['type'] == 'mock':
            return self._result('activate', 3, {'type': 'mock'})
        res = self.backend.gripper_activate()
        return self._result('activate', res['gripper_flag'], {'type': self.cfg['type'], 'duration_s': res['duration_s']})

    def open(self) -> dict:
        return self.command('open', self.cfg['open_pct'])

    def close(self) -> dict:
        return self.command('close', self.cfg['close_pct'])


class Robot:
    def __init__(self, cfg: dict, backend, guard: SafetyGuard, keys: KeyListener | None = None,
                 log: Callable[[dict], None] | None = None, on_mock_gripper=None):
        self.cfg = cfg
        self.backend = backend
        self.guard = guard
        self.keys = keys
        self.log = log or (lambda e: None)
        self.speed_factor = 1.0
        self.gripper = Gripper(cfg, backend, on_mock_gripper, self.log)
        m = cfg['motion']
        self.a_lin = float(m['accel_mps2'])
        self.v_joint = float(m['joint_speed_rad_s'])
        self.a_joint = float(m['joint_accel_rad_s2'])
        self.tol = float(cfg['robot']['position_tolerance_m'])
        self.margin = float(cfg['robot']['motion_timeout_margin_s'])

    # --- status ---------------------------------------------------------------------
    def state(self) -> dict:
        return self.backend.state()

    def tcp_pose(self) -> list[float]:
        return list(self.state()['actual_TCP_pose'])

    def check_ready(self) -> dict:
        info = self.backend.readiness(bool(self.cfg['robot']['require_remote_control']))
        self.log({'event': 'readiness', 'info': info})
        if info['problems']:
            raise RobotError('Robot není připraven:\n  - ' + '\n  - '.join(info['problems']))
        return info

    def check_tcp(self, kind: str) -> list[float]:
        """Compare the active TCP (RTDE tcp_offset) with the expected tool from the config."""
        tcp = list(self.state()['tcp_offset'])
        if math.degrees(float(np.linalg.norm(tcp[3:]))) > 1.0:
            raise RobotError(f'aktivní TCP má natočení {np.round(tcp[3:], 3).tolist()} rad - program počítá s TCP bez rotace')
        expected = self.cfg['tcp'].get(f'{kind}_expected_m')
        if expected is not None:
            err = float(np.linalg.norm(np.asarray(tcp[:3]) - np.asarray(expected)))
            if err > float(self.cfg['tcp']['tolerance_m']):
                raise RobotError(f'aktivní TCP {np.round(tcp[:3], 4).tolist()} neodpovídá nástroji "{kind}" '
                                 f'{expected} (rozdíl {err * 1000:.1f} mm) - vyber správný TCP na pendantu')
        elif max(abs(v) for v in tcp[:3]) < 1e-6 and not self.cfg['tcp'].get('allow_zero_tcp'):
            raise RobotError('aktivní TCP je nulový (příruba) - nastav na pendantu TCP nástroje')
        self.log({'event': 'tcp_check', 'kind': kind, 'tcp_offset': tcp, 'expected': expected})
        return tcp

    # --- motions ----------------------------------------------------------------------
    def _check_stop(self) -> None:
        if self.keys is not None:
            self.keys.check()

    def _timeout(self, distance: float, rotation: float, v: float, a: float) -> float:
        t = max(distance, rotation * 0.1) / v + 2 * v / a
        return 3 * t + self.margin

    def movel(self, pose, v: float | None = None, purpose: str = '', cap: float | None = None,
              record: bool = False) -> dict:
        self._check_stop()
        cap = HARD_CAPS['collect_speed_mps'] if cap is None else min(cap, HARD_CAPS['collect_speed_mps'])
        v = float(self.cfg['motion']['speed_mps'] if v is None else v)
        self.guard.check_linear_speed(v, cap, purpose)      # a request above the cap is an error, not clamped
        v = v * self.speed_factor
        self.guard.check_pose(pose, purpose)
        cur = self.tcp_pose()
        self.guard.check_pose(cur, purpose + ' (výchozí poloha lineárního pohybu)')
        dist = math.dist(cur[:3], pose[:3])
        rot = _rot_angle(cur[3:], pose[3:])
        res = self.backend.movel(list(pose), self.a_lin, v, self._timeout(dist, rot, v, self.a_lin), record=record)
        err = pose_error_m(res['final'], pose)
        res.update({'kind': 'movel', 'purpose': purpose, 'command_pose': list(pose), 'v': v,
                    'tcp_command_error_m': err})
        self.log({'event': 'motion', **{k: v_ for k, v_ in res.items() if k != 'samples'}})
        if err > self.tol:
            raise ProgramFailed(f'{purpose}: robot skončil {err * 1000:.1f} mm od cíle')
        return res

    def movej_home(self, record: bool = False, purpose: str = 'home') -> dict:
        return self.movej_checked(self.cfg['robot']['home_q_rad'], purpose, record)

    def movej_ready(self, purpose: str = 'ready nad pracovním prostorem') -> dict:
        res = self.movej_checked(self.cfg['robot']['ready_q_rad'], purpose)
        self.guard.check_pose(res['final']['actual_TCP_pose'], purpose + ' (dosažená poloha)')
        return res

    def movej_checked(self, q, purpose: str, record: bool = False) -> dict:
        """Joint move ONLY to a configured joint target (HOME, READY). The joint speed is reduced so that
        the TCP never exceeds the 0.25 m/s cap anywhere on the path (nominal UR kinematics), and the
        swept TCP path is checked against the table, the objects and the camera before sending."""
        self._check_stop()
        if q is None:
            raise SafetyError(f'{purpose}: kloubová poloha není v konfiguraci vyplněná')
        self.guard.check_joint_target(q, purpose)
        model = self.cfg['robot'].get('kinematics')
        if not model:
            raise SafetyError('robot.kinematics (např. UR5e) není vyplněné - bez něj nelze omezit rychlost movej')
        from robot.kinematics import joint_path, tcp_pose
        s = self.state()
        tcp = list(s['tcp_offset'])
        path = joint_path(s['actual_q'], q, model, tcp)
        self.guard.check_joint_path(path['points'], purpose)
        cap = HARD_CAPS['collect_speed_mps']
        v = self.v_joint * self.speed_factor
        self.guard.check_joint_speed(v, purpose)
        if path['factor_m_per_rad'] > 0:
            v = min(v, 0.9 * cap / path['factor_m_per_rad'])
        lead = path['lead_rad']
        timeout = 3 * (lead / v + 2 * v / self.a_joint) + self.margin if lead > 0 else self.margin
        res = self.backend.movej_q(list(q), self.a_joint, v, timeout, speed_cap=cap, record=record)
        err = float(np.max(np.abs(np.asarray(res['final']['actual_q']) - np.asarray(q))))
        fk = tcp_pose(res['final']['actual_q'], model, res['final']['tcp_offset'])
        fk_err = float(np.linalg.norm(np.asarray(fk[:3]) - np.asarray(res['final']['actual_TCP_pose'][:3])))
        res.update({'kind': 'movej', 'purpose': purpose, 'command_q': list(q), 'joint_error_rad': err, 'v_joint': v,
                    'tcp_speed_factor_m_per_rad': path['factor_m_per_rad'], 'fk_check_m': fk_err})
        self.log({'event': 'motion', **{k: v_ for k, v_ in res.items() if k != 'samples'}})
        if err > 2e-3:
            raise ProgramFailed(f'{purpose}: cílová kloubová poloha nedosažena (chyba {err:.4f} rad)')
        if fk_err > 0.02:
            raise RobotError(f'robot.kinematics={model} neodpovídá robotu (rozdíl {fk_err * 1000:.0f} mm) - oprav model')
        return res

    def reachable(self, poses: list) -> list[bool]:
        for p in poses:
            self.guard.check_pose(p, 'kontrola dosažitelnosti')
        return self.backend.reachable([list(p) for p in poses])

    def stop(self, reason: str = '') -> None:
        self.backend.stop(reason)

    def close(self) -> None:
        self.backend.close()


def _rot_angle(r1, r2) -> float:
    from scipy.spatial.transform import Rotation
    return float((Rotation.from_rotvec(r1).inv() * Rotation.from_rotvec(r2)).magnitude())


class MockBackend:
    """Offline stand-in for the UR controller (unit tests and dry runs). Instant motions."""

    def __init__(self, cfg: dict, start_pose=None):
        self.cfg = cfg
        self.q = list(cfg['robot'].get('home_q_rad') or [0.0] * 6)
        self.home_pose = list(start_pose or cfg['robot'].get('mock_home_pose') or [0.3, 0.0, 0.4, math.pi, 0, 0])
        tcp = cfg['tcp'].get('gripper_expected_m') or ([0, 0, 0] if cfg['tcp'].get('allow_zero_tcp') else [0, 0, 0.2])
        self.tcp_offset = list(tcp) + [0.0, 0.0, 0.0]
        model = cfg['robot'].get('kinematics')
        if model and cfg['robot'].get('home_q_rad'):
            from robot.kinematics import tcp_pose
            self.home_pose = tcp_pose(self.q, model, self.tcp_offset)
        self.pose = list(self.home_pose)
        self.events: list[dict] = []
        self.stopped = threading.Event()
        self.clock = 0.0
        self.fail_on: Callable[[str, list], str | None] | None = None   # fault injection hook

    def state(self) -> dict:
        return {'timestamp': self.clock, 't_host': time.monotonic(), 'actual_q': list(self.q),
                'actual_TCP_pose': list(self.pose), 'actual_TCP_speed': [0.0] * 6, 'tcp_offset': list(self.tcp_offset),
                'robot_mode': 7, 'safety_mode': 1, 'runtime_state': 1, 'speed_scaling': 1.0}

    def readiness(self, require_remote: bool) -> dict:
        return {'mock': True, 'problems': [], 'rtde': self.state()}

    def _move(self, kind: str, target, duration: float, record: bool, cap: float | None = None) -> dict:
        if self.fail_on:
            msg = self.fail_on(kind, list(target))
            if msg:
                raise ProgramFailed(msg)
        t0 = self.clock
        self.clock += duration
        res = {'name': kind, 't_sent_mono': t0, 't_started_mono': t0, 't_done_mono': self.clock,
               'duration_s': duration, 'max_tcp_speed_mps': 0.0, 'final': self.state()}
        if record:
            res['samples'] = [self.state()]
        self.events.append({'kind': kind, 'target': list(target)})
        return res

    def movel(self, pose, a, v, timeout, record=False):
        d = math.dist(self.pose[:3], pose[:3])
        self.pose = list(pose)
        return self._move('movel', pose, d / v, record)

    def movej_q(self, q, a, v, timeout, speed_cap, record=False):
        self.q = list(q)
        model = self.cfg['robot'].get('kinematics')
        if model:
            from robot.kinematics import tcp_pose
            self.pose = tcp_pose(self.q, model, self.tcp_offset)
        else:
            self.pose = list(self.home_pose)
        return self._move('movej_q', q, 1.0, record)

    def movej_pose(self, pose, a, v, timeout, speed_cap, record=False):
        self.pose = list(pose)
        return self._move('movej_pose', pose, 1.0, record)

    def reachable(self, poses):
        return [True for _ in poses]

    def gripper_command(self, position_pct, speed_pct, force_pct):
        return {'gripper_flag': 2 if position_pct > 50 else 3, 'duration_s': 0.5}

    def stop(self, reason=''):
        self.stopped.set()
        self.events.append({'kind': 'stop', 'reason': reason})

    def close(self):
        pass


def make_backend(cfg: dict, stop_event=None, log=None):
    """Create the backend from robot.transport. Real robot: plain sockets to robot.host."""
    transport = cfg['robot']['transport']
    if transport == 'mock':
        return MockBackend(cfg)
    from robot.ur_backend import URBackend
    if transport == 'docker_exec':
        from robot import ursim_docker
        info = ursim_docker.guard(cfg['robot']['docker'])
        if log:
            log({'event': 'ursim_guard', 'proof': info})
        return URBackend(cfg, ursim_docker.stream_factory(cfg['robot']['docker']), stop_event, log)
    from common.transport import SocketStream
    host = cfg['robot']['host']
    return URBackend(cfg, lambda port: SocketStream(host, port), stop_event, log)


def operator_ack_real_robot(cfg: dict, keys: KeyListener) -> None:
    """Before connecting to a physical robot: the operator confirms someone is at the E-stop."""
    if cfg['robot']['transport'] != 'socket':
        return
    if not keys.interactive_tty():
        raise SafetyError('pro fyzický robot spusť program v terminálu (stop klávesy musí fungovat okamžitě)')
    say(f'\nPřipojení k FYZICKÉMU robotu {cfg["robot"]["host"]}.')
    if not keys.confirm('Je u robota člověk s rukou na nouzovém tlačítku a je pracovní prostor prázdný?'):
        raise SafetyError('obsluha nepotvrdila bezpečnost - končím')
