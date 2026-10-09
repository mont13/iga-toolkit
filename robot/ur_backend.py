"""UR controller backend: RTDE state stream + URScript programs on the secondary port + Dashboard.

No policy here (limits, workspace) - that is robot/robot.py. This layer only runs one
program at a time and waits until it has provably finished:
token register == +token AND runtime_state == STOPPED, with safety/robot mode watched
throughout. Any read error is treated as a stop.
"""
from __future__ import annotations

import itertools
import math
import random
import threading
import time
from typing import Callable

import numpy as np

from common.transport import Stream, StreamClosed
from robot import urscript
from robot.rtde import BASE_FIELDS, ROBOT_MODES, RTDEClient, RTDEError, RUNTIME_STATES, SAFETY_MODES


class RobotError(RuntimeError):
    pass


class ProgramFailed(RobotError):
    pass


class ProgramStopped(RobotError):
    pass


class ScriptChannel:
    """Persistent connection to the secondary interface (30002).

    Incoming robot-state packages are drained; robot messages (type 20: runtime exceptions,
    syntax errors, popups, error codes) are kept so failures can be reported to the operator.
    """

    def __init__(self, factory: Callable[[], Stream]):
        self.factory = factory
        self.stream: Stream | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.messages: list[dict] = []

    def _ensure(self) -> Stream:
        if self.stream is None:
            self.stream = self.factory()
            threading.Thread(target=self._drain, args=(self.stream,), daemon=True).start()
        return self.stream

    def connect(self) -> None:
        with self._lock:
            self._ensure()

    def _drain(self, stream: Stream) -> None:
        buf = b''
        while not self._stop.is_set():
            try:
                buf += stream.recv_some(0.5)
            except (StreamClosed, OSError, TimeoutError):
                if self.stream is stream:
                    self.stream = None
                return
            while len(buf) >= 5:
                size = int.from_bytes(buf[:4], 'big')
                if size < 5 or size > 1 << 20:      # out of sync: drop buffer
                    buf = b''
                    break
                if len(buf) < size:
                    break
                kind, payload = buf[4], buf[5:size]
                buf = buf[size:]
                if kind == 20:
                    self._robot_message(payload)

    def _robot_message(self, payload: bytes) -> None:
        if len(payload) < 10:
            return
        sub = payload[9]
        body = payload[10:]
        text = ''.join(ch if 32 <= ord(ch) < 127 else ' ' for ch in body.decode('latin-1'))
        text = ' '.join(w for w in text.split() if len(w) > 1 or w.isalnum())
        entry = {'t_mono': time.monotonic(), 'subtype': sub, 'text': text[:300]}
        if sub == 10 and len(body) >= 8:            # runtime exception: line, column, text
            entry['line'] = int.from_bytes(body[0:4], 'big', signed=True)
            entry['column'] = int.from_bytes(body[4:8], 'big', signed=True)
            entry['text'] = body[8:].decode(errors='replace')[:300]
        self.messages.append(entry)
        del self.messages[:-50]

    def recent(self, since: float) -> list[dict]:
        return [m for m in self.messages if m['t_mono'] >= since]

    def send(self, text: str) -> None:
        with self._lock:
            for attempt in range(2):
                try:
                    self._ensure().send(text.encode())
                    return
                except (StreamClosed, OSError):
                    self.stream = None
                    if attempt:
                        raise

    def close(self) -> None:
        self._stop.set()
        if self.stream:
            self.stream.close()
            self.stream = None


class DashboardChannel:
    def __init__(self, factory: Callable[[], Stream]):
        self.factory = factory
        self.stream: Stream | None = None
        self.greeting = ''
        self._lock = threading.Lock()

    def _readline(self, timeout: float) -> str:
        buf = b''
        deadline = time.monotonic() + timeout
        while not buf.endswith(b'\n'):
            if time.monotonic() > deadline:
                raise TimeoutError('dashboard: no answer')
            buf += self.stream.recv_exact(1, max(0.05, deadline - time.monotonic()))
        return buf.decode(errors='replace').strip()

    def command(self, cmd: str, timeout: float = 5.0) -> str:
        with self._lock:
            for attempt in range(2):
                try:
                    if self.stream is None:
                        self.stream = self.factory()
                        self.greeting = self._readline(timeout)
                    self.stream.send((cmd + '\n').encode())
                    return self._readline(timeout)
                except (StreamClosed, OSError, TimeoutError):
                    if self.stream:
                        self.stream.close()
                    self.stream = None
                    if attempt:
                        raise
        return ''

    def close(self) -> None:
        if self.stream:
            try:
                self.stream.send(b'quit\n')
            except Exception:
                pass
            self.stream.close()
            self.stream = None


class URBackend:
    def __init__(self, cfg: dict, stream_factory: Callable[[int], Stream],
                 stop_event: threading.Event | None = None, log: Callable[[dict], None] | None = None):
        self.cfg = cfg
        r = cfg['robot']
        self.regs = dict(r['registers'])
        self.allowed_safety = set(int(v) for v in r['allowed_safety_modes'])
        self.stop_event = stop_event or threading.Event()
        self.log = log or (lambda event: None)
        self._factory = stream_factory
        fields = BASE_FIELDS + [f'output_int_register_{self.regs[k]}' for k in ('token', 'gripper', 'aux')]
        self.text_messages: list[str] = []
        self.rtde = RTDEClient(stream_factory(int(r['rtde_port'])), fields, float(r['rtde_frequency_hz']),
                               on_text=self.text_messages.append).start()
        self.script = ScriptChannel(lambda: stream_factory(int(r['script_port'])))
        self.script.connect()
        self.dashboard = DashboardChannel(lambda: stream_factory(int(r['dashboard_port'])))
        self._tokens = itertools.count(random.randint(1000, 900000) * 1000)
        self.max_speed_factor = float(cfg['safety']['max_observed_speed_factor'])

    # --- state -------------------------------------------------------------------
    def state(self) -> dict:
        try:
            return self.rtde.state()
        except RTDEError as exc:          # any read error = stop (plan: chyba čtení = zastavení)
            self.stop('RTDE read error')
            raise ProgramStopped(f'čtení stavu robota selhalo, robot zastaven: {exc}') from exc

    def reg(self, state: dict, key: str) -> int:
        return int(state[f'output_int_register_{self.regs[key]}'])

    def describe(self, state: dict) -> str:
        return (f'robot_mode={ROBOT_MODES.get(state["robot_mode"], state["robot_mode"])}, '
                f'safety={SAFETY_MODES.get(state["safety_mode"], state["safety_mode"])}, '
                f'program={RUNTIME_STATES.get(state["runtime_state"], state["runtime_state"])}')

    def readiness(self, require_remote: bool) -> dict:
        info = {}
        for cmd in ('PolyscopeVersion', 'get robot model', 'get serial number', 'robotmode', 'safetystatus',
                    'programState', 'is in remote control'):
            try:
                info[cmd] = self.dashboard.command(cmd)
            except Exception as exc:
                info[cmd] = f'ERROR {exc}'
        s = self.state()
        problems = []
        if s['robot_mode'] != 7:
            problems.append(f'robot není RUNNING ({self.describe(s)}) - zapni a uvolni brzdy na pendantu')
        if s['safety_mode'] not in self.allowed_safety:
            problems.append(f'bezpečnostní režim {SAFETY_MODES.get(s["safety_mode"], s["safety_mode"])} - uvolni stop na pendantu')
        if s['runtime_state'] != 1:
            problems.append(f'na robotu běží jiný program ({RUNTIME_STATES.get(s["runtime_state"])}) - zastav ho')
        remote = info.get('is in remote control', '').strip().lower()
        if require_remote and remote != 'true':
            problems.append(f'robot není v režimu Remote Control (odpověď: {remote!r}) - přepni na pendantu')
        info['rtde'] = {k: s[k] for k in ('actual_q', 'actual_TCP_pose', 'tcp_offset', 'robot_mode',
                                          'safety_mode', 'runtime_state', 'speed_scaling')}
        info['controller_version'] = self.rtde.controller_version
        info['problems'] = problems
        return info

    # --- programs -----------------------------------------------------------------
    def run_program(self, name: str, body: list[str], timeout: float, speed_cap: float | None = None,
                    record: bool = False, start_timeout: float = 5.0) -> dict:
        if self.stop_event.is_set():
            raise ProgramStopped('stop byl vyžádán')
        token = next(self._tokens) % 2_000_000_000 or 1
        reg_token = self.regs['token']
        text = urscript.program(name, body, token, reg_token)
        before = self.state()
        if before['runtime_state'] != 1:
            raise ProgramFailed(f'{name}: robot is not idle before the program ({self.describe(before)})')
        if record:
            self.rtde.start_recording()
        t_request = time.monotonic()
        try:
            self.script.send(text)
        except (StreamClosed, OSError) as exc:
            raise ProgramFailed(f'{name}: program nelze odeslat (spojení s řadičem): {exc}') from exc
        t_sent = time.monotonic()
        started = False
        t_started = None
        max_speed = 0.0
        scale_min = 1.0
        last = before
        try:
            while True:
                try:
                    s = self.rtde.wait_next(1.0)
                except RTDEError as exc:      # lost robot state during a motion = stop
                    self.stop('RTDE lost during ' + name)
                    raise ProgramStopped(f'{name}: ztráta stavu robota během pohybu, robot zastaven: {exc}') from exc
                last = s
                now = time.monotonic()
                reg = self.reg(s, 'token')
                if self.stop_event.is_set():
                    self.stop('stop requested during ' + name)
                    raise ProgramStopped(f'{name}: zastaveno obsluhou')
                if s['safety_mode'] not in self.allowed_safety or s['robot_mode'] != 7:
                    raise ProgramStopped(f'{name}: robot zastaven ({self.describe(s)})')
                speed = math.sqrt(sum(v * v for v in s['actual_TCP_speed'][:3]))
                max_speed = max(max_speed, speed)
                scale_min = min(scale_min, float(s.get('target_speed_fraction', 1.0)))   # pendant speed slider
                if speed_cap is not None and speed > speed_cap * self.max_speed_factor + 0.005:
                    self.stop('observed TCP speed above cap')
                    raise ProgramStopped(f'{name}: rychlost nástroje {speed:.3f} m/s nad limitem {speed_cap:.3f}')
                if reg == -token and not started:
                    started, t_started = True, now
                if reg == token and s['runtime_state'] == 1:
                    if t_started is None:
                        t_started = now
                    break
                if not started and reg != token and now - t_sent > start_timeout:
                    raise ProgramFailed(f'{name}: program se nespustil do {start_timeout} s ({self.describe(s)}); '
                                        f'zprávy řadiče: {self._messages(t_request)}')
                if started and s['runtime_state'] == 1 and reg == -token:
                    # stopped while our token says "running": program aborted (error, popup, stop)
                    time.sleep(0.2)
                    s2 = self.state()
                    if self.reg(s2, 'token') == -token and s2['runtime_state'] == 1:
                        raise ProgramFailed(f'{name}: program skončil předčasně; zprávy řadiče: {self._messages(t_request)}')
                allowed = timeout / max(scale_min, 0.05)
                if now - t_sent > allowed:
                    self.stop('timeout ' + name)
                    raise ProgramFailed(f'{name}: nedokončeno do {allowed:.0f} s')
        except BaseException:
            # any failure after the program was sent (incl. Ctrl+C) = stop the robot program
            self.stop('exception while waiting for ' + name)
            raise
        finally:
            samples = self.rtde.stop_recording() if record else None
        t_done = time.monotonic()
        result = {'name': name, 'token': token, 't_sent_mono': t_sent, 't_started_mono': t_started,
                  't_done_mono': t_done, 'duration_s': t_done - t_sent, 'max_tcp_speed_mps': max_speed,
                  'min_speed_slider': scale_min, 'final': _brief(last)}
        if record:
            result['samples'] = [_brief(x) for x in samples]
        return result

    def _messages(self, since: float) -> list:
        return [m.get('text') for m in self.script.recent(since)][-4:] + self.text_messages[-2:]

    def movel(self, pose, a: float, v: float, timeout: float, record: bool = False) -> dict:
        return self.run_program('iga_movel', [urscript.movel(pose, a, v)], timeout, speed_cap=v, record=record)

    def movej_q(self, q, a: float, v: float, timeout: float, speed_cap: float, record: bool = False) -> dict:
        return self.run_program('iga_movej', [urscript.movej_q(q, a, v)], timeout, speed_cap=speed_cap, record=record)

    def movej_pose(self, pose, a: float, v: float, timeout: float, speed_cap: float, record: bool = False) -> dict:
        return self.run_program('iga_movej_pose', [urscript.movej_pose(pose, a, v)], timeout,
                                speed_cap=speed_cap, record=record)

    def reachable(self, poses: list) -> list[bool]:
        out = []
        for i in range(0, len(poses), 30):
            chunk = poses[i:i + 30]
            self.run_program('iga_ik_check', urscript.ik_bitmask(chunk, self.regs['aux']), timeout=10)
            mask = self.reg(self.state(), 'aux')
            out += [bool(mask >> k & 1) for k in range(len(chunk))]
        return out

    def gripper_command(self, position_pct: float, speed_pct: float, force_pct: float) -> dict:
        g = self.cfg['gripper']
        body = urscript.robotiq_xmlrpc(g, position_pct, speed_pct, force_pct, self.regs['gripper'])
        res = self.run_program('iga_gripper', body, float(g['timeout_s']) + 10)
        res['gripper_flag'] = self.reg(self.state(), 'gripper')
        return res

    def gripper_activate(self) -> dict:
        g = self.cfg['gripper']
        body = urscript.robotiq_activate(g, self.regs['gripper'])
        res = self.run_program('iga_gripper_activate', body, float(g['activation_wait_s']) + 15)
        res['gripper_flag'] = self.reg(self.state(), 'gripper')
        return res

    def stop(self, reason: str = '') -> None:
        """Stop the running program (decelerating). Safe to call from any thread.
        Sends first, logs afterwards; if neither channel works the operator is told to use the E-stop."""
        sent = []
        try:
            self.script.send('def iga_stop():\n  stopl(2.0)\nend\n')
            sent.append('stopl')
        except Exception as exc:
            sent.append(f'stopl FAILED {exc}')
        try:
            self.dashboard.command('stop', timeout=3)
            sent.append('dashboard stop')
        except Exception as exc:
            sent.append(f'dashboard stop FAILED {exc}')
        if not any(s in ('stopl', 'dashboard stop') for s in sent):
            print('\n!!! ZASTAVENÍ SE NEPODAŘILO ODESLAT - STISKNI NOUZOVÉ TLAČÍTKO !!!\a', flush=True)
        try:
            self.log({'event': 'robot_stop', 'reason': reason, 'sent': sent})
        except Exception:
            pass

    def close(self) -> None:
        self.script.close()
        self.dashboard.close()
        self.rtde.close()


def _brief(s: dict) -> dict:
    keys = ('timestamp', 't_host', 'actual_q', 'actual_TCP_pose', 'actual_TCP_speed', 'tcp_offset',
            'robot_mode', 'safety_mode', 'runtime_state', 'speed_scaling')
    return {k: s[k] for k in keys if k in s}


def pose_error_m(state: dict, pose) -> float:
    return float(np.linalg.norm(np.asarray(state['actual_TCP_pose'][:3]) - np.asarray(pose[:3])))
