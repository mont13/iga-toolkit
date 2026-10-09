"""Minimal RTDE (protocol v2) output client: read-only robot state streaming.

Same wire protocol as the guarded URSim adapter of 4. 10. 2026, packaged as a
reader thread with a latest-state snapshot and optional recording.
"""
from __future__ import annotations

import struct
import threading
import time
from typing import Callable

from common.transport import Stream, StreamClosed

V, v_, M, U, O, S, P = 86, 118, 77, 85, 79, 83, 80
FORMATS = {'BOOL': '?', 'UINT8': 'B', 'UINT32': 'I', 'UINT64': 'Q', 'INT32': 'i', 'DOUBLE': 'd',
           'VECTOR3D': '3d', 'VECTOR6D': '6d', 'VECTOR6INT32': '6i', 'VECTOR6UINT32': '6I'}
VECTOR = {'VECTOR3D': 3, 'VECTOR6D': 6, 'VECTOR6INT32': 6, 'VECTOR6UINT32': 6}

BASE_FIELDS = ['timestamp', 'actual_q', 'actual_TCP_pose', 'actual_TCP_speed', 'target_TCP_pose', 'tcp_offset',
               'robot_mode', 'safety_mode', 'runtime_state', 'speed_scaling', 'target_speed_fraction']

ROBOT_MODES = {-1: 'NO_CONTROLLER', 0: 'DISCONNECTED', 1: 'CONFIRM_SAFETY', 2: 'BOOTING', 3: 'POWER_OFF',
               4: 'POWER_ON', 5: 'IDLE', 6: 'BACKDRIVE', 7: 'RUNNING', 8: 'UPDATING_FIRMWARE'}
SAFETY_MODES = {1: 'NORMAL', 2: 'REDUCED', 3: 'PROTECTIVE_STOP', 4: 'RECOVERY', 5: 'SAFEGUARD_STOP',
                6: 'SYSTEM_EMERGENCY_STOP', 7: 'ROBOT_EMERGENCY_STOP', 8: 'VIOLATION', 9: 'FAULT',
                10: 'VALIDATE_JOINT_ID', 11: 'UNDEFINED_SAFETY_MODE', 12: 'AUTOMATIC_MODE_SAFEGUARD_STOP',
                13: 'SYSTEM_THREE_POSITION_ENABLING_STOP'}
RUNTIME_STATES = {0: 'STOPPING', 1: 'STOPPED', 2: 'PLAYING', 3: 'PAUSING', 4: 'PAUSED', 5: 'RESUMING'}


class RTDEError(RuntimeError):
    pass


def _send(stream: Stream, kind: int, payload: bytes = b'') -> None:
    stream.send(struct.pack('>HB', len(payload) + 3, kind) + payload)


def _recv(stream: Stream, timeout: float) -> tuple[int, bytes]:
    size, kind = struct.unpack('>HB', stream.recv_exact(3, timeout))
    return kind, stream.recv_exact(size - 3, timeout) if size > 3 else b''


def _expect(stream: Stream, kind: int, timeout: float = 5.0) -> bytes:
    deadline = time.monotonic() + timeout
    seen = []
    while time.monotonic() < deadline:
        got, payload = _recv(stream, max(0.1, deadline - time.monotonic()))
        if got == kind:
            return payload
        seen.append(got)
    raise RTDEError(f'RTDE: expected package {kind}, got {seen}')


class RTDEClient:
    def __init__(self, stream: Stream, fields: list[str], frequency: float = 125.0,
                 on_text: Callable[[str], None] | None = None):
        self.stream = stream
        self.fields = list(fields)
        self.frequency = float(frequency)
        self.on_text = on_text
        self.controller_version = None
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._recording: list | None = None
        self._listeners: list[Callable[[dict], None]] = []
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.n_frames = 0

    # --- setup --------------------------------------------------------------
    def start(self) -> 'RTDEClient':
        _send(self.stream, V, struct.pack('>H', 2))
        if _expect(self.stream, V) != b'\x01':
            raise RTDEError('RTDE: controller refused protocol version 2')
        _send(self.stream, v_)
        payload = _expect(self.stream, v_)
        if len(payload) >= 16:
            self.controller_version = list(struct.unpack('>IIII', payload[:16]))
        _send(self.stream, O, struct.pack('>d', self.frequency) + ','.join(self.fields).encode())
        payload = _expect(self.stream, O)
        self.recipe_id = payload[0]
        self.types = payload[1:].decode().split(',')
        missing = [f for f, t in zip(self.fields, self.types) if t in ('NOT_FOUND', 'IN_USE')]
        if missing or len(self.types) != len(self.fields):
            raise RTDEError(f'RTDE: unavailable fields {missing or self.types}')
        self._fmt = '>B' + ''.join(FORMATS[t] for t in self.types)
        self._size = struct.calcsize(self._fmt)
        _send(self.stream, S)
        if _expect(self.stream, S) != b'\x01':
            raise RTDEError('RTDE: start refused')
        self._thread = threading.Thread(target=self._run, name='rtde-reader', daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5
        while self._latest is None and time.monotonic() < deadline:
            if self._error:
                raise RTDEError(f'RTDE reader failed: {self._error}')
            time.sleep(0.01)
        if self._latest is None:
            raise RTDEError('RTDE: no data within 5 s')
        return self

    def _decode(self, payload: bytes) -> dict:
        values = struct.unpack(self._fmt, payload[:self._size])
        if values[0] != self.recipe_id:
            raise RTDEError('RTDE: unexpected recipe id')
        out, i = {}, 1
        for name, typ in zip(self.fields, self.types):
            n = VECTOR.get(typ, 1)
            out[name] = list(values[i:i + n]) if n > 1 else values[i]
            i += n
        return out

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                kind, payload = _recv(self.stream, 2.0)
                if kind == U:
                    sample = self._decode(payload)
                    sample['t_host'] = time.monotonic()
                    with self._lock:
                        self._latest = sample
                        self.n_frames += 1
                        if self._recording is not None:
                            self._recording.append(sample)
                        listeners = list(self._listeners)
                    for fn in listeners:
                        fn(sample)
                elif kind == M and self.on_text:
                    self.on_text(_text(payload))
        except (StreamClosed, TimeoutError, OSError, RTDEError, struct.error) as exc:
            if not self._stop.is_set():
                self._error = exc

    # --- access ---------------------------------------------------------------
    def state(self, max_age: float = 0.5) -> dict:
        if self._error:
            raise RTDEError(f'RTDE connection lost: {self._error}')
        with self._lock:
            sample = dict(self._latest) if self._latest else None
        if sample is None:
            raise RTDEError('RTDE: no state yet')
        age = time.monotonic() - sample['t_host']
        if age > max_age:
            raise RTDEError(f'RTDE: state is {age:.2f} s old (connection stalled)')
        return sample

    def wait_next(self, timeout: float = 1.0) -> dict:
        n0 = self.n_frames
        deadline = time.monotonic() + timeout
        while self.n_frames == n0:
            if self._error:
                raise RTDEError(f'RTDE connection lost: {self._error}')
            if time.monotonic() > deadline:
                raise RTDEError('RTDE: no new frame')
            time.sleep(0.002)
        return self.state()

    def start_recording(self) -> None:
        with self._lock:
            self._recording = []

    def stop_recording(self) -> list[dict]:
        with self._lock:
            rec, self._recording = self._recording or [], None
        return rec

    def add_listener(self, fn: Callable[[dict], None]) -> None:
        with self._lock:
            self._listeners.append(fn)

    def remove_listener(self, fn: Callable[[dict], None]) -> None:
        with self._lock:
            if fn in self._listeners:
                self._listeners.remove(fn)

    def close(self) -> None:
        self._stop.set()
        try:
            _send(self.stream, P)
        except Exception:
            pass
        self.stream.close()
        if self._thread:
            self._thread.join(timeout=3)


def _text(payload: bytes) -> str:
    try:
        n = payload[0]
        msg = payload[1:1 + n].decode(errors='replace')
        m = payload[1 + n]
        src = payload[2 + n:2 + n + m].decode(errors='replace')
        return f'{src}: {msg}'
    except Exception:
        return payload.decode(errors='replace')
