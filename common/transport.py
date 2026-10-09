"""Byte streams to the robot controller.

SocketStream  - plain TCP (lab: PC -> UR controller).
ProcessStream - stdin/stdout of a child process; used to reach an isolated URSim
                container through `ssh ... docker exec -i <pinned id> python3 relay`
                (the simulator has network=none, so there is no TCP route to it).
"""
from __future__ import annotations

import socket
import subprocess
import threading
import time


class StreamClosed(ConnectionError):
    pass


class Stream:
    def send(self, data: bytes) -> None:
        raise NotImplementedError

    def recv_exact(self, n: int, timeout: float) -> bytes:
        raise NotImplementedError

    def recv_some(self, timeout: float) -> bytes:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SocketStream(Stream):
    def __init__(self, host: str, port: int, timeout: float = 5.0):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.label = f'{host}:{port}'

    def send(self, data: bytes) -> None:
        self.sock.sendall(data)

    def recv_exact(self, n: int, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        buf = b''
        while len(buf) < n:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'{self.label}: timeout reading {n} bytes')
            self.sock.settimeout(remaining)
            try:
                chunk = self.sock.recv(n - len(buf))
            except socket.timeout as exc:
                raise TimeoutError(f'{self.label}: timeout reading {n} bytes') from exc
            if not chunk:
                raise StreamClosed(f'{self.label}: connection closed')
            buf += chunk
        return buf

    def recv_some(self, timeout: float) -> bytes:
        self.sock.settimeout(timeout)
        try:
            chunk = self.sock.recv(65536)
        except socket.timeout:
            return b''
        if not chunk:
            raise StreamClosed(f'{self.label}: connection closed')
        return chunk

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class ProcessStream(Stream):
    """Bidirectional byte stream over a child process's stdin/stdout."""

    def __init__(self, argv: list[str], label: str = 'process'):
        self.label = label
        self.proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, bufsize=0)
        self._buf = bytearray()
        self._cond = threading.Condition()
        self._eof = False
        self._stderr = bytearray()
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()

    def _pump(self):
        out = self.proc.stdout
        while True:
            chunk = out.read1(65536) if hasattr(out, 'read1') else out.read(4096)
            with self._cond:
                if not chunk:
                    self._eof = True
                    self._cond.notify_all()
                    return
                self._buf.extend(chunk)
                self._cond.notify_all()

    def _pump_err(self):
        for line in iter(self.proc.stderr.readline, b''):
            self._stderr.extend(line)
            del self._stderr[:-4000]

    def stderr_tail(self) -> str:
        return bytes(self._stderr).decode(errors='replace')[-1500:]

    def send(self, data: bytes) -> None:
        if self.proc.poll() is not None:
            raise StreamClosed(f'{self.label}: relay exited: {self.stderr_tail()}')
        self.proc.stdin.write(data)
        self.proc.stdin.flush()

    def recv_exact(self, n: int, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        with self._cond:
            while len(self._buf) < n:
                if self._eof:
                    raise StreamClosed(f'{self.label}: relay closed: {self.stderr_tail()}')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f'{self.label}: timeout reading {n} bytes')
                self._cond.wait(remaining)
            data = bytes(self._buf[:n])
            del self._buf[:n]
            return data

    def recv_some(self, timeout: float) -> bytes:
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._buf:
                if self._eof:
                    raise StreamClosed(f'{self.label}: relay closed')
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return b''
                self._cond.wait(remaining)
            data = bytes(self._buf)
            self._buf.clear()
            return data

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
