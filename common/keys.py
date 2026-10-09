"""Keyboard: emergency program stop + operator prompts from one reader thread.

STOP keys (q, Esc, space) trigger the stop callback immediately, even during a motion.
The software stop does NOT replace the robot's emergency stop button.
Prompts (Enter / letters) are served from the same reader, so keys are never lost.
"""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from typing import Callable

STOP_KEYS = {'q', '\x1b', ' '}
ENTER = '\n'


class StopRequested(RuntimeError):
    pass


class KeyListener:
    def __init__(self, on_stop: Callable[[str], None] | None = None, scripted: list[str] | None = None,
                 echo: Callable[[str], None] = print):
        self.on_stop = on_stop
        self.stop_event = threading.Event()
        self.stop_reason = ''
        self._queue: queue.Queue[str] = queue.Queue()
        self._scripted = list(scripted) if scripted is not None else None
        self._echo = echo
        self._running = False
        self._old_term = None

    # --- lifecycle ---------------------------------------------------------------
    def start(self) -> 'KeyListener':
        if self._scripted is not None or self._running:
            return self
        self._running = True
        if os.name == 'nt':
            threading.Thread(target=self._run_windows, daemon=True).start()
        elif sys.stdin.isatty():
            import termios
            import tty
            fd = sys.stdin.fileno()
            self._old_term = termios.tcgetattr(fd)
            tty.setcbreak(fd)
            threading.Thread(target=self._run_posix, daemon=True).start()
        else:
            threading.Thread(target=self._run_lines, daemon=True).start()
        return self

    def close(self) -> None:
        self._running = False
        if self._old_term is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._old_term)
            self._old_term = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # --- readers -------------------------------------------------------------------
    def _handle(self, ch: str) -> None:
        if ch == '\r':
            ch = ENTER
        if ch in STOP_KEYS:
            self.trigger_stop('klávesa ' + {'\x1b': 'Esc', ' ': 'mezerník'}.get(ch, ch))
        self._queue.put(ch)

    def _run_posix(self) -> None:
        import select
        fd = sys.stdin.fileno()
        while self._running:
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                data = os.read(fd, 32).decode(errors='ignore')
                for ch in data:
                    self._handle(ch.lower())

    def _run_windows(self) -> None:  # pragma: no cover - Windows only
        import msvcrt
        while self._running:
            if msvcrt.kbhit():
                self._handle(msvcrt.getwch().lower())
            else:
                time.sleep(0.05)

    def _run_lines(self) -> None:
        for line in sys.stdin:
            for ch in line.strip().lower() or ENTER:
                self._handle(ch)
            if not self._running:
                break

    # --- API --------------------------------------------------------------------------
    def trigger_stop(self, reason: str) -> None:
        first = not self.stop_event.is_set()
        self.stop_event.set()
        self.stop_reason = reason
        if first:
            if self.on_stop:              # send the stop first, print afterwards
                try:
                    self.on_stop(reason)
                except Exception as exc:  # stop must never raise into the reader thread
                    self._echo(f'!!! chyba při zastavování: {exc} - STISKNI NOUZOVÉ TLAČÍTKO')
            self._echo(f'\n!!! STOP ({reason}) - program robota zastaven. Fyzické nouzové tlačítko zůstává hlavní ochranou.')

    def interactive_tty(self) -> bool:
        """True when single keys (q/Esc/space) stop the robot immediately (not only after Enter)."""
        return self._scripted is None and (os.name == 'nt' or sys.stdin.isatty())

    def check(self) -> None:
        if self.stop_event.is_set():
            raise StopRequested(self.stop_reason)

    def clear_stop(self) -> None:
        self.stop_event.clear()
        self.stop_reason = ''

    def ask(self, prompt: str, choices: dict[str, str], timeout: float | None = None) -> str:
        """Wait for one of the choice keys. Enter is '\\n'. Returns the key."""
        legend = ', '.join(f'{"Enter" if k == ENTER else k} = {v}' for k, v in choices.items())
        self._echo(f'{prompt}  [{legend}]')
        if self._scripted is not None:
            if not self._scripted:
                raise StopRequested('skriptované odpovědi došly')
            answer = self._scripted.pop(0)
            if answer == 'STOP':
                self.trigger_stop('skriptovaný stop')
                raise StopRequested(self.stop_reason)
            if answer not in choices:
                raise ValueError(f'scripted answer {answer!r} not in {list(choices)}')
            self._echo(f'  -> {answer!r} (skriptováno)')
            return answer
        while not self._queue.empty():   # drop stale keys pressed before the prompt
            self._queue.get_nowait()
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                key = self._queue.get(timeout=remaining if remaining is not None else 0.2)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError('operator did not answer')
                continue
            if key in STOP_KEYS and key not in choices:
                raise StopRequested(self.stop_reason)
            if key in choices:
                return key

    def confirm(self, prompt: str) -> bool:
        """Enter = yes, n = no; STOP keys raise StopRequested."""
        return self.ask(prompt, {ENTER: 'ano, pokračovat', 'n': 'ne'}) == ENTER
