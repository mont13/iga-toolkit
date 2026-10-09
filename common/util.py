"""Small shared helpers: time, hashing, JSON I/O, path bootstrap."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

TOOLKIT_ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def stamp() -> str:
    """Filesystem-friendly UTC timestamp, e.g. 20261023T081500Z."""
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')


def mono() -> float:
    return time.monotonic()


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _default(value: Any):
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.bool_,)):
            return bool(value)
    except ImportError:  # pragma: no cover
        pass
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'not JSON serializable: {type(value)!r}')


def to_jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_default, allow_nan=True))


def dumps(value: Any, indent: int | None = 2) -> str:
    return json.dumps(value, default=_default, ensure_ascii=False, indent=indent)


def write_json(path: str | os.PathLike, value: Any) -> Path:
    """Atomic JSON write (temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
        stream.write(dumps(value) + '\n')
    os.replace(tmp, path)
    return path


def read_json(path: str | os.PathLike) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def append_jsonl(path: str | os.PathLike, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(dumps(value, indent=None) + '\n')


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | os.PathLike, rows: Iterable[Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(dumps(row, indent=None) + '\n')
    return path


def finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def say(message: str) -> None:
    """Operator-facing console message (Czech)."""
    print(message, flush=True)


def bootstrap_path() -> None:
    """Allow `python calib/pointer_calibration.py` as well as `python -m calib.pointer_calibration`."""
    root = str(TOOLKIT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
