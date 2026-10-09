"""Session directory + event log (the run protocol and error log of the lab day)."""
from __future__ import annotations

import shutil
import time
import traceback
from pathlib import Path

from common.util import append_jsonl, sha256_file, stamp, utc_now, write_json


class EventLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event: dict) -> None:
        row = {'utc': utc_now(), 't_mono': time.monotonic()}
        row.update(event)
        append_jsonl(self.path, row)

    def error(self, where: str, exc: BaseException) -> None:
        self({'event': 'error', 'where': where, 'type': type(exc).__name__, 'message': str(exc),
              'traceback': traceback.format_exc()[-3000:]})


def new_session_dir(root: str | Path, name: str) -> Path:
    path = Path(root) / f'{name}_{stamp()}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def copy_with_hash(src: str | Path, dst_dir: Path, name: str | None = None) -> dict:
    src = Path(src)
    dst = Path(dst_dir) / (name or src.name)
    shutil.copy2(src, dst)
    return {'source': str(src.resolve()), 'copy': dst.name, 'sha256': sha256_file(dst)}


def write_session_json(session_dir: Path, data: dict) -> None:
    write_json(Path(session_dir) / 'session.json', data)
