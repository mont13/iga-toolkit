"""Frame container and lossless save/load (PNG + JSON).

Conventions:
  rgb               HxWx3 uint8, OpenCV BGR channel order
  depth_mm          raw ToF depth (its own sensor grid), uint16 millimetres, 0 = invalid
  depth_aligned_mm  ToF depth aligned to the RGB image grid, uint16 millimetres, 0 = invalid
  amplitude         ToF amplitude (any dtype); stored as 16-bit PNG, png = amplitude * scale
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.util import read_json, write_json

FRAME_SCHEMA = 'iga-toolkit/frame/v1'
FILES = {'rgb': 'rgb.png', 'depth_mm': 'depth.png', 'depth_aligned_mm': 'depth_aligned.png',
         'amplitude': 'amplitude.png'}
META_FILE = 'frame_meta.json'


@dataclass
class Frame:
    rgb: np.ndarray
    depth_mm: np.ndarray | None = None
    depth_aligned_mm: np.ndarray | None = None
    amplitude: np.ndarray | None = None
    t_utc: str = ''
    t_mono: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) of the RGB image."""
        return int(self.rgb.shape[1]), int(self.rgb.shape[0])

    def gray(self) -> np.ndarray:
        return cv2.cvtColor(self.rgb, cv2.COLOR_BGR2GRAY) if self.rgb.ndim == 3 else self.rgb


def _as_uint16_depth(name: str, depth: np.ndarray) -> np.ndarray:
    arr = np.asarray(depth)
    if arr.ndim != 2:
        raise ValueError(f'{name}: depth must be a 2D array, got shape {arr.shape}')
    if arr.dtype == np.uint16:
        return arr
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f'{name}: depth must be integer millimetres (uint16), got {arr.dtype}; '
                         'convert metres to mm explicitly before saving')
    if arr.size and (arr.min() < 0 or arr.max() > 65535):
        raise ValueError(f'{name}: depth values outside 0..65535 mm')
    return arr.astype(np.uint16)


def _amplitude_to_png(amp: np.ndarray) -> tuple[np.ndarray, float, str]:
    arr = np.asarray(amp)
    dtype = str(arr.dtype)
    if arr.dtype == np.uint16:
        return arr, 1.0, dtype
    if np.issubdtype(arr.dtype, np.integer):
        if arr.size and (arr.min() < 0 or arr.max() > 65535):
            raise ValueError('amplitude integer values outside 0..65535')
        return arr.astype(np.uint16), 1.0, dtype
    data = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    data = np.clip(data, 0.0, None)
    peak = float(data.max()) if data.size else 0.0
    scale = 65535.0 / peak if peak > 0 else 1.0
    return np.clip(np.round(data * scale), 0, 65535).astype(np.uint16), scale, dtype


def _write_png(path: Path, image: np.ndarray) -> None:
    tmp = path.with_name('.' + path.stem + '.tmp.png')
    if not cv2.imwrite(str(tmp), image):
        raise OSError(f'cannot write image {path}')
    os.replace(tmp, path)


def save_frame(frame: Frame, out_dir: str | os.PathLike, overwrite: bool = False,
               extra_meta: dict | None = None) -> dict[str, str]:
    """Save a frame into out_dir. Returns {key: relative file name}. Never overwrites unless asked."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rgb = np.asarray(frame.rgb)
    if rgb.dtype != np.uint8 or rgb.ndim not in (2, 3):
        raise ValueError(f'rgb must be uint8 HxWx3 (BGR), got {rgb.dtype} {rgb.shape}')
    targets = [out / FILES['rgb'], out / META_FILE]
    if not overwrite:
        existing = [str(p) for p in targets + [out / f for f in FILES.values()] if p.exists()]
        if existing:
            raise FileExistsError('frame files already exist (not overwriting): ' + ', '.join(existing))
    files: dict[str, str] = {}
    _write_png(out / FILES['rgb'], np.ascontiguousarray(rgb))
    files['rgb'] = FILES['rgb']
    meta: dict[str, Any] = {'schema': FRAME_SCHEMA, 't_utc': frame.t_utc, 't_mono': frame.t_mono,
                            'rgb_shape': list(rgb.shape), 'color_order': 'BGR',
                            'depth_units': 'uint16 millimetres, 0 = invalid', 'meta': frame.meta}
    for key in ('depth_mm', 'depth_aligned_mm'):
        arr = getattr(frame, key)
        if arr is not None:
            depth = _as_uint16_depth(key, arr)
            _write_png(out / FILES[key], np.ascontiguousarray(depth))
            files[key] = FILES[key]
            valid = depth > 0
            meta[key + '_shape'] = list(depth.shape)
            meta[key + '_valid_fraction'] = float(valid.mean()) if depth.size else 0.0
    if frame.amplitude is not None:
        png, scale, dtype = _amplitude_to_png(frame.amplitude)
        _write_png(out / FILES['amplitude'], np.ascontiguousarray(png))
        files['amplitude'] = FILES['amplitude']
        meta['amplitude_png_scale'] = scale
        meta['amplitude_dtype'] = dtype
        meta['amplitude_shape'] = list(np.asarray(frame.amplitude).shape)
    meta['files'] = files
    if extra_meta:
        meta.update(extra_meta)
    write_json(out / META_FILE, meta)
    files['meta'] = META_FILE
    return files


def load_frame(in_dir: str | os.PathLike) -> Frame:
    """Inverse of save_frame (works also for a directory with only rgb.png)."""
    src = Path(in_dir)
    meta_path = src / META_FILE
    meta = read_json(meta_path) if meta_path.exists() else {}
    rgb = cv2.imread(str(src / FILES['rgb']), cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(f'no readable {FILES["rgb"]} in {src}')
    arrays: dict[str, np.ndarray | None] = {}
    for key in ('depth_mm', 'depth_aligned_mm'):
        path = src / FILES[key]
        arrays[key] = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.exists() else None
    amp = None
    amp_path = src / FILES['amplitude']
    if amp_path.exists():
        png = cv2.imread(str(amp_path), cv2.IMREAD_UNCHANGED)
        scale = float(meta.get('amplitude_png_scale', 1.0))
        dtype = np.dtype(meta.get('amplitude_dtype', 'uint16'))
        if scale == 1.0 and np.issubdtype(dtype, np.integer):
            amp = png.astype(dtype)
        else:
            amp = (png.astype(np.float64) / scale).astype(dtype if np.issubdtype(dtype, np.floating) else np.float64)
    return Frame(rgb=rgb, depth_mm=arrays['depth_mm'], depth_aligned_mm=arrays['depth_aligned_mm'],
                 amplitude=amp, t_utc=meta.get('t_utc', ''), t_mono=float(meta.get('t_mono', 0.0)),
                 meta=meta.get('meta', {}))
