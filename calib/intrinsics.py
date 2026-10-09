#!/usr/bin/env python3
"""Camera intrinsics: from the device (OAK factory calibration in EEPROM) or from a chessboard.

  from-camera : python calib/intrinsics.py from-camera --config config/lab.yaml --out intrinsics.json
  chessboard  : python calib/intrinsics.py chessboard --config config/lab.yaml --out intrinsics.json \
                    --cols 9 --rows 6 --square-mm 25 [--images DIR | --capture 20]
cols/rows = INNER corners. Intrinsics are valid only for the image size they were measured at.
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from common.config import load_config
from common.keys import ENTER, KeyListener
from common.util import say, utc_now, write_json
from geometry.camera import INTRINSICS_SCHEMA


def find_corners(gray: np.ndarray, cols: int, rows: int):
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(gray, (cols, rows), flags)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate(images: list[np.ndarray], cols: int, rows: int, square_m: float) -> dict:
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    obj_pts, img_pts, used = [], [], []
    size = None
    for i, img in enumerate(images):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        size = gray.shape[::-1]
        c = find_corners(gray, cols, rows)
        if c is not None:
            obj_pts.append(objp)
            img_pts.append(c)
            used.append(i)
    if len(used) < 10:
        raise SystemExit(f'šachovnice nalezena jen na {len(used)} snímcích (potřeba aspoň 10, doporučeno 20)')
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    per_view = []
    for o, ip, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=2)))))
    return {'schema': INTRINSICS_SCHEMA, 'source': 'chessboard', 'created_utc': utc_now(), 'K': K.tolist(),
            'dist': dist.ravel().tolist(), 'image_size': list(size), 'rms_px': float(rms), 'n_views': len(used),
            'per_view_rms_px': per_view, 'board': {'inner_cols': cols, 'inner_rows': rows, 'square_m': square_m},
            'pixel_convention': 'OpenCV: pixel centres at integer (u, v)'}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['from-camera', 'chessboard'])
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cols', type=int, default=9)
    ap.add_argument('--rows', type=int, default=6)
    ap.add_argument('--square-mm', type=float, default=25.0)
    ap.add_argument('--images', help='directory with chessboard images (png/jpg)')
    ap.add_argument('--capture', type=int, default=20, help='live: number of views to collect')
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} už existuje - zvol nový název')
    if args.command == 'from-camera':
        from capture.cameras import make_camera
        with make_camera(cfg) as cam:
            intr = cam.intrinsics()
        if intr is None:
            raise SystemExit('kamera nemá uložené vnitřní parametry - použij chessboard')
        intr.setdefault('created_utc', utc_now())
        write_json(out, intr)
        say(f'Vnitřní parametry ({intr.get("source")}) -> {out}: K={np.round(np.asarray(intr["K"]), 2).tolist()}')
        return 0
    if args.images:
        files = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
        images = [cv2.imread(str(p)) for p in files]
    else:
        from capture.cameras import make_camera
        images = []
        keys = KeyListener().start()
        save_dir = out.parent / (out.stem + '_views')
        save_dir.mkdir(parents=True, exist_ok=True)
        try:
            with make_camera(cfg) as cam:
                while len(images) < args.capture:
                    if keys.ask(f'Pohled {len(images) + 1}/{args.capture}: natoč šachovnici jinak (náklon, okraje obrazu)',
                                {ENTER: 'vyfotit', 'f': 'hotovo'}) == 'f':
                        break
                    img = cam.grab().rgb
                    if find_corners(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), args.cols, args.rows) is None:
                        say('  šachovnice nenalezena, zkus znovu')
                        continue
                    cv2.imwrite(str(save_dir / f'view_{len(images):02d}.png'), img)
                    images.append(img)
        finally:
            keys.close()
    result = calibrate(images, args.cols, args.rows, args.square_mm / 1000.0)
    write_json(out, result)
    say(f'Šachovnice: RMS {result["rms_px"]:.3f} px z {result["n_views"]} pohledů -> {out}')
    if result['rms_px'] > 1.0:
        say('POZOR: RMS > 1 px - zkontroluj ostrost a rovinnost šachovnice')
    return 0


if __name__ == '__main__':
    sys.exit(main())
