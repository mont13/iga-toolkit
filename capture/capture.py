#!/usr/bin/env python3
"""Snímek z kamery s kontrolou kvality (OAK-D přes DepthAI, OpenCV kamera, nebo adresář).

Příklady (spouštěj z kořenového adresáře iga-toolkit; config/lab.yaml = vyplněná kopie config/lab_ur5e.example.yaml):
  python capture/capture.py --config config/lab.yaml --selftest
  python capture/capture.py --config config/lab.yaml --out data/test_snimek
  python capture/capture.py --config config/lab.yaml --out data/serie --n 5 --interval 2 --reference data/test_snimek/rgb.png

Snímek se uloží jen tehdy, když projde kontrolou ostrosti, expozice a (s referencí) kontrolou,
že se nepohnulo pozadí. S --force se uloží i tak a ve frame_meta.json je zapsáno, že neprošel.
Návratové kódy: 0 vše v pořádku, 2 některý snímek neprošel kontrolou, 1 chyba kamery/konfigurace.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from capture.cameras import CameraError, make_camera  # noqa: E402
from capture.frames import save_frame  # noqa: E402
from capture.quality import check_frame, sharpness  # noqa: E402
from common.config import ConfigError, load_config  # noqa: E402
from common.util import dumps, say, write_json  # noqa: E402


def _summary(frame) -> dict:
    out = {'rgb': {'shape': list(frame.rgb.shape), 'dtype': str(frame.rgb.dtype),
                   'mean': float(frame.rgb.mean())}}
    for key in ('depth_mm', 'depth_aligned_mm', 'amplitude'):
        arr = getattr(frame, key)
        if arr is None:
            out[key] = None
            continue
        arr = np.asarray(arr)
        valid = arr[arr > 0] if np.issubdtype(arr.dtype, np.number) else arr.ravel()
        out[key] = {'shape': list(arr.shape), 'dtype': str(arr.dtype),
                    'valid_fraction': float((arr > 0).mean()) if arr.size else 0.0,
                    'min_valid': float(valid.min()) if valid.size else None,
                    'median_valid': float(np.median(valid)) if valid.size else None,
                    'max': float(arr.max()) if arr.size else None}
    return out


def selftest(cfg: dict, out: Path | None) -> int:
    ccfg = cfg['camera']
    say(f'Samotest kamery: typ {ccfg["type"]}')
    if ccfg['type'] == 'oak':
        try:
            from capture.cameras import import_depthai
            dai = import_depthai()
            say(f'  DepthAI {getattr(dai, "__version__", "?")}')
            devices = dai.Device.getAllAvailableDevices() if hasattr(dai.Device, 'getAllAvailableDevices') else []
            say(f'  nalezená zařízení: {len(devices)}')
            for d in devices:
                say(f'    - {getattr(d, "name", "?")} {getattr(d, "deviceId", "") or getattr(d, "mxid", "")} '
                    f'stav {getattr(d, "state", "?")}')
        except CameraError as exc:
            say('CHYBA: ' + str(exc))
            return 1
    try:
        with make_camera(cfg) as cam:
            say('  informace o kameře:')
            say(dumps(cam.info()))
            t0 = time.monotonic()
            frame = cam.grab()
            say(f'  snímek získán za {time.monotonic() - t0:.2f} s')
            say(dumps(_summary(frame)))
            intr = cam.intrinsics()
            say('  parametry kamery (intrinsics): ' + (dumps(intr) if intr else 'nejsou k dispozici (změř šachovnicí: calib/intrinsics.py)'))
            q = check_frame(frame.rgb, None, cfg['quality'])
            say('  kontrola kvality: ' + ('OK' if q['ok'] else 'NEPROŠLO: ' + '; '.join(q['reasons'])))
            say(dumps(q['metrics']))
            if out is not None:
                files = save_frame(frame, out, extra_meta={'selftest': True, 'quality': q})
                if intr and not (out / 'intrinsics.json').exists():
                    write_json(out / 'intrinsics.json', intr)
                say(f'  uloženo do {out.resolve()}: {", ".join(files.values())}')
    except CameraError as exc:
        say('CHYBA: ' + str(exc))
        return 1
    except FileExistsError as exc:
        say('CHYBA: ' + str(exc))
        return 1
    say('Samotest dokončen.')
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', required=True, help='konfigurační YAML/JSON')
    parser.add_argument('--out', help='výstupní adresář (pro --n > 1 podadresáře 0001, 0002, ...)')
    parser.add_argument('--selftest', action='store_true', help='vypiš verze, zařízení, parametry a zkus jeden snímek')
    parser.add_argument('--reference', help='referenční snímek relace (rgb.png); bez něj je referencí 1. snímek běhu')
    parser.add_argument('--static-mask', help='maska statického pozadí (PNG, nenulové = pozadí); bez ní celý obraz')
    parser.add_argument('--n', type=int, default=1, help='počet snímků')
    parser.add_argument('--interval', type=float, default=0.0, help='pauza mezi snímky v sekundách')
    parser.add_argument('--force', action='store_true', help='uložit i snímek, který neprošel kontrolou')
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
    except (ConfigError, OSError) as exc:
        say(f'CHYBA konfigurace: {exc}')
        return 1
    out = Path(args.out) if args.out else None
    if args.selftest:
        return selftest(cfg, out)
    if out is None:
        say('CHYBA: chybí --out (kam uložit snímky).')
        return 1
    reference = None
    if args.reference:
        reference = cv2.imread(args.reference, cv2.IMREAD_COLOR)
        if reference is None:
            say(f'CHYBA: referenční snímek {args.reference} nejde přečíst.')
            return 1
    static_mask = None
    if args.static_mask:
        static_mask = cv2.imread(args.static_mask, cv2.IMREAD_GRAYSCALE)
        if static_mask is None:
            say(f'CHYBA: masku {args.static_mask} nejde přečíst.')
            return 1
    failed = 0
    ref_sharp = None
    try:
        with make_camera(cfg) as cam:
            intr = cam.intrinsics()
            for i in range(max(1, args.n)):
                if i and args.interval > 0:
                    time.sleep(args.interval)
                frame = cam.grab()
                if reference is not None and ref_sharp is None and reference.shape == frame.rgb.shape:
                    ref_sharp = sharpness(reference, static_mask)
                q = check_frame(frame.rgb, reference, cfg['quality'], static_mask=static_mask,
                                reference_sharpness=ref_sharp)
                target = out if args.n == 1 else out / f'{i + 1:04d}'
                label = f'snímek {i + 1}/{args.n}'
                if q['ok'] or args.force:
                    files = save_frame(frame, target, extra_meta={'quality': q, 'forced': bool(args.force and not q['ok']),
                                                                   'reference': args.reference})
                    if intr and not (out / 'intrinsics.json').exists():
                        write_json(out / 'intrinsics.json', intr)
                    state = 'OK' if q['ok'] else 'NEPROŠEL KONTROLOU, uložen kvůli --force'
                    say(f'{label}: {state} -> {target.resolve()} ({", ".join(files.values())})')
                if not q['ok']:
                    failed += 1
                    if not args.force:
                        say(f'{label}: NEULOŽEN - ' + '; '.join(q['reasons']))
                    if q['camera_moved']:
                        say('  Pozor: vypadá to, že se kamera pohnula. Pokud ano, je potřeba nová kalibrace.')
                if reference is None and q['ok']:
                    reference = frame.rgb.copy()
                    ref_sharp = sharpness(reference, static_mask)
    except CameraError as exc:
        say('CHYBA kamery: ' + str(exc))
        return 1
    except FileExistsError as exc:
        say('CHYBA: ' + str(exc) + ' (zvol nový --out, nic se nepřepisuje)')
        return 1
    if failed:
        say(f'Kontrolou neprošlo {failed} z {args.n} snímků.')
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
