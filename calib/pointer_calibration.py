#!/usr/bin/env python3
"""Camera-to-robot calibration with a pointer held by the gripper (plan 4.3 step 1, ~15 min).

  table : operator touches the table with the pointer tip at >= 3 places (jogging on the pendant
          or freedrive); Enter records the TCP from RTDE -> table plane. No motion is commanded.
  run   : robot visits 8 points (4 low, 4 high) slowly, each confirmed by Enter; at each point a
          photo is taken and the operator clicks the pointer tip; solvePnP -> camera pose in the
          robot frame; then 2 check points. Gates: RMS residual <= 1.5 px, check error <= 2 mm.
  solve : recompute from a saved points.json (offline).

The pointer tip position is the robot's actual TCP (RTDE actual_TCP_pose with the pointer TCP
active in the installation) - it is read from the robot, never estimated.
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from calib.solve import check_errors, default_points, fit_table, solve_pnp
from common.config import load_config
from common.keys import ENTER, KeyListener, StopRequested
from common.session import EventLog
from common.util import read_json, say, sha256_file, stamp, utc_now, write_json
from geometry.camera import CALIBRATION_SCHEMA, CameraModel
from geometry.planes import Plane
from robot.robot import Robot, make_backend, operator_ack_real_robot
from robot.safety import SafetyGuard, tool_down_pose

TABLE_SCHEMA = 'iga-toolkit/table-plane/v1'


def load_table(path: str | None, cfg: dict) -> tuple[Plane, dict]:
    if path:
        data = read_json(path)
        return Plane.from_dict(data['plane']), data
    if cfg['table'].get('z_m') is not None:
        say(f'POZOR: rovina stolu jen z konfigurace (table.z_m = {cfg["table"]["z_m"]}), ne z měření hrotem.')
        return Plane.horizontal(float(cfg['table']['z_m'])), {'source': 'config table.z_m'}
    raise SystemExit('chybí rovina stolu: spusť nejdřív "table" nebo vyplň table.z_m')


def connect(cfg, keys, log, table, world=None):
    operator_ack_real_robot(cfg, keys)
    backend = make_backend(cfg, keys.stop_event, log)
    robot = Robot(cfg, backend, SafetyGuard(cfg, table), keys, log)
    keys.on_stop = lambda reason: robot.stop(reason)
    robot.check_ready()
    return robot


def cmd_table(args, cfg, keys) -> int:
    out = Path(args.out)
    log = EventLog(out.parent / 'calibration_events.jsonl')
    backend = make_backend(cfg, keys.stop_event, log)      # read-only use: no motion commands here
    robot = Robot(cfg, backend, SafetyGuard(cfg, None), keys, log)
    try:
        tcp = robot.check_tcp('pointer')
        pts = []
        need = int(cfg['calibration']['table_points_min'])
        say('Měření roviny stolu: na pendantu (nebo volným pohybem) přiveď hrot tak, aby se lehce dotkl stolu.\n'
            'Ideálně 4 místa v rozích pracovního prostoru. Program jen čte polohu, sám se nehýbe.')
        while True:
            key = keys.ask(f'Bod {len(pts) + 1}: hrot se dotýká stolu?', {ENTER: 'zapsat polohu', 'f': 'hotovo'})
            if key == 'f':
                if len(pts) >= need:
                    break
                say(f'potřeba aspoň {need} body')
                continue
            p = robot.tcp_pose()
            pts.append(p[:3])
            say(f'  zapsáno {np.round(p[:3], 4).tolist()}')
        plane, res = fit_table(pts)
        data = {'schema': TABLE_SCHEMA, 'created_utc': utc_now(), 'points_xyz_m': pts, 'plane': plane.to_dict(),
                'residuals_mm': res, 'tilt_deg': plane.tilt_deg(), 'tcp_offset': tcp, 'config_sha256': cfg['_sha256']}
        write_json(out, data)
        say(f'Rovina stolu: sklon {plane.tilt_deg():.2f}°, odchylky bodů {np.round(res, 2).tolist()} mm -> {out}')
        if max(abs(r) for r in res) > 1.0:
            say('POZOR: některý bod je > 1 mm mimo rovinu - zkontroluj dotyky.')
        return 0
    finally:
        robot.close()


def capture_still(camera, cfg):
    from capture.quality import check_frame
    for _ in range(3):
        frame = camera.grab()
        q = check_frame(frame.rgb, None, cfg['quality'])
        if q['ok']:
            return frame, q
        say('  snímek neprošel kontrolou: ' + '; '.join(q['reasons']))
        time.sleep(0.5)
    return frame, q


def cmd_run(args, cfg, keys, clicker=None, synthetic=None) -> int:
    out = Path(args.out_dir or (Path(cfg['session_root']) / f'calib_{stamp()}'))
    out.mkdir(parents=True, exist_ok=True)
    (out / 'images').mkdir(exist_ok=True)
    log = EventLog(out / 'calibration_events.jsonl')
    table, table_rec = load_table(args.table, cfg)
    from capture.cameras import make_camera
    camera = make_camera(cfg, synthetic=synthetic)
    camera.open()
    robot = None
    try:
        if args.intrinsics or cfg.get('intrinsics_file'):
            intr = read_json(args.intrinsics or cfg['intrinsics_file'])
        else:
            intr = camera.intrinsics()
            if intr is None:
                raise SystemExit('kamera nedává vnitřní parametry - spusť calib/intrinsics.py (šachovnice)')
        write_json(out / 'intrinsics.json', intr)
        K, dist = np.asarray(intr['K'], float), np.asarray(intr.get('dist') or [], float)
        w, h = intr['image_size']
        robot = connect(cfg, keys, log, table)
        tcp = robot.check_tcp('pointer')
        if table_rec.get('tcp_offset'):
            d = float(np.linalg.norm(np.asarray(tcp[:3]) - np.asarray(table_rec['tcp_offset'][:3])))
            if d > 0.001:
                raise SystemExit(f'aktivní TCP se liší od TCP při měření stolu o {d * 1000:.1f} mm - '
                                 'vyber TCP hrotu na pendantu (jinak by hrot narazil do stolu)')
        c = cfg['calibration']
        if float(c['low_above_table_m']) < float(cfg['safety']['min_tcp_above_table_m']):
            raise SystemExit('calibration.low_above_table_m je pod safety.min_tcp_above_table_m')
        points, checks = default_points(cfg, table)
        z_safe = max(p[2] for p in points + checks) + float(c['approach_above_m'])
        v, cap = float(c['speed_mps']), float(c['speed_mps'])
        if clicker is None:
            from calib.click_ui import click_tip
            clicker = lambda img, title, hint, robot_xyz: click_tip(img, title, hint)
        say(f'Kalibrace: {len(points)} bodů + {len(checks)} kontrolní, rychlost {v} m/s. TCP hrotu {np.round(tcp[:3], 4).tolist()}')
        if not keys.confirm('První pohyb: robot pojede do domácí polohy. Prostor je volný?'):
            raise StopRequested('obsluha nepotvrdila první pohyb')
        robot.movej_home()
        ready = list(robot.movej_ready()['final']['actual_TCP_pose'])     # lines start inside the safe box
        records = []

        def visit(i: int, target, kind: str, camera_model: CameraModel | None):
            above = tool_down_pose(cfg, target[0], target[1], z_safe)
            pose = tool_down_pose(cfg, *target)
            if not keys.confirm(f'{kind} {i}: jet na {np.round(target, 3).tolist()}?'):
                raise StopRequested('obsluha nepotvrdila pohyb')
            robot.movel(above, v=v, cap=cap, purpose=f'{kind}{i} nad')
            robot.movel(pose, v=v, cap=cap, purpose=f'{kind}{i}')
            time.sleep(0.5)
            st = robot.state()
            actual = list(st['actual_TCP_pose'])
            frame, q = capture_still(camera, cfg)
            img_path = out / 'images' / f'{kind}{i:02d}.png'
            cv2.imwrite(str(img_path), frame.rgb)
            hint = camera_model.project([actual[:3]])[0] if camera_model is not None else None
            uv = clicker(frame.rgb, f'{kind} {i}: klikni na spicku hrotu', hint, actual[:3])
            rec = {'kind': kind, 'index': i, 'target_xyz_m': list(target), 'actual_tcp_pose': actual,
                   'tcp_offset': list(st['tcp_offset']), 'clicked_px': None if uv is None else list(uv),
                   'image': f'images/{img_path.name}', 'image_sha256': sha256_file(img_path),
                   'quality': q['metrics'], 't_utc': utc_now()}
            robot.movel(above, v=v, cap=cap, purpose=f'{kind}{i} zpět nahoru')
            log({'event': 'calibration_point', **rec})
            return rec

        for i, p in enumerate(points, 1):
            records.append(visit(i, p, 'P', None))
        used = [r for r in records if r['clicked_px'] is not None]
        if len(used) < 6:
            raise SystemExit('málo kliknutých bodů (< 6)')
        sol = solve_pnp([r['actual_tcp_pose'][:3] for r in used], [r['clicked_px'] for r in used], K, dist)
        cam = CameraModel(K, dist, w, h, sol['rvec'], sol['tvec'])
        for r, e in zip(used, sol['residuals_px']):
            r['residual_px'] = float(e)
        say('Zbytkové chyby (px): ' + ', '.join(f'P{r["index"]}={r["residual_px"]:.2f}' for r in used)
            + f'  RMS={sol["rms_px"]:.2f}')
        check_recs = [visit(i, p, 'K', cam) for i, p in enumerate(checks, 1)]
        clicked = [r for r in check_recs if r['clicked_px'] is not None]
        errs = check_errors(cam, [r['clicked_px'] for r in clicked], [r['actual_tcp_pose'][:3] for r in clicked])
        for r, e in zip(clicked, errs):
            r.update(e)
        robot.movel(ready, v=v, cap=cap, purpose='ready')
        robot.movej_home()
        gate_px, gate_mm = float(c['gate_rms_px']), float(c['gate_check_mm'])
        check_max = max((e['error_mm'] for e in errs), default=float('inf'))
        status = 'PASS' if (sol['rms_px'] <= gate_px and len(errs) == len(checks) and check_max <= gate_mm) else 'FAIL'
        record = {'schema': CALIBRATION_SCHEMA, 'created_utc': utc_now(), 'status': status,
                  'gates': {'rms_px': gate_px, 'check_mm': gate_mm, 'rms_px_value': sol['rms_px'],
                            'max_residual_px': sol['max_px'], 'check_max_mm': check_max},
                  **cam.to_dict(), 'intrinsics_source': intr.get('source'), 'intrinsics': intr,
                  'table_plane': table.to_dict(), 'table_record': table_rec, 'pointer_tcp_offset': tcp,
                  'points': records, 'check_points': check_recs, 'solve_method': sol['method'],
                  'robot': {'model': cfg['robot'].get('model'), 'serial': cfg['robot'].get('serial')},
                  'config_sha256': cfg['_sha256']}
        write_json(out / 'calibration.json', record)
        write_json(out / 'points.json', {'points': records, 'check_points': check_recs, 'intrinsics': intr,
                                         'table_plane': table.to_dict()})
        last = cv2.imread(str(out / records[-1]['image']))
        for r in records + check_recs:
            if r['clicked_px'] is None:
                continue
            pr = cam.project([r['actual_tcp_pose'][:3]])[0]
            cv2.drawMarker(last, tuple(int(round(v_)) for v_ in r['clicked_px']), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
            cv2.circle(last, tuple(int(round(v_)) for v_ in pr), 6, (0, 255, 0), 1)
        cv2.imwrite(str(out / 'overlay.png'), last)
        say(f'\nKalibrace {status}: RMS {sol["rms_px"]:.2f} px (limit {gate_px}), max {sol["max_px"]:.2f} px; '
            f'kontrolní body ' + ', '.join(f'{e["error_mm"]:.2f} mm' for e in errs) + f' (limit {gate_mm} mm)')
        say(f'Soubor: {out / "calibration.json"} -> zapiš do konfigurace jako calibration_file')
        if status != 'PASS':
            say('Kalibrace NEPROŠLA: zkontroluj TCP hrotu, klikej přesněji (zoom), body víc rozprostři; opakuj.')
        return 0 if status == 'PASS' else 3
    finally:
        camera.close()
        if robot is not None:
            robot.close()


def cmd_solve(args, cfg) -> int:
    data = read_json(args.points)
    intr = data['intrinsics']
    recs = [r for r in data['points'] if r.get('clicked_px')]
    sol = solve_pnp([r['actual_tcp_pose'][:3] for r in recs], [r['clicked_px'] for r in recs], intr['K'], intr.get('dist') or [])
    cam = CameraModel(intr['K'], intr.get('dist') or [], *intr['image_size'], sol['rvec'], sol['tvec'])
    checks = [r for r in data['check_points'] if r.get('clicked_px')]
    errs = check_errors(cam, [r['clicked_px'] for r in checks], [r['actual_tcp_pose'][:3] for r in checks])
    print({'rms_px': sol['rms_px'], 'max_px': sol['max_px'], 'check_mm': [e['error_mm'] for e in errs]})
    return 0


def main(argv=None, clicker=None, synthetic=None, keys=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['table', 'run', 'solve'])
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', help='table: output JSON')
    ap.add_argument('--out-dir', help='run: output directory')
    ap.add_argument('--table', help='run: table plane JSON from the "table" step')
    ap.add_argument('--intrinsics', help='run: intrinsics JSON (else from the camera, e.g. OAK EEPROM)')
    ap.add_argument('--points', help='solve: points.json')
    args = ap.parse_args(argv)
    cfg = load_config(args.config, validate_for='calibrate' if args.command != 'solve' else 'any')
    if args.command == 'solve':
        return cmd_solve(args, cfg)
    own_keys = keys is None
    keys = keys or KeyListener()
    keys.start()
    try:
        if args.command == 'table':
            if not args.out:
                raise SystemExit('--out je povinné')
            return cmd_table(args, cfg, keys)
        return cmd_run(args, cfg, keys, clicker, synthetic)
    finally:
        if own_keys:
            keys.close()


if __name__ == '__main__':
    sys.exit(main())
