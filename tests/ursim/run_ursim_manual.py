#!/usr/bin/env python3
"""Fallback mode 4.8 in an isolated URSim container: calibration + 3 layouts measured with the pointer
(one with an absent object) + labels + comparison with the virtual truth + the evaluator of the main mode.

Robot motions are real URSim controller motions (UR3, PolyScope 5.22): HOME/READY joint moves, approach at
the transfer height, descent to 3 mm above the top, the 1 mm steps chosen by the simulated operator and the
touches read from RTDE. URSim has no camera, no objects and no operator: the camera is the synthetic renderer
of virtual objects that the simulated operator puts on the outlines with a hand error (sigma 3 mm, 3 deg);
the clicks of the calibration are simulated (0.3 px). The gripper is never commanded.

Usage: python tests/ursim/run_ursim_manual.py --config config/ursim.yaml --out runs/ursim/manual48_<stamp>
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.util import utc_now, write_json                                         # noqa: E402
from tests.pipeline_helpers import calibration_camera, synthetic_clicker, write_cfg  # noqa: E402


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _median(values):
    v = sorted(values)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else 0.5 * (v[len(v) // 2 - 1] + v[len(v) // 2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--layouts', type=int, default=3)
    ap.add_argument('--config', default='config/ursim.yaml')
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    report = {'started_utc': utc_now(), 'what': 'fallback mode 4.8 (collect/manual_measure.py) in URSim'}
    cfg1 = write_cfg(ROOT / args.config, out / 'cfg_calib.yaml', session_root=str(out / 'data'))
    import calib.pointer_calibration as pc
    from collect.scene_maker import AutoKeys
    cam, true_cam = calibration_camera(cfg1)
    rc = pc.main(['run', '--config', str(cfg1), '--out-dir', str(out / 'calib')],
                 clicker=synthetic_clicker(true_cam, 0.3, seed=11), synthetic=cam, keys=AutoKeys())
    calib = json.loads((out / 'calib' / 'calibration.json').read_text())
    report['calibration'] = {'rc': rc, 'status': calib['status'], 'gates': calib['gates'],
                             'pointer_tcp_offset': calib['pointer_tcp_offset'], 'seconds': time.monotonic() - t0}
    print(json.dumps(report['calibration']), flush=True)
    cfg2 = write_cfg(cfg1, out / 'cfg_manual.yaml', calibration_file=str(out / 'calib' / 'calibration.json'))
    from collect import manual_measure as mm
    t1 = time.monotonic()
    rc2 = mm.main(['--config', str(cfg2), '--session', 'T1', '--layouts', str(args.layouts), '--world-sim', '--auto'])
    session = sorted((out / 'data').glob('T1_*'))[-1]
    summary = json.loads((session / 'summary.json').read_text())
    report['manual'] = {'rc': rc2, 'session_dir': str(session), 'summary': summary, 'seconds': time.monotonic() - t1}
    metas = {p.parent.name: json.loads(p.read_text()) for p in sorted((session / 'layouts').glob('*/meta.json'))}
    report['layouts'] = {k: {'status': m['status'], 'condition': m.get('condition'), 'absent_id': m.get('absent_id'),
                             'duration_s': m.get('duration_s'), 'blob_check': {o: round(v['fraction'], 3) for o, v in
                                                                               (m.get('blob_check') or {}).items()
                                                                               if v.get('fraction') is not None}}
                         for k, m in metas.items()}
    from collect.make_labels import main as labels
    labels(['--session-dir', str(session)])
    report['labels'] = json.loads((session / 'dataset_summary.json').read_text())
    rows = _rows(session / 'dataset.jsonl')
    events = _rows(session / 'events.jsonl')
    truth = {e['layout_id']: e['objects'] for e in events if e.get('event') == 'test_world_truth'}
    per_row = []
    for r in rows:
        t = truth[r['layout_id']][r['object_id']]
        if r['present']:
            g, c = r['gt_robot_xyz_m'], t['center_xyz_m']
            per_row.append({'sample_id': r['sample_id'], 'error_3d_mm': 1000 * math.dist(g, c),
                            'error_xy_mm': 1000 * math.hypot(g[0] - c[0], g[1] - c[1]),
                            'error_z_mm': 1000 * (g[2] - c[2]), 'point_px': r['point_px']})
        else:
            per_row.append({'sample_id': r['sample_id'], 'present': False, 'truth_where': t['where'],
                            'parking_xy_m': r['parking_xy_m']})
    errs = [p['error_3d_mm'] for p in per_row if 'error_3d_mm' in p]
    report['truth_check'] = {'gate_mm': 2.0, 'n_present': len(errs), 'n_absent': sum('present' in p for p in per_row),
                             'max_error_3d_mm': max(errs), 'median_error_3d_mm': _median(errs),
                             'pass': max(errs) <= 2.0, 'rows': per_row}
    touches = [e for e in events if e.get('event') == 'touch']
    report['touches'] = {'count': len(touches), 'steps_total': sum(t['n_steps'] for t in touches),
                         'steps_per_touch_median': _median([t['n_steps'] for t in touches]),
                         'offset_from_plan_mm_max': max(t['offset_from_plan_norm_mm'] for t in touches),
                         'offset_from_plan_mm_median': _median([t['offset_from_plan_norm_mm'] for t in touches]),
                         'height_deviation_mm_max_abs': max(abs(t['height_deviation_mm']) for t in touches),
                         'touch_duration_s_median': _median([t['duration_s'] for t in touches]),
                         'refused_steps': sum(len(t['refused_steps']) for t in touches),
                         'rejected_touches': sum(len(t['rejected_touches']) for t in touches)}
    motions = [e for e in events if e.get('event') == 'motion']
    lin = [e for e in motions if e['kind'] == 'movel']
    joint = [e for e in motions if e['kind'] == 'movej']
    report['motions'] = {'count': len(motions), 'linear': len(lin), 'joint': len(joint),
                         'max_commanded_linear_mps': max(e['v'] for e in lin),
                         'max_tcp_speed_mps': max(e.get('max_tcp_speed_mps', 0) for e in motions),
                         'max_tcp_command_error_mm': 1000 * max(e.get('tcp_command_error_m', 0) or 0 for e in lin),
                         'joint_targets': sorted({e['purpose'] for e in joint}),
                         'total_motion_s': sum(e.get('duration_s', 0) for e in motions),
                         'gripper_commands': sum(e.get('event') == 'gripper' for e in events)}
    eval_dir = session / 'eval_oracle'
    preds = session / 'oracle.jsonl'
    preds.write_text(''.join(json.dumps({'sample_id': r['sample_id'], 'method': 'oracle', 'raw_text': r['answer'],
                                         'latency_s': 0.0}) + '\n' for r in rows))
    res = subprocess.run([sys.executable, str(ROOT / 'eval' / 'evaluate.py'), '--dataset', str(session / 'dataset.jsonl'),
                          '--predictions', str(preds), '--out-dir', str(eval_dir)], capture_output=True, text=True,
                         cwd=ROOT)
    report['eval_oracle'] = {'rc': res.returncode, 'stdout': res.stdout[-600:], 'stderr': res.stderr[-600:]}
    if res.returncode == 0:
        s = json.loads((eval_dir / 'summary.json').read_text())['methods']['oracle']['strict']
        report['eval_oracle'].update({k: s[k] for k in ('validity_strict', 'presence_accuracy', 'success_at_10',
                                                        'median_error_mm')})
    report['finished_utc'] = utc_now()
    report['seconds'] = time.monotonic() - t0
    write_json(out / 'report.json', report)
    print(json.dumps({k: report[k] for k in ('calibration', 'motions', 'touches', 'seconds')}, indent=1))
    print(json.dumps({k: v for k, v in report['truth_check'].items() if k != 'rows'}))
    print(json.dumps(report['manual']['summary']))
    ok = (rc == 0 and rc2 == 0 and summary['layouts_ok'] == args.layouts and report['truth_check']['pass']
          and res.returncode == 0)
    print('RESULT', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
