#!/usr/bin/env python3
"""A5 acceptance in an isolated URSim container: calibration + 5 autonomous layouts + labels.

Robot motions and RTDE are real (URSim controller, PolyScope 5.22, UR3); there is no gripper and no
camera in URSim, so the gripper is a mock whose open/close events use the TCP pose reported by the
controller, and the camera is a synthetic renderer of those objects. Clicks are simulated from the
true synthetic camera with 0.3 px noise.

Usage: python tests/ursim/run_ursim_collection.py --config config/ursim.yaml --out runs/ursim/collection_<stamp>
(config/ursim.yaml = your copy of config/ursim.example.yaml with robot.docker.* filled in)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.util import utc_now, write_json                                         # noqa: E402
from tests.pipeline_helpers import calibration_camera, synthetic_clicker, write_cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--layouts', type=int, default=5)
    ap.add_argument('--config', default='config/ursim.yaml')
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    t0 = time.monotonic()
    report = {'started_utc': utc_now()}
    cfg1 = write_cfg(args.config, out / 'cfg_calib.yaml', session_root=str(out / 'data'))
    import calib.pointer_calibration as pc
    from collect.scene_maker import AutoKeys
    cam, true_cam = calibration_camera(cfg1)
    click = synthetic_clicker(true_cam, 0.3, seed=11)
    rc = pc.main(['run', '--config', str(cfg1), '--out-dir', str(out / 'calib')], clicker=click, synthetic=cam,
                 keys=AutoKeys())
    calib = json.loads((out / 'calib' / 'calibration.json').read_text())
    report['calibration'] = {'rc': rc, 'status': calib['status'], 'gates': calib['gates'],
                             'seconds': time.monotonic() - t0}
    print(json.dumps(report['calibration']), flush=True)
    cfg2 = write_cfg(cfg1, out / 'cfg_collect.yaml', calibration_file=str(out / 'calib' / 'calibration.json'))
    import collect.scene_maker as sm
    t1 = time.monotonic()
    rc2 = sm.main(['--config', str(cfg2), '--session', 'T1', '--layouts', str(args.layouts), '--world-sim', '--auto'])
    session = sorted((out / 'data').glob('T1_*'))[-1]
    summary = json.loads((session / 'summary.json').read_text())
    report['collection'] = {'rc': rc2, 'session_dir': str(session), 'summary': summary,
                            'seconds': time.monotonic() - t1}
    from collect.make_labels import main as labels
    labels(['--session-dir', str(session)])
    report['labels'] = json.loads((session / 'dataset_summary.json').read_text())
    # motion statistics from the event log (real controller timings)
    events = [json.loads(line) for line in (session / 'events.jsonl').read_text().splitlines()]
    motions = [e for e in events if e.get('event') == 'motion']
    report['motions'] = {'count': len(motions),
                         'max_tcp_speed_mps': max(e.get('max_tcp_speed_mps', 0) for e in motions),
                         'max_tcp_command_error_mm': 1000 * max(e.get('tcp_command_error_m', 0) or 0 for e in motions),
                         'total_motion_s': sum(e.get('duration_s', 0) for e in motions)}
    report['finished_utc'] = utc_now()
    report['seconds'] = time.monotonic() - t0
    write_json(out / 'report.json', report)
    print(json.dumps({k: report[k] for k in ('calibration', 'motions', 'seconds')}, indent=1))
    print(json.dumps(report['collection']['summary']))
    return 0 if (rc == 0 and summary['layouts_ok'] == args.layouts) else 1


if __name__ == '__main__':
    sys.exit(main())
