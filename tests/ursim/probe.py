#!/usr/bin/env python3
"""Read-only probe of an isolated URSim container: guard, Dashboard, RTDE, IK reachability grid (no motion).

Usage: python tests/ursim/probe.py --config config/ursim.yaml --out runs/ursim/probe.json
"""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.config import load_config            # noqa: E402
from common.util import utc_now, write_json      # noqa: E402
from robot.robot import make_backend             # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--grid', action='store_true', help='IK reachability grid (no motion)')
    args = ap.parse_args()
    cfg = load_config(args.config)
    assert cfg['robot']['transport'] == 'docker_exec', 'probe is for the URSim container only (robot.transport: docker_exec)'
    events = []
    t0 = time.monotonic()
    be = make_backend(cfg, log=events.append)
    t_connect = time.monotonic() - t0
    out = {'utc': utc_now(), 'connect_s': t_connect, 'controller_version': be.rtde.controller_version,
           'readiness': be.readiness(require_remote=False), 'guard': events}
    s0 = be.state()
    time.sleep(1.0)
    s1 = be.state()
    out['rtde_rate_hz'] = (be.rtde.n_frames) / max(1e-3, time.monotonic() - t0 - t_connect)
    out['q_change_rad'] = max(abs(a - b) for a, b in zip(s0['actual_q'], s1['actual_q']))
    if args.grid:
        rv = cfg['robot']['tool_down_rotvec']
        xs = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
        ys = [-0.25, -0.20, -0.15, -0.10, 0.0, 0.10, 0.15, 0.20, 0.25]
        zs = [0.0, 0.05, 0.10, 0.12, 0.15, 0.25, 0.35]
        poses = [[x, y, z] + list(rv) for x, y, z in itertools.product(xs, ys, zs)]
        before = be.state()['actual_q']
        t1 = time.monotonic()
        ok = be.reachable(poses)
        out['ik_seconds'] = time.monotonic() - t1
        after = be.state()['actual_q']
        out['ik_joint_change_rad'] = max(abs(a - b) for a, b in zip(before, after))
        out['ik'] = [{'xyz': p[:3], 'reachable': r} for p, r in zip(poses, ok)]
        for z in zs:
            print(f'z={z:.2f}')
            for y in ys:
                row = ''.join('#' if r['reachable'] else '.' for r in out['ik']
                              if abs(r['xyz'][1] - y) < 1e-9 and abs(r['xyz'][2] - z) < 1e-9)
                print(f'  y={y:+.2f} {row}   (x {xs[0]}..{xs[-1]})')
    be.close()
    write_json(args.out, out)
    print(json.dumps({k: out[k] for k in ('connect_s', 'controller_version', 'rtde_rate_hz', 'q_change_rad')}))
    print(json.dumps({k: v for k, v in out['readiness'].items() if k != 'rtde'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
