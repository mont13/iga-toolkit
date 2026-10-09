#!/usr/bin/env python3
"""Pre-checks before the lab day (lab guide docs/cs/NAVOD_LABORATOR.md, step 0).

  status     : Dashboard + RTDE read only (robot mode, safety, remote control, TCP, joints). No motion.
  pose       : prints the current TCP pose and joints as a config snippet (jog the robot to HOME /
               workspace corners / parking with the pendant, then run this). No motion.
  gripper    : close and open the gripper from this PC (Robotiq URCap XML-RPC protocol), each confirmed.
  move-test  : 2 cm up and back at 0.05 m/s, confirmed with Enter.

python robot/check_robot.py --config config/lab.yaml status
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common.config import load_config
from common.keys import KeyListener
from common.session import EventLog
from common.util import say, stamp
from geometry.planes import Plane
from robot.robot import Robot, make_backend, operator_ack_real_robot
from robot.rtde import ROBOT_MODES, RUNTIME_STATES, SAFETY_MODES
from robot.safety import SafetyGuard


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=['status', 'pose', 'gripper', 'move-test'])
    ap.add_argument('--config', required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    log = EventLog(Path(cfg['session_root']) / f'check_robot_{stamp()}.jsonl')
    keys = KeyListener().start()
    robot = None
    try:
        if args.command in ('gripper', 'move-test'):
            operator_ack_real_robot(cfg, keys)
        backend = make_backend(cfg, keys.stop_event, log)
        table = Plane.horizontal(cfg['table']['z_m']) if cfg['table'].get('z_m') is not None else None
        robot = Robot(cfg, backend, SafetyGuard(cfg, table), keys, log)
        keys.on_stop = lambda reason: robot.stop(reason)
        s = robot.state()
        if args.command == 'status':
            info = backend.readiness(bool(cfg['robot']['require_remote_control']))
            for k, v in info.items():
                if k not in ('rtde', 'problems'):
                    say(f'{k:22s} {v}')
            say(f'RTDE robot_mode        {ROBOT_MODES.get(s["robot_mode"])}; safety {SAFETY_MODES.get(s["safety_mode"])}; '
                f'program {RUNTIME_STATES.get(s["runtime_state"])}; posuvník rychlosti {s["target_speed_fraction"]:.2f}')
            say(f'TCP pose [m, rad]      {np.round(s["actual_TCP_pose"], 4).tolist()}')
            say(f'TCP offset (nástroj)   {np.round(s["tcp_offset"], 4).tolist()}')
            say(f'klouby [rad]           {np.round(s["actual_q"], 4).tolist()}')
            say('PROBLÉMY: ' + ('; '.join(info['problems']) if info['problems'] else 'žádné'))
            return 1 if info['problems'] else 0
        if args.command == 'pose':
            say('# vlož do konfigurace podle toho, co tahle poloha znamená (HOME = mimo záběr; READY = nad středem')
            say('# pracovního prostoru, nástroj svisle dolů, bezpečná výška nad předměty):')
            say(f'home_q_rad: {json.dumps([round(v, 6) for v in s["actual_q"]])}')
            say(f'ready_q_rad: {json.dumps([round(v, 6) for v in s["actual_q"]])}')
            say(f'# TCP xyz: {json.dumps([round(v, 4) for v in s["actual_TCP_pose"][:3]])}  '
                f'rotvec: {json.dumps([round(v, 4) for v in s["actual_TCP_pose"][3:]])}')
            say(f'# aktivní TCP offset: {json.dumps([round(v, 5) for v in s["tcp_offset"]])}')
            return 0
        robot.check_ready()
        if args.command == 'gripper':
            if not keys.confirm('Aktivace chapadla (prsty se mohou pohnout). Ruce jsou pryč od chapadla?'):
                return 1
            act = robot.gripper.activate()
            say(f'  aktivace: stav {act["flag"]}, ok={act["ok"]}')
            if not act['ok']:
                return 1
            for action in ('close', 'open'):
                if not keys.confirm(f'Chapadlo: {action}?'):
                    return 1
                res = robot.gripper.close() if action == 'close' else robot.gripper.open()
                say(f'  {action}: příznak {res["flag"]} ({"předmět zachycen" if res["object_detected"] else "bez předmětu"}), '
                    f'ok={res["ok"]}')
            return 0
        if args.command == 'move-test':
            if table is None:
                say('POZOR: table.z_m není vyplněné; použije se minimální výška z aktuální polohy - 5 cm.')
                robot.guard.table = Plane.horizontal(s['actual_TCP_pose'][2] - 0.05)
            start = list(s['actual_TCP_pose'])
            up = start[:2] + [start[2] + 0.02] + start[3:]
            if robot.guard.box is None:      # before the lab config is complete: a 5 cm box around the TCP
                robot.guard.box = {k: (start[i] - 0.05, start[i] + 0.05) for i, k in enumerate('xyz')}
                say('POZOR: safety.motion_box_m není vyplněný; pro zkoušku se použije kvádr ±5 cm kolem TCP.')
            if not keys.confirm('Zkušební pohyb: 2 cm nahoru a zpět rychlostí 0,05 m/s?'):
                return 1
            r1 = robot.movel(up, v=0.05, purpose='test nahoru')
            r2 = robot.movel(start, v=0.05, purpose='test zpět')
            say(f'  OK: {r1["duration_s"]:.1f} s + {r2["duration_s"]:.1f} s, odchylka od cíle '
                f'{r2["tcp_command_error_m"] * 1000:.2f} mm')
            return 0
    finally:
        keys.close()
        if robot is not None:
            robot.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
