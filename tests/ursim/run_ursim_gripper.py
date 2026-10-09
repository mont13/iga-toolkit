#!/usr/bin/env python3
"""Robotiq 2F-140 protocol test in an isolated URSim container: our URScript (Robotiq URCap
XML-RPC interface on 127.0.0.1:63353) runs in the real controller against a FAKE XML-RPC server started inside
the same isolated container (loopback only). Verifies: the program is accepted and completes, the
call sequence matches the gripper driver template, and the object-detection flag comes back through the
RTDE register. The fake server is stopped at the end. No real gripper is involved.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.config import load_config                  # noqa: E402
from common.util import utc_now, write_json             # noqa: E402
from robot import ursim_docker                           # noqa: E402
from robot.robot import Gripper, make_backend           # noqa: E402

FAKE = r'''
import json, time
from xmlrpc.server import SimpleXMLRPCServer
LOG = '/tmp/iga_fake_robotiq.jsonl'
state = {'active': False, 'target': 0, 'polls': 0}
def log(name, *args):
    with open(LOG, 'a') as f:
        f.write(json.dumps({'t': time.time(), 'call': name, 'args': args}) + '\n')
class Fake:
    def setMaximumCurrentOnAllGrippers(self, flag): log('setMaximumCurrentOnAllGrippers', flag); return True
    def isGripperActivated(self, sid): log('isGripperActivated', sid); return state['active']
    def activateIfRequired(self, ids): log('activateIfRequired', ids); state['active'] = True; return True
    def setSpeed(self, ids, v): log('setSpeed', ids, v); return True
    def setForce(self, ids, f): log('setForce', ids, f); return True
    def move(self, ids, pos, speed, limits): log('move', ids, pos, speed, limits); state['target'] = pos; state['polls'] = 0; return True
    def getObjectDetectionFlag(self, sid):
        state['polls'] += 1
        flag = 0 if state['polls'] < 3 else (2 if state['target'] >= 50 else 3)
        log('getObjectDetectionFlag', sid, flag); return flag
    def goto(self, sid, v): log('goto', sid, v); return True
server = SimpleXMLRPCServer(('127.0.0.1', 63353), logRequests=False, allow_none=True)
server.register_instance(Fake())
server.serve_forever()
'''

# 1) command on a NOT activated gripper -> skipped (-2), no activation, no motion of the fingers
# 2) explicit activation  3) close/open commands (no activation inside)
EXPECTED = ['setMaximumCurrentOnAllGrippers', 'isGripperActivated',
            'setMaximumCurrentOnAllGrippers', 'isGripperActivated', 'activateIfRequired', 'isGripperActivated',
            'setMaximumCurrentOnAllGrippers', 'isGripperActivated', 'setSpeed', 'setForce', 'move']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config/ursim.yaml')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    cfg['gripper']['type'] = 'robotiq_2f140_xmlrpc'
    d = cfg['robot']['docker']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    report = {'started_utc': utc_now()}
    ursim_docker.exec_in_container(d, ['sh', '-c', 'rm -f /tmp/iga_fake_robotiq.jsonl'])
    ursim_docker.exec_in_container(d, ['python3', '-c', FAKE, 'iga_fake_robotiq'], detach=True)
    time.sleep(1.5)
    backend = None
    try:
        events = []
        backend = make_backend(cfg, log=events.append)
        q0 = backend.state()['actual_q']
        g = Gripper(cfg, backend, log=events.append)
        results = []
        for action in ('close', 'activate', 'close', 'open', 'close', 'open'):
            t = time.monotonic()
            res = {'close': g.close, 'open': g.open, 'activate': g.activate}[action]()
            res['wall_s'] = time.monotonic() - t
            results.append(res)
            print(action, res, flush=True)
        q1 = backend.state()['actual_q']
        report['commands'] = results
        report['joint_change_rad'] = max(abs(a - b) for a, b in zip(q0, q1))
    finally:
        calls_raw = ursim_docker.exec_in_container(d, ['sh', '-c', 'cat /tmp/iga_fake_robotiq.jsonl || true'])
        ursim_docker.exec_in_container(d, ['sh', '-c', 'pkill -f "[i]ga_fake_robotiq" || true'])
        if backend is not None:
            backend.close()
    calls = [json.loads(line) for line in calls_raw.splitlines() if line.strip()]
    first = [c['call'] for c in calls][:len(EXPECTED)]
    report['calls'] = calls
    report['first_call_sequence'] = first
    report['sequence_matches_template'] = first == EXPECTED
    report['flags'] = [r['flag'] for r in report['commands']]
    report['pass'] = (report['sequence_matches_template'] and report['flags'] == [-2, 3, 2, 3, 2, 3]
                      and [r['ok'] for r in report['commands']] == [False, True, True, True, True, True]
                      and report['joint_change_rad'] == 0.0)
    report['finished_utc'] = utc_now()
    write_json(out / 'gripper_report.json', report)
    print(json.dumps({k: report[k] for k in ('first_call_sequence', 'sequence_matches_template', 'flags',
                                             'joint_change_rad', 'pass')}))
    return 0 if report['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
