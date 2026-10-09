"""URSim adapter: transport to a network-isolated URSim container (simulator tests only).

The simulator container runs with network=none, so every stream is
`ssh <host> docker exec -i <pinned id> python3 -c RELAY <port>`; inside the container the relay
connects only to 127.0.0.1 (ports 29999, 30002, 30004). Before every new stream the container
identity is verified: pinned ID, image, owner label (iga.owner), robot model, network none,
no published ports, not privileged, no GPU. Configure robot.docker.* (config/ursim.example.yaml).
"""
from __future__ import annotations

import json
import shlex
import subprocess

from common.transport import ProcessStream

RELAY = r'''
import os, socket, sys, threading
assert set(os.listdir('/sys/class/net')) == {'lo'}, 'unexpected simulator network interface'
assert not open('/proc/net/route').read().splitlines()[1:], 'unexpected simulator route'
port = int(sys.argv[1])
assert port in (29999, 30002, 30004), 'port not allowed'
s = socket.create_connection(('127.0.0.1', port), timeout=8)
s.settimeout(None)
def up():
    while True:
        d = os.read(0, 65536)
        if not d:
            try: s.shutdown(socket.SHUT_WR)
            except OSError: pass
            return
        s.sendall(d)
threading.Thread(target=up, daemon=True).start()
while True:
    d = s.recv(65536)
    if not d: break
    os.write(1, d)
'''

CONTROLLER_PROBE = ("import os,json,hashlib\nps=[]\nfor pid in os.listdir('/proc'):\n if pid.isdigit():\n  try:\n"
                    "   exe=os.readlink('/proc/'+pid+'/exe')\n   if exe.endswith('/URControl'): "
                    "ps.append({'pid':int(pid),'exe':exe,'sha256':hashlib.sha256(open(exe,'rb').read()).hexdigest()})\n"
                    "  except OSError: pass\nprint(json.dumps(ps))")


class GuardError(RuntimeError):
    pass


def _ssh(cfg_docker: dict, remote_argv: list[str], timeout: float = 30) -> str:
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', cfg_docker['ssh'],
           ' '.join(shlex.quote(a) for a in remote_argv)]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if res.returncode:
        raise GuardError(f'ssh {remote_argv[:3]} failed: {res.stderr[-800:]}')
    return res.stdout


def guard(cfg_docker: dict) -> dict:
    cid = cfg_docker['container_id']
    row = json.loads(_ssh(cfg_docker, ['docker', 'inspect', cid]))[0]
    checks = {
        'id': row['Id'] == cid,
        'image': row['Image'] == cfg_docker['image'],
        'name': cfg_docker.get('container_name') in (None, row['Name'].lstrip('/')),
        'running': bool(row['State']['Running']),
        'owner': row['Config']['Labels'].get('iga.owner') == cfg_docker['owner_label'],
        'model': (not cfg_docker.get('robot_model_env')) or cfg_docker['robot_model_env'] in row['Config']['Env'],
        'network_none': row['HostConfig']['NetworkMode'] == 'none' and list(row['NetworkSettings']['Networks']) == ['none'],
        'no_ports': not row['HostConfig'].get('PortBindings') and not row['NetworkSettings'].get('Ports'),
        'no_ip': not row['NetworkSettings']['Networks']['none'].get('IPAddress'),
        'not_privileged': not row['HostConfig'].get('Privileged') and not row['HostConfig'].get('DeviceRequests'),
    }
    procs = json.loads(_ssh(cfg_docker, ['docker', 'exec', cid, 'python3', '-c', CONTROLLER_PROBE]))
    want = cfg_docker.get('controller_sha256')
    checks['controller'] = bool(procs) and all(p['exe'] == '/ursim/URControl' and (not want or p['sha256'] == want)
                                               for p in procs)
    if not all(checks.values()):
        raise GuardError(f'URSim guard failed: {[k for k, ok in checks.items() if not ok]}')
    return {'container_id': cid, 'image': row['Image'], 'started_at': row['State']['StartedAt'],
            'checks': checks, 'controller_processes': procs}


def stream_factory(cfg_docker: dict):
    """Returns factory(port) -> ProcessStream; the guard runs before every new stream."""
    def make(port: int) -> ProcessStream:
        guard(cfg_docker)
        remote = ['docker', 'exec', '-i', cfg_docker['container_id'], 'python3', '-u', '-c', RELAY, str(int(port))]
        argv = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=5',
                cfg_docker['ssh'], ' '.join(shlex.quote(a) for a in remote)]
        return ProcessStream(argv, label=f'ursim:{port}')
    return make


def exec_in_container(cfg_docker: dict, argv: list[str], detach: bool = False, timeout: float = 30) -> str:
    """Run a command inside the pinned container (used to start/stop the fake gripper server)."""
    guard(cfg_docker)
    return _ssh(cfg_docker, ['docker', 'exec'] + (['-d'] if detach else []) + [cfg_docker['container_id']] + argv,
                timeout=timeout)
