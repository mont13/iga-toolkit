"""URBackend/Robot against a fake UR controller on local sockets (RTDE v2 + secondary script port + Dashboard).

The fake interprets our program text: token register writes, movel targets (linear interpolation at v),
gripper commands (detection flag), IK bitmask programs, iga_stop. It lets the token / completion /
safety logic be tested on any computer without URSim.
"""
import math
import re
import socket
import struct
import threading
import time

import pytest

from common.config import config_from_dict
from common.keys import KeyListener
from common.transport import SocketStream
from geometry.planes import Plane
from robot.robot import Robot
from robot.safety import SafetyGuard, tool_down_pose
from robot.ur_backend import ProgramFailed, ProgramStopped, URBackend

TYPES = {'timestamp': 'DOUBLE', 'actual_q': 'VECTOR6D', 'actual_TCP_pose': 'VECTOR6D', 'actual_TCP_speed': 'VECTOR6D',
         'target_TCP_pose': 'VECTOR6D', 'tcp_offset': 'VECTOR6D', 'robot_mode': 'INT32', 'safety_mode': 'INT32',
         'runtime_state': 'UINT32', 'speed_scaling': 'DOUBLE', 'target_speed_fraction': 'DOUBLE'}
FMT = {'DOUBLE': 'd', 'VECTOR6D': '6d', 'INT32': 'i', 'UINT32': 'I'}


class FakeController:
    def __init__(self):
        self.state = {'timestamp': 0.0, 'actual_q': [0.0] * 6, 'actual_TCP_pose': [0.4, 0.0, 0.3, math.pi, 0, 0],
                      'actual_TCP_speed': [0.0] * 6, 'target_TCP_pose': [0.4, 0.0, 0.3, math.pi, 0, 0],
                      'tcp_offset': [0, 0, 0.2, 0, 0, 0], 'robot_mode': 7, 'safety_mode': 1, 'runtime_state': 1,
                      'speed_scaling': 1.0, 'target_speed_fraction': 1.0}
        self.regs = {44: 0, 45: 0, 46: 0}
        self.lock = threading.Lock()
        self.programs = []
        self.protective_stop_on = None      # substring: trigger protective stop during such a program
        self.freeze_rtde = threading.Event()   # simulate a stalled RTDE stream
        self.ignore_programs = False
        self.abort = threading.Event()
        self.servers = {}
        for name in ('rtde', 'script', 'dash'):
            s = socket.socket()
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', 0))
            s.listen(4)
            self.servers[name] = s
            threading.Thread(target=getattr(self, '_serve_' + name), args=(s,), daemon=True).start()

    def port(self, name):
        return self.servers[name].getsockname()[1]

    # --- RTDE -------------------------------------------------------------------------------
    def _serve_rtde(self, srv):
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._rtde_conn, args=(conn,), daemon=True).start()

    def _rtde_conn(self, conn):
        def recv():
            hdr = conn.recv(3, socket.MSG_WAITALL)
            size, kind = struct.unpack('>HB', hdr)
            return kind, conn.recv(size - 3, socket.MSG_WAITALL) if size > 3 else b''

        def send(kind, payload=b''):
            conn.sendall(struct.pack('>HB', len(payload) + 3, kind) + payload)
        names = []
        while True:
            kind, payload = recv()
            if kind == 86:
                send(86, b'\x01')
            elif kind == 118:
                send(118, struct.pack('>IIII', 5, 21, 2, 0))
            elif kind == 79:
                names = payload[8:].decode().split(',')
                types = [TYPES.get(n, 'INT32' if n.startswith('output_int_register_') else 'NOT_FOUND') for n in names]
                send(79, b'\x01' + ','.join(types).encode())
            elif kind == 83:
                send(83, b'\x01')
                break
        fmt = '>B' + ''.join(FMT[TYPES.get(n, 'INT32')] for n in names)
        try:
            while True:
                if self.freeze_rtde.is_set():
                    time.sleep(0.01)
                    continue
                with self.lock:
                    vals = []
                    for n in names:
                        v = self.regs[int(n.rsplit('_', 1)[1])] if n.startswith('output_int_register_') else self.state[n]
                        vals += list(v) if isinstance(v, list) else [v]
                    self.state['timestamp'] += 0.004
                send(85, struct.pack(fmt, 1, *vals))
                time.sleep(0.004)
        except OSError:
            pass

    # --- secondary script port --------------------------------------------------------------
    def _serve_script(self, srv):
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self._script_conn, args=(conn,), daemon=True).start()

    def _script_conn(self, conn):
        buf = ''
        while True:
            data = conn.recv(65536)
            if not data:
                return
            buf += data.decode()
            while '\nend\n' in buf:
                prog, buf = buf.split('\nend\n', 1)
                self.programs.append(prog)
                if 'def iga_stop' in prog:
                    self.abort.set()
                    continue
                if not self.ignore_programs:
                    threading.Thread(target=self._execute, args=(prog,), daemon=True).start()

    def _execute(self, prog):
        self.abort.clear()
        tok = [int(t) for t in re.findall(r'write_output_integer_register\(44, (-?\d+)\)', prog)]
        with self.lock:
            self.regs[44] = tok[0]
            self.state['runtime_state'] = 2
        m = re.search(r'movel\(p\[([^\]]+)\], a=([0-9.e-]+), v=([0-9.e-]+)\)', prog)
        if m:
            target = [float(v) for v in m.group(1).split(',')]
            v = float(m.group(3))
            start = list(self.state['actual_TCP_pose'])
            dist = math.dist(start[:3], target[:3])
            steps = max(1, int(dist / v / 0.004))
            for i in range(1, steps + 1):
                if self.abort.is_set():
                    with self.lock:
                        self.state['runtime_state'] = 1
                        self.state['actual_TCP_speed'] = [0.0] * 6
                    return
                with self.lock:
                    f = i / steps
                    self.state['actual_TCP_pose'] = [a + (b - a) * f for a, b in zip(start, target)]
                    self.state['actual_TCP_speed'] = [(b - a) / (steps * 0.004) for a, b in zip(start[:3], target[:3])] + [0, 0, 0]
                    if self.protective_stop_on and self.protective_stop_on in prog and f > 0.5:
                        self.state['safety_mode'] = 3
                        self.state['runtime_state'] = 1
                        self.state['actual_TCP_speed'] = [0.0] * 6
                        return
                time.sleep(0.004)
        if 'getObjectDetectionFlag' in prog:
            pos = int(re.search(r'move\(slave_ids, (\d+),', prog).group(1))
            with self.lock:
                self.regs[45] = 2 if pos >= 50 else 3
        if 'get_inverse_kin_has_solution' in prog:
            n = prog.count('get_inverse_kin_has_solution')
            with self.lock:
                self.regs[46] = (1 << n) - 1
        time.sleep(0.01)
        with self.lock:
            self.state['actual_TCP_speed'] = [0.0] * 6
            self.regs[44] = tok[-1]
            self.state['runtime_state'] = 1

    # --- dashboard ----------------------------------------------------------------------------
    def _serve_dash(self, srv):
        answers = {'robotmode': 'Robotmode: RUNNING', 'safetystatus': 'Safetystatus: NORMAL',
                   'is in remote control': 'true', 'programState': 'STOPPED <unnamed>', 'stop': 'Stopped',
                   'get serial number': '20195501072', 'PolyscopeVersion': 'URSoftware 5.21.2 (fake)',
                   'get robot model': 'UR5'}
        while True:
            conn, _ = srv.accept()
            conn.sendall(b'Connected: Universal Robots Dashboard Server\n')
            f = conn.makefile('rb')
            for line in f:
                cmd = line.decode().strip()
                if cmd == 'quit':
                    break
                conn.sendall((answers.get(cmd, 'could not understand: ' + cmd) + '\n').encode())


@pytest.fixture()
def rig():
    fake = FakeController()
    cfg = config_from_dict({'robot': {'transport': 'socket', 'host': '127.0.0.1', 'home_q_rad': [0.0] * 6},
                            'workspace': {'x_m': [0.3, 0.6], 'y_m': [-0.2, 0.2]},
                            'safety': {'motion_box_m': {'x': [0.1, 0.7], 'y': [-0.4, 0.4], 'z': [0.0, 0.6]}},
                            'table': {'z_m': 0.0}})
    ports = {30004: fake.port('rtde'), 30002: fake.port('script'), 29999: fake.port('dash')}
    keys = KeyListener(scripted=[], echo=lambda s: None)
    backend = URBackend(cfg, lambda p: SocketStream('127.0.0.1', ports[p]), keys.stop_event)
    robot = Robot(cfg, backend, SafetyGuard(cfg, Plane.horizontal(0.0)), keys)
    yield fake, cfg, robot, keys
    robot.close()


def test_readiness_and_tcp(rig):
    fake, cfg, robot, _ = rig
    info = robot.check_ready()
    assert info['problems'] == [] and info['controller_version'] == [5, 21, 2, 0]
    cfg['tcp']['gripper_expected_m'] = [0, 0, 0.2]
    assert robot.check_tcp('gripper')[2] == 0.2
    cfg['tcp']['gripper_expected_m'] = [0, 0, 0.25]
    with pytest.raises(Exception):
        robot.check_tcp('gripper')


def test_movel_completes_and_verifies_position(rig):
    fake, cfg, robot, _ = rig
    target = tool_down_pose(cfg, 0.45, 0.05, 0.25)
    res = robot.movel(target, v=0.2, purpose='test', record=True)
    assert res['tcp_command_error_m'] < 1e-9
    assert res['max_tcp_speed_mps'] <= 0.2 * 1.10 + 1e-6
    assert len(res['samples']) > 5
    assert fake.programs[-1].startswith('def iga_movel():')


def test_gripper_flag_and_ik(rig):
    fake, cfg, robot, _ = rig
    assert robot.gripper.close()['object_detected'] is True
    assert robot.gripper.open()['flag'] == 3
    assert robot.reachable([tool_down_pose(cfg, 0.4, 0.0, 0.2)] * 3) == [True] * 3


def test_protective_stop_is_detected(rig):
    fake, cfg, robot, _ = rig
    fake.protective_stop_on = 'iga_movel'
    with pytest.raises(ProgramStopped):
        robot.movel(tool_down_pose(cfg, 0.5, 0.1, 0.25), v=0.2, purpose='stop test')


def test_program_that_never_starts_fails(rig):
    fake, cfg, robot, _ = rig
    fake.ignore_programs = True
    with pytest.raises(ProgramFailed):
        robot.backend.run_program('iga_noop', ['sleep(0.1)'], timeout=5, start_timeout=0.5)


def test_operator_stop_sends_stop(rig):
    fake, cfg, robot, keys = rig
    keys.on_stop = lambda reason: robot.stop(reason)
    t = threading.Timer(0.3, lambda: keys.trigger_stop('test'))
    t.start()
    with pytest.raises(Exception):
        robot.movel(tool_down_pose(cfg, 0.60, 0.15, 0.40), v=0.05, purpose='long move')
    assert any('def iga_stop' in p for p in fake.programs)


def test_safety_guard_blocks_before_sending(rig):
    fake, cfg, robot, _ = rig
    n = len(fake.programs)
    with pytest.raises(Exception):
        robot.movel(tool_down_pose(cfg, 0.9, 0.0, 0.25), v=0.2, purpose='outside')
    with pytest.raises(Exception):
        robot.movel(tool_down_pose(cfg, 0.45, 0.0, 0.25), v=0.3, purpose='too fast', cap=0.25)
    assert len(fake.programs) == n


def test_rtde_stall_during_motion_stops_robot(rig):
    fake, cfg, robot, _ = rig
    threading.Timer(0.2, fake.freeze_rtde.set).start()
    with pytest.raises(ProgramStopped):
        robot.movel(tool_down_pose(cfg, 0.60, 0.15, 0.40), v=0.05, purpose='rtde stall')
    assert any('def iga_stop' in p for p in fake.programs)


def test_movel_from_outside_the_box_is_refused(rig):
    fake, cfg, robot, _ = rig
    with fake.lock:
        fake.state['actual_TCP_pose'] = [0.05, 0.0, 0.3, math.pi, 0, 0]     # e.g. HOME outside the box
    for _ in range(3):
        robot.backend.rtde.wait_next(1.0)                                     # let RTDE deliver the new pose
    n = len(fake.programs)
    with pytest.raises(Exception):
        robot.movel(tool_down_pose(cfg, 0.45, 0.0, 0.25), v=0.2, purpose='from outside')
    assert len(fake.programs) == n
