"""URScript program builders.

Every program writes -token to the token register when it starts and +token when its
last statement has finished, so the PC can tell *its* program started and completed.
No program calls set_tcp/set_payload: the TCP and payload come from the robot installation
(and are read back over RTDE), as the plan requires.
"""
from __future__ import annotations

import math
import re
from typing import Iterable

_NAME = re.compile(r'^[a-z][a-z0-9_]{0,40}$')


def num(x: float) -> str:
    if not math.isfinite(x):
        raise ValueError(f'non-finite number in URScript: {x}')
    return repr(float(x))


def pose(p: Iterable[float]) -> str:
    p = list(p)
    if len(p) != 6:
        raise ValueError('pose needs 6 values')
    return 'p[' + ','.join(num(v) for v in p) + ']'


def joints(q: Iterable[float]) -> str:
    q = list(q)
    if len(q) != 6:
        raise ValueError('joint vector needs 6 values')
    return '[' + ','.join(num(v) for v in q) + ']'


def program(name: str, body: list[str], token: int, token_reg: int) -> str:
    if not _NAME.match(name):
        raise ValueError(f'bad program name {name!r}')
    lines = [f'def {name}():', f'  write_output_integer_register({int(token_reg)}, {-int(token)})']
    lines += ['  ' + line for line in body]
    lines += [f'  write_output_integer_register({int(token_reg)}, {int(token)})', 'end', '']
    return '\n'.join(lines)


def movel(p, a: float, v: float) -> str:
    return f'movel({pose(p)}, a={num(a)}, v={num(v)})'


def movej_q(q, a: float, v: float) -> str:
    return f'movej({joints(q)}, a={num(a)}, v={num(v)})'


def movej_pose(p, a: float, v: float) -> str:
    """Joint move to a Cartesian pose (IK solved by the controller from the current joints)."""
    return f'movej(get_inverse_kin({pose(p)}), a={num(a)}, v={num(v)})'


def ik_bitmask(poses: list, result_reg: int) -> list[str]:
    """Body lines: bit i of result_reg = reachability of poses[i] (max 30 poses)."""
    if not 0 < len(poses) <= 30:
        raise ValueError('ik_bitmask takes 1..30 poses')
    lines = ['mask = 0']
    for i, p in enumerate(poses):
        lines += [f'if get_inverse_kin_has_solution({pose(p)}):', f'  mask = mask + {1 << i}', 'end']
    lines.append(f'write_output_integer_register({int(result_reg)}, mask)')
    return lines


def _robotiq_header(cfg_gripper: dict, status_reg: int) -> tuple[list[str], int]:
    url = str(cfg_gripper['xmlrpc_url'])
    if not re.match(r'^http://[0-9a-zA-Z_.:-]+$', url):
        raise ValueError('xmlrpc_url must be a plain http://host:port URL')
    slave = int(cfg_gripper['slave_id'])
    limits = [int(v) for v in cfg_gripper['limits']]
    return [
        f'write_output_integer_register({int(status_reg)}, -1)',
        f'gc = rpc_factory("xmlrpc", "{url}")',
        f'slave_id = {slave}',
        'slave_ids = [slave_id]',
        f'all_gripper_limits = [{", ".join(str(v) for v in limits)}]',
        'gc.setMaximumCurrentOnAllGrippers(False)',
    ], slave


def robotiq_activate(cfg_gripper: dict, status_reg: int) -> list[str]:
    """Explicit activation (the fingers move!). Run only after the operator confirmed hands are away.
    Status register: 3 = activated."""
    head, _ = _robotiq_header(cfg_gripper, status_reg)
    wait = float(cfg_gripper.get('activation_wait_s', 3.0))
    return head + [
        'if (not gc.isGripperActivated(slave_id)):',
        '  gc.activateIfRequired([])',
        f'  sleep({num(wait)})',
        'end',
        'if (gc.isGripperActivated(slave_id)):',
        f'  write_output_integer_register({int(status_reg)}, 3)',
        'else:',
        f'  write_output_integer_register({int(status_reg)}, -3)',
        'end',
    ]


def robotiq_xmlrpc(cfg_gripper: dict, position_pct: float, speed_pct: float, force_pct: float,
                   status_reg: int) -> list[str]:
    """Body lines for one Robotiq 2F-140 command over the Robotiq URCap XML-RPC interface on the
    controller (same call sequence as the authors' gripper driver template robotiq_2f140.script).

    Differences: (1) the final object-detection flag (gOBJ) is written to an RTDE output register,
    so the PC gets live confirmation instead of the last commanded value; (2) a gripper that is not
    activated is NOT activated implicitly here (activation moves the fingers) - the command is
    skipped and the status is -2; activation is a separate, confirmed step (robotiq_activate).
    Status register: -1 before the command, -2 not activated, then gOBJ (0 moving/timeout,
    1 contact while opening, 2 contact while closing, 3 at requested position).
    """
    head, _ = _robotiq_header(cfg_gripper, status_reg)
    pos = int(round(min(100, max(0, position_pct))))
    spd = int(round(min(100, max(0, speed_pct))))
    frc = int(round(min(100, max(0, force_pct))))
    timeout = float(cfg_gripper.get('timeout_s', 15.0))
    return head + [
        'if (not gc.isGripperActivated(slave_id)):',
        f'  write_output_integer_register({int(status_reg)}, -2)',
        'else:',
        f'  gc.setSpeed(slave_ids, {spd})',
        f'  gc.setForce(slave_ids, {frc})',
        f'  gc.move(slave_ids, {pos}, 0, all_gripper_limits)',
        f'  timeout = {num(timeout)}',
        '  detection_flag = 0',
        '  while (timeout > 0):',
        '    detection_flag = gc.getObjectDetectionFlag(slave_id)',
        '    if (detection_flag > 0 and detection_flag < 4):',
        '      break',
        '    end',
        '    gc.goto(slave_id, 1)',
        '    sleep(0.1)',
        '    timeout = timeout - 0.1',
        '  end',
        f'  write_output_integer_register({int(status_reg)}, detection_flag)',
        'end',
    ]
