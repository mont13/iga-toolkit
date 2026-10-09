"""Config validation, URScript builders, safety guard, keys, planner invariants."""
import math
import re
from pathlib import Path

import numpy as np
import pytest

from common.config import ConfigError, config_from_dict, load_config
from common.keys import ENTER, KeyListener, StopRequested
from geometry.planes import Plane
from robot import urscript
from robot.safety import SafetyError, SafetyGuard, tool_down_pose

ROOT = Path(__file__).resolve().parents[1]
URSIM_CFG = ROOT / 'config' / 'ursim.example.yaml'
LAB_CFG = ROOT / 'config' / 'lab_ur5e.example.yaml'


def base_cfg(**extra):
    data = {'workspace': {'x_m': [0.3, 0.6], 'y_m': [-0.2, 0.2], 'edge_margin_m': 0.06},
            'safety': {'motion_box_m': {'x': [0.1, 0.7], 'y': [-0.4, 0.4], 'z': [0.0, 0.6]}},
            'table': {'z_m': 0.0}}
    data.update(extra)
    return config_from_dict(data)


# --- config -------------------------------------------------------------------------------
def test_defaults_valid():
    cfg = base_cfg()
    assert cfg['motion']['speed_mps'] <= 0.25 and cfg['approach']['speed_mps'] <= 0.10


@pytest.mark.parametrize('override, fragment', [
    ({'motion': {'speed_mps': 0.3}}, 'motion.speed_mps'),
    ({'approach': {'speed_mps': 0.2}}, 'approach.speed_mps'),
    ({'sampling': {'min_separation_m': 0.08}}, 'min_separation_m'),
    ({'motion': {'transfer_clearance_m': 0.05}}, 'transfer_clearance_m'),
    ({'motion': {'joint_speed_rad_s': 0.5}}, 'joint_speed_rad_s'),
    ({'robot': {'registers': {'token': 10, 'gripper': 45, 'aux': 46}}}, 'robot.registers'),
    ({'calibration': {'speed_mps': 0.2}}, 'calibration.speed_mps'),
])
def test_hard_caps_cannot_be_raised(override, fragment):
    with pytest.raises(ConfigError) as err:
        base_cfg(**override)
    assert fragment in str(err.value)


def test_collect_requires_lab_fields():
    with pytest.raises(ConfigError) as err:
        config_from_dict({'robot': {'host': '192.0.2.1'}}, validate_for='collect')
    msg = str(err.value)
    for key in ('home_q_rad', 'workspace', 'parking', 'objects'):
        assert key in msg


def test_shipped_configs_load():
    load_config(URSIM_CFG, validate_for='collect')
    if LAB_CFG.exists():
        load_config(LAB_CFG)          # template: generic validation only (values to be filled on site)


# --- URScript -------------------------------------------------------------------------------
def test_program_token_wrapping():
    text = urscript.program('iga_movel', [urscript.movel([0.3, 0, 0.2, math.pi, 0, 0], 0.5, 0.2)], 1234, 44)
    lines = text.strip().splitlines()
    assert lines[0] == 'def iga_movel():'
    assert lines[1].strip() == 'write_output_integer_register(44, -1234)'
    assert lines[-2].strip() == 'write_output_integer_register(44, 1234)'
    assert lines[-1] == 'end'
    assert 'movel(p[0.3,0.0,0.2,3.141592653589793,0.0,0.0], a=0.5, v=0.2)' in text


def test_urscript_rejects_nonfinite_and_bad_names():
    with pytest.raises(ValueError):
        urscript.movel([0.3, float('nan'), 0.2, 0, 0, 0], 0.5, 0.2)
    with pytest.raises(ValueError):
        urscript.program('bad name', [], 1, 44)


def test_robotiq_body_follows_driver_template():
    cfg = base_cfg()
    body = '\n'.join(urscript.robotiq_xmlrpc(cfg['gripper'], 100, 50, 30, 45))
    order = ['rpc_factory("xmlrpc", "http://127.0.0.1:63353")', 'setMaximumCurrentOnAllGrippers(False)',
             'isGripperActivated(slave_id)', 'write_output_integer_register(45, -2)', 'setSpeed(slave_ids, 50)',
             'setForce(slave_ids, 30)', 'move(slave_ids, 100, 0, all_gripper_limits)', 'getObjectDetectionFlag(slave_id)',
             'goto(slave_id, 1)', 'write_output_integer_register(45, detection_flag)']
    pos = [body.index(s) for s in order]
    assert pos == sorted(pos)
    assert 'slave_id = 9' in body
    assert 'all_gripper_limits = [100, 0, 0, 50' in body
    assert 'activateIfRequired' not in body          # a command never activates (fingers would move)
    act = '\n'.join(urscript.robotiq_activate(cfg['gripper'], 45))
    assert act.index('activateIfRequired([])') < act.index('write_output_integer_register(45, 3)')


def test_ik_bitmask_limits():
    poses = [[0.3, 0, 0.2, math.pi, 0, 0]] * 30
    lines = urscript.ik_bitmask(poses, 46)
    assert lines[-1] == 'write_output_integer_register(46, mask)'
    assert len([line for line in lines if 'get_inverse_kin_has_solution' in line]) == 30
    with pytest.raises(ValueError):
        urscript.ik_bitmask(poses + poses[:1], 46)


# --- safety -----------------------------------------------------------------------------------
def test_guard_accepts_and_rejects():
    cfg = base_cfg()
    g = SafetyGuard(cfg, Plane.horizontal(0.0))
    g.check_pose(tool_down_pose(cfg, 0.4, 0.0, 0.10), 'ok')
    with pytest.raises(SafetyError):
        g.check_pose(tool_down_pose(cfg, 0.8, 0.0, 0.10), 'x out of box')
    with pytest.raises(SafetyError):
        g.check_pose(tool_down_pose(cfg, 0.4, 0.0, 0.005), 'too low')
    tilted = tool_down_pose(cfg, 0.4, 0.0, 0.10)
    tilted[3] += 0.3
    with pytest.raises(SafetyError):
        g.check_pose(tilted, 'tilted')
    with pytest.raises(SafetyError):
        g.check_linear_speed(0.3, 0.25, 'fast')
    with pytest.raises(SafetyError):
        g.check_joint_target([0, 0, 0, 0, 0, 0], 'not home')


def test_guard_without_table_refuses():
    g = SafetyGuard(base_cfg(), None)
    with pytest.raises(SafetyError):
        g.check_pose(tool_down_pose(base_cfg(), 0.4, 0.0, 0.10), 'no table')


def test_yaw_rotates_about_base_z():
    cfg = base_cfg()
    from scipy.spatial.transform import Rotation
    p = tool_down_pose(cfg, 0.4, 0.0, 0.1, math.radians(30))
    m = Rotation.from_rotvec(p[3:]).as_matrix()
    assert np.allclose(m[:, 2], [0, 0, -1], atol=1e-12)       # tool still points down
    assert math.isclose(math.degrees(math.atan2(m[1, 0], m[0, 0])), 30, abs_tol=1e-9)


# --- keys ---------------------------------------------------------------------------------------
def test_scripted_keys_and_stop():
    stops = []
    k = KeyListener(on_stop=stops.append, scripted=[ENTER, 'n', 'STOP'], echo=lambda s: None)
    assert k.confirm('a?') is True
    assert k.confirm('b?') is False
    with pytest.raises(StopRequested):
        k.confirm('c?')
    assert stops and k.stop_event.is_set()
    with pytest.raises(StopRequested):
        k.check()


# --- planner -------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def planning():
    from collect.planner import Context
    from collect.world_sim import synthetic_camera_from_cfg
    cfg = load_config(URSIM_CFG, validate_for='collect')
    table = Plane.horizontal(cfg['table']['z_m'])
    return cfg, Context(cfg, table, synthetic_camera_from_cfg(cfg))


def test_schedule_counts(planning):
    from collect.planner import schedule
    cfg, ctx = planning
    sch = schedule(cfg, 50, 10, 1, ctx.order_ids)
    assert len(sch) == 50
    assert sum(e['condition'] == 'absent' for e in sch) == 10
    assert all(e['condition'] != 'absent' for e in sch[:2])
    occl = sum(e['condition'] == 'occlusion' for e in sch)
    assert abs(occl - round(0.33 * 40)) <= 1


def test_session_counts_s2_has_absent(planning):
    """Protocol change of 9 Oct 2026: S2 10 layouts with 2 absent (threshold of the zero-shot detector on S2)."""
    import yaml
    from collect.planner import schedule
    from common.config import DEFAULTS
    cfg, ctx = planning
    expected = {'S1': {'layouts': 50, 'absent': 10}, 'S2': {'layouts': 10, 'absent': 2},
                'S3': {'layouts': 40, 'absent': 10}}
    assert DEFAULTS['sessions'] == expected
    lab = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config' / 'lab_ur5e.example.yaml').read_text())
    assert lab['sessions'] == expected
    sch = schedule(cfg, 10, 2, 7, ctx.order_ids)
    assert sum(e['condition'] == 'absent' for e in sch) == 2
    assert all(e['condition'] != 'absent' for e in sch[:2])


def test_planner_invariants(planning):
    from dataclasses import asdict
    from collect.planner import Placement, plan_layout, schedule
    from geometry.shapes import footprint_radius
    cfg, ctx = planning
    rng = np.random.default_rng(5)
    state = {oid: Placement(oid, *ctx.insert_xy, 0.0, 'operator') for oid in ctx.order_ids}
    n_occ = 0
    for e in schedule(cfg, 25, 5, 3, ctx.order_ids):
        plan = plan_layout(ctx, state, e, centering=e['index'] == 11, rng=rng, insertion=e['index'] == 1)
        sim = {k: Placement(**asdict(v)) for k, v in state.items()}
        for mv in plan.moves:                    # replay: every move clear w.r.t. the objects at that time
            others = ctx.obstacles(sim, mv['object_id'])
            obj = ctx.objects[mv['object_id']]
            if not mv['insert']:
                assert ctx.fingers_clear(mv['pick_x'], mv['pick_y'], mv['pick_alpha'], obj, others)
            if mv['place_where'] == 'table':
                assert ctx.fingers_clear(mv['place_x'], mv['place_y'], mv['place_alpha'], obj, others)
            sim[mv['object_id']] = Placement(mv['object_id'], mv['place_x'], mv['place_y'], mv['new_yaw'],
                                             mv['place_where'], mv['place_slot'])
        final = {k: Placement(**v) for k, v in plan.final.items()}
        on_table = [p for p in final.values() if p.where == 'table']
        for i, a in enumerate(on_table):
            assert ctx.in_workspace(a.x, a.y)
            for b in on_table[i + 1:]:
                assert math.hypot(a.x - b.x, a.y - b.y) >= ctx.sep - 1e-12
        if plan.condition == 'absent':
            assert final[plan.absent_id].where == 'parking'
            assert plan.predicted[plan.absent_id]['inside_fraction'] == 0.0
        if plan.condition == 'occlusion':
            n_occ += 1
            occ = plan.predicted[plan.occluded_id]['occluded_fraction']
            assert 0.15 <= occ <= 0.60
        else:
            assert all(v['occluded_fraction'] <= 0.05 for k, v in plan.predicted.items() if final[k].where == 'table')
        state = final
    assert n_occ >= 1


def test_waypoints_heights_and_speeds(planning):
    from collect.planner import Placement, move_waypoints, plan_layout, schedule
    cfg, ctx = planning
    rng = np.random.default_rng(2)
    state = {oid: Placement(oid, *ctx.insert_xy, 0.0, 'operator') for oid in ctx.order_ids}
    plan = plan_layout(ctx, state, schedule(cfg, 3, 0, 1, ctx.order_ids)[0], True, rng, insertion=True)
    g = SafetyGuard(cfg, ctx.table)
    for mv in plan.moves:
        wps = move_waypoints(ctx, mv)
        assert [w[0] for w in wps if w[1] is None].count('close') == 2       # centering = two grasps
        for label, pose, kind in wps:
            if pose is None:
                continue
            g.check_pose(pose, label)
            if label.startswith('above'):
                assert pose[2] >= ctx.table.z_at(pose[0], pose[1]) + ctx.max_height + 0.10 - 1e-12
            if label in ('grasp', 'grasp_center', 'place'):
                assert kind == 'near'


# --- review fixes (2026-10-09) -----------------------------------------------------------------------
def test_planner_targets_are_free_at_every_step(planning):
    """No object is put down where another one still stands (also parking), in any intermediate state."""
    from dataclasses import asdict
    from collect.planner import Placement, plan_layout, schedule
    from geometry.shapes import footprint_radius
    cfg, ctx = planning
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        state = {oid: Placement(oid, *ctx.insert_xy, 0.0, 'operator') for oid in ctx.order_ids}
        for e in schedule(cfg, 30, 8, seed, ctx.order_ids):
            plan = plan_layout(ctx, state, e, centering=(e['index'] % 10 == 1), rng=rng, insertion=e['index'] == 1)
            sim = {k: Placement(**asdict(v)) for k, v in state.items()}
            for mv in plan.moves:
                me = ctx.objects[mv['object_id']]
                for oid, p in sim.items():
                    if oid == mv['object_id'] or p.where == 'operator':
                        continue
                    d = math.hypot(mv['place_x'] - p.x, mv['place_y'] - p.y)
                    assert d >= footprint_radius(me) + footprint_radius(ctx.objects[oid]) + 0.008 - 1e-12
                    if mv['place_where'] == 'table':
                        assert d >= ctx.sep - 1e-12
                sim[mv['object_id']] = Placement(mv['object_id'], mv['place_x'], mv['place_y'], mv['new_yaw'],
                                                 mv['place_where'], mv['place_slot'])
            state = {k: Placement(**v) for k, v in plan.final.items()}


def test_transfer_height_counts_the_carried_object(planning):
    cfg, ctx = planning
    tallest_top = max(ctx.table.z_at(x, y) for x in cfg['workspace']['x_m'] for y in cfg['workspace']['y_m']) + ctx.max_height
    for o in cfg['objects']:
        carried_bottom = ctx.transfer_z - o['grasp_height_m']
        assert carried_bottom >= tallest_top + 0.10 - 1e-12


def test_kinematics_matches_ursim_states():
    import json
    from robot.kinematics import tcp_pose
    events = ROOT / 'tests' / 'evidence' / '2026-10-09' / 'final_code' / 'ursim_collection_events.jsonl'
    if not events.exists():
        pytest.skip('URSim evidence not present')
    finals = [json.loads(line)['final'] for line in events.read_text().splitlines() if '"event": "motion"' in line]
    errs = [np.linalg.norm(np.subtract(tcp_pose(f['actual_q'], 'UR3e', f['tcp_offset'])[:3], f['actual_TCP_pose'][:3]))
            for f in finals]
    assert len(errs) > 100 and max(errs) < 1e-6


def test_joint_move_tcp_speed_bound():
    from robot.kinematics import joint_path, tcp_pose
    home = [0.3837804, -1.7143448, -1.7164159, -1.2816285, 1.5707963, -1.1870159]
    far = [1.9, -1.2, -1.9, -1.6, 1.57, 0.2]
    path = joint_path(home, far, 'UR5e', [0, 0, 0.246, 0, 0, 0], n=200)
    v_allowed = 0.9 * 0.25 / path['factor_m_per_rad']
    # simulate the constant-speed phase: leading joint at v_allowed
    pts, lead = path['points'], path['lead_rad']
    speeds = np.linalg.norm(np.diff(pts, axis=0), axis=1) * 200 * v_allowed / lead
    assert speeds.max() <= 0.25 * 0.9 + 1e-9
    assert np.allclose(pts[0], tcp_pose(home, 'UR5e', [0, 0, 0.246, 0, 0, 0])[:3])


def test_joint_path_check_rejects_low_sweep():
    cfg = base_cfg()
    g = SafetyGuard(cfg, Plane.horizontal(0.0))
    g.check_joint_path([[0.4, 0.0, 0.30], [0.45, 0.0, 0.25]], 'ok')
    with pytest.raises(SafetyError):
        g.check_joint_path([[0.4, 0.0, 0.30], [0.45, 0.0, 0.005]], 'through table')
    g.camera_center = np.array([0.45, -0.5, 0.5])
    with pytest.raises(SafetyError):
        g.check_joint_path([[0.45, -0.45, 0.45]], 'camera')


def test_gripper_flags_are_strict():
    from robot.robot import Gripper
    cfg = base_cfg()
    gr = Gripper(cfg, backend=None)
    assert gr._result('open', 3, {})['ok'] and not gr._result('open', 1, {})['ok']
    assert not gr._result('open', 2, {})['ok']
    c = gr._result('close', 3, {})
    assert c['ok'] and not c['object_detected']
    assert gr._result('close', 2, {})['object_detected']
    assert 'aktivované' in gr._result('close', -2, {})['error']
