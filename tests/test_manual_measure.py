"""Fallback mode 4.8 (collect/manual_measure.py) offline: fake robot (MockBackend), synthetic camera and a
simulated operator who puts the virtual objects on the outlines by hand (error sigma 3 mm, 3 deg) and steps
the pointer by 1 mm to the centre of the top face.

* 3 layouts incl. one with an absent object -> collect/make_labels.py -> eval/evaluate.py (the scripts of
  the main mode); measured centres vs the virtual truth <= 2 mm;
* dataset.jsonl identical in format to the main mode (keys and value types; same evaluator, same summary);
* motion rules: linear <= 0.25 m/s, joint moves only HOME/READY, transfer >= 100 mm above the tallest
  object, back to READY and HOME before every photo, no gripper command, pointer never sent lower than
  3 mm below the expected top;
* a premature touch is refused; an object moved after the touches -> layout discarded + replacement;
* the active TCP must be the pointer TCP of the calibration; the 1 mm step bounds (no pushing).
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from collect.scene_maker import AutoKeys
from common.config import load_config
from geometry.planes import Plane
from tests.pipeline_helpers import ROOT, calibration_camera, synthetic_clicker, write_cfg


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _evaluate_oracle(dataset: Path, out_dir: Path) -> dict:
    rows = _rows(dataset)
    preds = out_dir.with_suffix('.jsonl')
    preds.write_text(''.join(json.dumps({'sample_id': r['sample_id'], 'method': 'oracle', 'raw_text': r['answer'],
                                         'latency_s': 0.0}) + '\n' for r in rows))
    res = subprocess.run([sys.executable, str(ROOT / 'eval' / 'evaluate.py'), '--dataset', str(dataset),
                          '--predictions', str(preds), '--out-dir', str(out_dir)], capture_output=True, text=True,
                         cwd=ROOT)
    assert res.returncode == 0, res.stderr
    return json.loads((out_dir / 'summary.json').read_text())


@pytest.fixture(scope='module')
def lab(tmp_path_factory):
    import calib.pointer_calibration as pc
    out = tmp_path_factory.mktemp('manual48')
    cfg = write_cfg(ROOT / 'config' / 'ursim.example.yaml', out / 'cfg.yaml', robot__transport='mock',
                    session_root=str(out / 'data'))
    cam, true_cam = calibration_camera(cfg)
    assert pc.main(['run', '--config', str(cfg), '--out-dir', str(out / 'calib')],
                   clicker=synthetic_clicker(true_cam, 0.3, seed=7), synthetic=cam, keys=AutoKeys()) == 0
    cfg2 = write_cfg(cfg, out / 'cfg2.yaml', calibration_file=str(out / 'calib' / 'calibration.json'))
    return {'out': out, 'cfg': cfg2}


def _run_manual(lab, name: str, *extra) -> Path:
    from collect import manual_measure as mm
    cfg = write_cfg(lab['cfg'], lab['out'] / f'cfg_{name}.yaml', session_root=str(lab['out'] / name))
    assert mm.main(['--config', str(cfg), '--session', 'T1', '--world-sim', '--auto', *extra]) == 0
    return sorted((lab['out'] / name).glob('T1_*'))[-1]


def test_three_layouts_with_absent_object_labels_eval_and_truth(lab):
    from collect.make_labels import main as labels
    session = _run_manual(lab, 'manual', '--layouts', '3')
    summary = json.loads((session / 'summary.json').read_text())
    assert summary['layouts_ok'] == 3 and summary['layouts_discarded'] == 0
    info = json.loads((session / 'session.json').read_text())
    assert info['mode'] == 'manual_4_8' and info['tool'] == 'collect/manual_measure.py'
    assert labels(['--session-dir', str(session)]) == 0
    rows = _rows(session / 'dataset.jsonl')
    assert len(rows) == 9
    absent = [r for r in rows if not r['present']]
    assert [(r['layout_id'], r['condition'], r['answer']) for r in absent] == \
        [('L0003', 'absent', json.dumps({'object_id': absent[0]['object_id'], 'present': False}, separators=(',', ':')))]
    assert all(r['point_in_image'] for r in rows if r['present'])
    events = _rows(session / 'events.jsonl')
    truth = {e['layout_id']: e['objects'] for e in events if e.get('event') == 'test_world_truth'}
    errors = []
    for r in rows:
        t = truth[r['layout_id']][r['object_id']]
        if r['present']:
            errors.append(1000 * math.dist(r['gt_robot_xyz_m'], t['center_xyz_m']))
        else:
            assert t['where'] == 'parking' and r['gt_robot_xyz_m'] is None and r['point_px'] is None
    assert len(errors) == 8 and max(errors) <= 2.0, errors
    for r in rows:              # centre on the plane of the protocol's pixel -> metre conversion (as the main mode)
        if r['present']:
            x, y, z = r['gt_robot_xyz_m']
            assert abs(Plane.from_dict(r['center_plane']).z_at(x, y) - z) < 1e-9
    touches = [e for e in events if e.get('event') == 'touch']
    assert len(touches) == 8
    # the hand error was really corrected: centres taken from the plan instead of the touch would fail the 2 mm gate
    assert max(t['offset_from_plan_norm_mm'] for t in touches) > 2.0
    assert all(abs(t['height_deviation_mm']) <= 3.0 for t in touches)
    summ = _evaluate_oracle(session / 'dataset.jsonl', session / 'eval_oracle')
    strict = summ['methods']['oracle']['strict']
    assert summ['n_rows'] == 9 and summ['n_absent'] == 1 and summ['n_layouts'] == 3
    assert strict['success_at_10'] == 1.0 and strict['presence_accuracy'] == 1.0
    lab['manual_session'] = session
    lab['manual_summary'] = summ


def test_motion_rules_of_the_main_mode(lab):
    session = lab['manual_session']
    cfg = load_config(lab['cfg'])
    events = _rows(session / 'events.jsonl')
    motions = [e for e in events if e.get('event') == 'motion']
    lin = [e for e in motions if e['kind'] == 'movel']
    joint = [e for e in motions if e['kind'] == 'movej']
    assert lin and joint
    assert max(e['v'] for e in lin) <= 0.25 + 1e-12
    allowed = [cfg['robot']['home_q_rad'], cfg['robot']['ready_q_rad']]
    assert all(any(np.allclose(e['command_q'], q, atol=1e-9) for q in allowed) for e in joint)
    assert not any(e.get('event') == 'gripper' for e in events)
    table_z = cfg['table']['z_m']
    heights = {o['id']: o['height_m'] for o in cfg['objects']}
    above = [e for e in lin if e['purpose'].endswith(':nad místem')]
    assert len(above) == 8
    assert all(e['command_pose'][2] >= table_z + max(heights.values()) + 0.10 - 1e-9 for e in above)
    for e in lin:                                 # the pointer never goes below expected top - 3 mm
        oid = e['purpose'].split(':')[0]
        if oid in heights:
            assert e['command_pose'][2] >= table_z + heights[oid] - 0.003 - 1e-9, e['purpose']
    order = [e for e in events if e.get('event') in ('motion', 'capture')]
    captures = [i for i, e in enumerate(order) if e['event'] == 'capture']
    assert len(captures) == 3
    for i in captures:                            # READY -> HOME (out of the view) -> photo
        assert order[i - 1]['kind'] == 'movej' and np.allclose(order[i - 1]['command_q'], cfg['robot']['home_q_rad'])
        assert order[i - 2]['kind'] == 'movel' and order[i - 2]['purpose'].startswith('ready')


def test_dataset_format_identical_to_main_mode(lab):
    import collect.scene_maker as sm
    from collect.make_labels import main as labels
    cfg = write_cfg(lab['cfg'], lab['out'] / 'cfg_auto.yaml', session_root=str(lab['out'] / 'auto'))
    assert sm.main(['--config', str(cfg), '--session', 'T1', '--layouts', '3', '--world-sim', '--auto']) == 0
    main_session = sorted((lab['out'] / 'auto').glob('T1_*'))[-1]
    assert labels(['--session-dir', str(main_session)]) == 0
    main_rows = _rows(main_session / 'dataset.jsonl')
    manual_rows = _rows(lab['manual_session'] / 'dataset.jsonl')

    def shape(row):
        return json.dumps({k: type(v).__name__ for k, v in row.items()}, sort_keys=True)
    for present in (True, False):
        a = {shape(r) for r in main_rows if r['present'] is present}
        b = {shape(r) for r in manual_rows if r['present'] is present}
        assert len(a) == 1 and a == b, (present, a ^ b)
    summ_main = _evaluate_oracle(main_session / 'dataset.jsonl', main_session / 'eval_oracle')
    summ_manual = lab['manual_summary']
    assert set(summ_main) == set(summ_manual)
    assert set(summ_main['methods']['oracle']['strict']) == set(summ_manual['methods']['oracle']['strict'])


def test_premature_touch_refused_and_moved_object_discarded(lab):
    session = _run_manual(lab, 'faults', '--layouts', '2', '--sim-early-touch', '--sim-bump', 'L0002:blue_can')
    events = _rows(session / 'events.jsonl')
    rejected = [e for e in events if e.get('event') == 'touch_rejected']
    assert len(rejected) == 1 and 4.0 < rejected[0]['height_deviation_mm'] < 6.0
    summary = json.loads((session / 'summary.json').read_text())
    assert summary['layouts_ok'] == 2 and summary['layouts_discarded'] == 1
    meta2 = json.loads((session / 'layouts' / 'L0002' / 'meta.json').read_text())
    assert meta2['status'] == 'discarded' and meta2['failure']['type'] == 'BlobMismatch'
    assert 'blue_can' in meta2['failure']['message'] and meta2['replaced_by'] == 'L0003'
    plan = json.loads((session / 'plan.json').read_text())
    assert plan['layouts'][-1]['replaces'] == 'L0002'
    meta3 = json.loads((session / 'layouts' / 'L0003' / 'meta.json').read_text())
    assert meta3['status'] == 'ok' and meta3['mode'] == 'manual_4_8'
    assert sum(e.get('event') == 'touch' for e in events) == 9


@pytest.mark.parametrize('pointer_tcp', [[0.0, 0.0, 0.005, 0.0, 0.0, 0.0], None])
def test_active_tcp_must_be_the_pointer_tcp_of_the_calibration(lab, pointer_tcp):
    from collect import manual_measure as mm
    out = lab['out']
    rec = json.loads((out / 'calib' / 'calibration.json').read_text())
    if pointer_tcp is None:
        rec.pop('pointer_tcp_offset')
    else:
        rec['pointer_tcp_offset'] = pointer_tcp
    name = 'badtcp' if pointer_tcp else 'notcp'
    bad = out / f'calibration_{name}.json'
    bad.write_text(json.dumps(rec))
    cfg = write_cfg(lab['cfg'], out / f'cfg_{name}.yaml', calibration_file=str(bad), session_root=str(out / name))
    with pytest.raises(SystemExit) as info:
        mm.main(['--config', str(cfg), '--session', 'T1', '--layouts', '1', '--world-sim', '--auto'])
    assert 'TCP hrotu' in str(info.value)
    session = sorted((out / name).glob('T1_*'))[-1]
    assert not any(e.get('event') == 'motion' for e in _rows(session / 'events.jsonl'))


def test_tcp_switched_during_measurement_is_not_recorded(lab, monkeypatch):
    from collect import manual_measure as mm

    class SwapTcp(mm.SimOperator):
        """Operator switches the active TCP on the pendant before the first touch, restores it afterwards."""
        state = {'swapped': False, 'restored': False}

        def ask(self, prompt, choices, timeout=None):
            backend = self.collector.robot.backend
            if set(choices) == set(mm.TOUCH_CHOICES) and not self.state['swapped']:
                self.state['swapped'] = True
                self.original = list(backend.tcp_offset)
                backend.tcp_offset = [0.0, 0.0, 0.01, 0.0, 0.0, 0.0]
                return 't'
            if self.state['swapped'] and not self.state['restored']:
                self.state['restored'] = True
                backend.tcp_offset = self.original
            return super().ask(prompt, choices, timeout)
    monkeypatch.setattr(mm, 'SimOperator', SwapTcp)
    session = _run_manual(lab, 'tcpswap', '--layouts', '1')
    meta1 = json.loads((session / 'layouts' / 'L0001' / 'meta.json').read_text())
    assert meta1['status'] == 'discarded' and meta1['failure']['type'] == 'RobotError'
    assert 'TCP se během měření změnilo' in meta1['failure']['message']
    assert json.loads((session / 'layouts' / 'L0002' / 'meta.json').read_text())['status'] == 'ok'
    events = _rows(session / 'events.jsonl')
    assert sum(e.get('event') == 'touch' for e in events) == 3          # only the replacement layout


def test_step_bounds_no_pushing_and_no_side_steps_low():
    from collect.manual_measure import ManualCollector
    col = ManualCollector.__new__(ManualCollector)
    col.table = Plane.horizontal(0.10)
    col.objects = {'a': {'height_m': 0.04}}
    top, x0 = 0.14, 0.30
    at_stop = [x0, 0.0, top + 0.003]
    assert col._step_problem('6', at_stop, [x0 + 0.001, 0.0, top + 0.003], 'a', x0, 0.0) is None
    assert 'Do strany' in col._step_problem('6', [x0, 0.0, top + 0.002], [x0 + 0.001, 0.0, top + 0.002], 'a', x0, 0.0)
    assert 'od plánovaného místa' in col._step_problem('6', [x0 + 0.015, 0.0, top + 0.003],
                                                        [x0 + 0.016, 0.0, top + 0.003], 'a', x0, 0.0)
    assert col._step_problem('d', [x0, 0.0, top - 0.002], [x0, 0.0, top - 0.003], 'a', x0, 0.0) is None
    assert 'Níž ne' in col._step_problem('d', [x0, 0.0, top - 0.003], [x0, 0.0, top - 0.004], 'a', x0, 0.0)
    assert col._step_problem('n', [x0, 0.0, top - 0.003], [x0, 0.0, top - 0.002], 'a', x0, 0.0) is None


def test_manual_plan_follows_the_rules_of_the_main_mode():
    from collect.manual_measure import plan_manual_layout
    from collect.planner import Context, schedule
    from collect.world_sim import synthetic_camera_from_cfg
    cfg = load_config(ROOT / 'config' / 'ursim.example.yaml', validate_for='collect')
    ctx = Context(cfg, Plane.horizontal(cfg['table']['z_m']), synthetic_camera_from_cfg(cfg))
    n_occ = 0
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        for e in schedule(cfg, 30, 6, seed, ctx.order_ids):
            plan = plan_manual_layout(ctx, e, rng)
            on = [p for p in plan.final.values() if p['where'] == 'table']
            assert plan.moves == []
            for i, a in enumerate(on):
                assert ctx.in_workspace(a['x'], a['y'])
                assert plan.predicted[a['id']]['inside_fraction'] >= 0.999
                for b in on[i + 1:]:
                    assert math.hypot(a['x'] - b['x'], a['y'] - b['y']) >= ctx.sep - 1e-12
            if e['condition'] == 'absent':
                assert plan.final[e['absent_id']]['where'] == 'parking' and len(on) == len(ctx.order_ids) - 1
                assert plan.predicted[e['absent_id']]['inside_fraction'] == 0.0
            else:
                assert len(on) == len(ctx.order_ids)
            if plan.condition == 'occlusion':
                n_occ += 1
                assert 0.15 <= plan.predicted[plan.occluded_id]['occluded_fraction'] <= 0.60
            else:
                assert all(plan.predicted[p['id']]['occluded_fraction'] <= 0.05 for p in on)
    assert n_occ >= 3
