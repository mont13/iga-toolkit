"""Whole chain offline (mock robot, virtual objects, synthetic camera):
table touch measurement -> pointer calibration -> autonomous collection with injected faults ->
labels -> evaluation -> approach (software_fixture) -> existing inspection evaluator.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from collect.scene_maker import AutoKeys
from common.config import load_config
from common.keys import ENTER, KeyListener
from tests.pipeline_helpers import ROOT, calibration_camera, synthetic_clicker, write_cfg

EVALUATOR = ROOT / 'eval' / 'evaluate_iga_inspection_trials.py'


@pytest.fixture(scope='module')
def workdir(tmp_path_factory):
    out = tmp_path_factory.mktemp('pipeline')
    cfg = write_cfg(ROOT / 'config' / 'ursim.example.yaml', out / 'cfg.yaml', robot__transport='mock',
                    session_root=str(out / 'data'))
    return out, cfg


def test_table_touch_measurement(workdir):
    import calib.pointer_calibration as pc
    out, cfgp = workdir

    class TouchKeys(KeyListener):
        """Operator jogs the pointer to the table (simulated by moving the mock robot), then Enter."""
        def __init__(self, backend_holder, touches):
            super().__init__(scripted=[], echo=lambda s: None)
            self.holder, self.touches = backend_holder, list(touches)

        def ask(self, prompt, choices, timeout=None):
            if not self.touches:
                return 'f'
            x, y, z = self.touches.pop(0)
            self.holder['backend'].pose = [x, y, z, 3.14159265, 0, 0]
            return ENTER

    import robot.robot as rr
    holder = {}
    orig = rr.make_backend

    def capture_backend(cfg, stop_event=None, log=None):
        b = orig(cfg, stop_event, log)
        holder['backend'] = b
        return b
    pc.make_backend = capture_backend
    try:
        touches = [(0.25, -0.12, 0.1002), (0.43, -0.12, 0.0999), (0.43, 0.12, 0.1001), (0.25, 0.12, 0.1000)]
        rc = pc.main(['table', '--config', str(cfgp), '--out', str(out / 'table.json')], keys=TouchKeys(holder, touches))
    finally:
        pc.make_backend = orig
    assert rc == 0
    rec = json.loads((out / 'table.json').read_text())
    assert abs(rec['plane']['d'] / rec['plane']['normal'][2] - 0.10) < 0.0005
    assert max(abs(r) for r in rec['residuals_mm']) < 0.2


def test_calibration_passes_with_simulated_clicks(workdir):
    import calib.pointer_calibration as pc
    out, cfgp = workdir
    cam, true_cam = calibration_camera(cfgp)
    rc = pc.main(['run', '--config', str(cfgp), '--out-dir', str(out / 'calib')],
                 clicker=synthetic_clicker(true_cam, 0.3, seed=7), synthetic=cam, keys=AutoKeys())
    rec = json.loads((out / 'calib' / 'calibration.json').read_text())
    assert rc == 0 and rec['status'] == 'PASS'
    assert rec['gates']['rms_px_value'] <= 1.5 and rec['gates']['check_max_mm'] <= 2.0
    est = np.asarray(rec['camera_center_base_m'])
    assert np.linalg.norm(est - true_cam.center_base) < 0.01


def test_collection_with_faults_labels_and_eval(workdir):
    import collect.scene_maker as sm
    from collect.make_labels import main as labels
    out, cfgp = workdir
    cfg2 = write_cfg(cfgp, out / 'cfg2.yaml', calibration_file=str(out / 'calib' / 'calibration.json'))
    rc = sm.main(['--config', str(cfg2), '--session', 'T1', '--layouts', '8', '--world-sim', '--auto',
                  '--inject-drop', 'L0004:green_cube'])
    assert rc == 0
    session = sorted((out / 'data').glob('T1_*'))[-1]
    summary = json.loads((session / 'summary.json').read_text())
    assert summary['layouts_discarded'] == 1 and summary['layouts_ok'] == 8      # replacement layout added
    meta4 = json.loads((session / 'layouts' / 'L0004' / 'meta.json').read_text())
    assert meta4['status'] == 'discarded' and meta4['failure']['type'] == 'BlobMismatch'
    plan = json.loads((session / 'plan.json').read_text())
    assert plan['layouts'][-1].get('replaces') == 'L0004'
    assert labels(['--session-dir', str(session)]) == 0
    rows = [json.loads(line) for line in (session / 'dataset.jsonl').read_text().splitlines()]
    assert len(rows) == 8 * 3
    assert all(r['point_in_image'] for r in rows if r['present'])
    preds = session / 'oracle.jsonl'
    preds.write_text(''.join(json.dumps({'sample_id': r['sample_id'], 'method': 'oracle', 'raw_text': r['answer'],
                                         'latency_s': 0.0}) + '\n' for r in rows))
    res = subprocess.run([sys.executable, str(ROOT / 'eval' / 'evaluate.py'), '--dataset', str(session / 'dataset.jsonl'),
                          '--predictions', str(preds), '--out-dir', str(session / 'eval_oracle')],
                         capture_output=True, text=True, cwd=ROOT)
    assert res.returncode == 0, res.stderr
    summ = json.loads((session / 'eval_oracle' / 'summary.json').read_text())
    text = json.dumps(summ)
    assert '"success_at_10' in text
    workdir_state['session'] = session


workdir_state = {}


def test_camera_shift_stops_collection(workdir):
    import collect.scene_maker as sm
    out, _ = workdir
    rc = sm.main(['--config', str(out / 'cfg2.yaml'), '--session', 'T1', '--layouts', '4', '--world-sim', '--auto',
                  '--inject-camera-shift', 'L0003:3.0'])
    assert rc == 0
    session = sorted((out / 'data').glob('T1_*'))[-1]
    meta = json.loads((session / 'layouts' / 'L0003' / 'meta.json').read_text())
    assert meta['status'] == 'discarded' and meta['failure']['type'] == 'CameraMoved'
    summary = json.loads((session / 'summary.json').read_text())
    assert summary['layouts_ok'] == 2 and summary['next_index'] == 4      # collection stopped after L0003


def test_approach_software_fixture_and_inspection_evaluator(workdir):
    from robot import approach
    out, cfgp = workdir
    session = workdir_state['session']
    dataset = session / 'dataset.jsonl'
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    present = [r for r in rows if r['present']]
    plan_dir = out / 'approach_plan'
    assert approach.main(['plan', '--dataset', str(dataset), '--out-dir', str(plan_dir), '--method', 'fixture',
                          '--mode', 'software_fixture', '--cases', '4']) == 0
    protocol = json.loads((plan_dir / 'protocol.json').read_text())
    ids = protocol['case_ids']
    by_id = {r['sample_id']: r for r in present}
    answers = [by_id[ids[0]]['answer'],                                            # correct
               '```json\n' + by_id[ids[1]]['answer'] + '\n```',                  # fenced -> invalid (strict)
               json.dumps({'object_id': by_id[ids[2]]['object_id'], 'present': False}),   # rejected
               json.dumps({'object_id': by_id[ids[3]]['object_id'], 'present': True, 'point_px': [5, 5]})]  # off workspace
    preds = out / 'fixture_answers.jsonl'
    preds.write_text(''.join(json.dumps({'sample_id': i, 'method': 'fixture', 'raw_text': a, 'latency_s': 0.5}) + '\n'
                             for i, a in zip(ids, answers)))
    run_dir = out / 'approach_run'
    rc = approach.main(['run', '--config', str(out / 'cfg2.yaml'), '--plan-dir', str(plan_dir),
                        '--predictions', str(preds), '--out-dir', str(run_dir)], keys=AutoKeys())
    assert rc == 0
    trials = [json.loads(line) for line in (run_dir / 'trials.jsonl').read_text().splitlines()]
    assert [t['decision_status'] for t in trials] == ['accepted', 'invalid', 'rejected', 'rejected']
    assert trials[0]['controller_completed'] is True
    if EVALUATOR.exists():
        res = subprocess.run([sys.executable, str(EVALUATOR), '--protocol', str(plan_dir / 'protocol.json'),
                              '--reference', str(plan_dir / 'reference.json'), '--trials', str(run_dir / 'trials.jsonl'),
                              '--out', str(run_dir / 'evaluation.json')], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout
        ev = json.loads((run_dir / 'evaluation.json').read_text())
        m = ev['methods']['fixture']
        assert m['decisions'] == {'accepted': 1, 'invalid': 1, 'rejected': 2}
        assert m['target_success']['count'] == 1 and m['denominator_all_planned_trials'] == 4


def test_approach_per_layout_append(workdir):
    """Restore-then-approach loop: cases of each layout are run separately and appended."""
    from robot import approach
    out, _ = workdir
    session = workdir_state['session']
    dataset = session / 'dataset.jsonl'
    plan_dir = out / 'approach_plan_layouts'
    assert approach.main(['plan', '--dataset', str(dataset), '--out-dir', str(plan_dir), '--method', 'oracle',
                          '--mode', 'software_fixture', '--cases', '3']) == 0
    protocol = json.loads((plan_dir / 'protocol.json').read_text())
    cases = json.loads((plan_dir / 'cases.json').read_text())['rows']
    preds = out / 'oracle_answers.jsonl'
    preds.write_text(''.join(json.dumps({'sample_id': c, 'method': 'oracle', 'raw_text': cases[c]['answer'],
                                         'latency_s': 0.1}) + '\n' for c in protocol['case_ids']))
    run_dir = out / 'approach_run_layouts'
    layouts = list(dict.fromkeys(cases[c]['layout_id'] for c in protocol['case_ids']))
    for lid in layouts:
        assert approach.main(['run', '--config', str(out / 'cfg2.yaml'), '--plan-dir', str(plan_dir), '--predictions',
                              str(preds), '--out-dir', str(run_dir), '--layout', lid], keys=AutoKeys()) in (0, 4)
    trials = [json.loads(line) for line in (run_dir / 'trials.jsonl').read_text().splitlines()]
    assert sorted(t['case_id'] for t in trials) == sorted(protocol['case_ids'])
    with pytest.raises(SystemExit):        # nothing is ever re-run or overwritten
        approach.main(['run', '--config', str(out / 'cfg2.yaml'), '--plan-dir', str(plan_dir), '--predictions',
                       str(preds), '--out-dir', str(run_dir), '--layout', layouts[0]], keys=AutoKeys())
    if EVALUATOR.exists():
        res = subprocess.run([sys.executable, str(EVALUATOR), '--protocol', str(plan_dir / 'protocol.json'),
                              '--reference', str(plan_dir / 'reference.json'), '--trials', str(run_dir / 'trials.jsonl'),
                              '--out', str(run_dir / 'evaluation.json')], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout
        m = json.loads((run_dir / 'evaluation.json').read_text())['methods']['oracle']
        assert m['target_success']['count'] == 3 and m['tracking_success']['count'] == 3


def test_restore_layout(workdir):
    """Rebuild a stored layout from the current positions (needed before the approach on that layout)."""
    import collect.scene_maker as sm
    out, _ = workdir
    session = workdir_state['session']
    assert sm.main(['--config', str(out / 'cfg2.yaml'), '--resume', str(session), '--restore-layout', 'L0002',
                    '--world-sim', '--auto']) == 0
    events = [json.loads(line) for line in (session / 'events.jsonl').read_text().splitlines()]
    restore = [e for e in events if e.get('event') == 'restore_layout'][-1]
    assert restore['layout_id'] == 'L0002' and max(restore['diff_mm'].values()) < 1.0
    state = json.loads((session / 'state.json').read_text())
    meta = json.loads((session / 'layouts' / 'L0002' / 'meta.json').read_text())
    for o in meta['objects']:
        assert abs(state['objects'][o['id']]['x'] - o['x']) < 0.001 and abs(state['objects'][o['id']]['y'] - o['y']) < 0.001
