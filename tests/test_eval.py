"""Tests of eval/: parsing, metrics with exact values, layout bootstrap, CLI, zero-shot logic."""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import evaluate as E  # noqa: E402
from eval import metrics as M  # noqa: E402
from eval import zero_shot as Z  # noqa: E402
from eval.parse import first_json_object, parse_point_answer, parse_xyz_answer  # noqa: E402
from geometry.camera import CALIBRATION_SCHEMA, CameraModel  # noqa: E402
from geometry.planes import Plane  # noqa: E402

HEIGHTS = {'box': 0.08, 'can': 0.10, 'cube': 0.04}
NAMES = {'box': 'red box', 'can': 'blue can', 'cube': 'green cube'}


# ----------------------------------------------------------------------------- fixtures
def make_camera() -> CameraModel:
    K = np.array([[800.0, 0, 639.5], [0, 800.0, 399.5], [0, 0, 1]])
    dist = np.array([-0.1, 0.03, 0.0005, -0.0003, 0.0])
    origin, aim = np.array([0.45, -0.55, 0.60]), np.array([0.45, 0.0, 0.0])
    f = (aim - origin) / np.linalg.norm(aim - origin)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return CameraModel(K, dist, 1280, 800, cv2.Rodrigues(R)[0].ravel(), -R @ origin)


def point_json(object_id, uv=None, present=True):
    obj = {'object_id': object_id, 'present': present}
    if present:
        obj['point_px'] = [float(uv[0]), float(uv[1])]
    return json.dumps(obj)


@pytest.fixture()
def scene(tmp_path):
    cam = make_camera()
    (tmp_path / 'calibration.json').write_text(json.dumps({'schema': CALIBRATION_SCHEMA, **cam.to_dict()}))
    positions = {
        'L0001': {'box': (0.38, -0.08), 'can': (0.50, 0.02), 'cube': (0.42, 0.10)},
        'L0002': {'box': (0.52, -0.06), 'can': (0.40, 0.05), 'cube': None},
        'L0003': {'box': (0.36, 0.06), 'can': (0.48, -0.09), 'cube': (0.55, 0.08)},
    }
    rows, gt = [], {}
    for index, (layout, objs) in enumerate(positions.items(), start=1):
        for oid, xy in objs.items():
            h = HEIGHTS[oid]
            sid = f'S3_{layout}_{oid}'
            row = {'sample_id': sid, 'session': 'S3', 'layout_id': layout, 'layout_index': index,
                   'condition': 'absent' if any(v is None for v in objs.values()) else 'normal',
                   'object_id': oid, 'object_name': NAMES[oid], 'query': f'Where is the {NAMES[oid]}?',
                   'present': xy is not None, 'object_height_m': h,
                   'center_plane': Plane.horizontal(h / 2).to_dict(), 'table_plane': Plane.horizontal(0.0).to_dict(),
                   'image': f'layouts/{layout}/rgb.png', 'image_size': [1280, 800], 'depth_image': None,
                   'calibration_file': 'calibration.json', 'calibration_sha256': 'x'}
            if xy is not None:
                center = np.array([xy[0], xy[1], h / 2])
                uv = cam.project(center)[0]
                row.update({'gt_robot_xyz_m': center.tolist(), 'point_px_float': uv.tolist(),
                            'point_px': [int(round(uv[0])), int(round(uv[1]))]})
                gt[sid] = center
            else:
                row.update({'gt_robot_xyz_m': None, 'point_px': None, 'point_px_float': None})
            rows.append(row)
    dataset = tmp_path / 'dataset.jsonl'
    dataset.write_text(''.join(json.dumps(r) + '\n' for r in rows))

    def proj(sid, offset=(0.0, 0.0)):
        return cam.project(gt[sid] + np.array([offset[0], offset[1], 0.0]))[0]

    preds = [
        {'sample_id': 'S3_L0001_box', 'raw_text': point_json('box', proj('S3_L0001_box'))},
        {'sample_id': 'S3_L0001_can', 'raw_text': point_json('can', proj('S3_L0001_can', (0.007, 0.0)))},
        {'sample_id': 'S3_L0001_cube', 'raw_text': '```json\n' + point_json('cube', proj('S3_L0001_cube')) + '\n```'},
        {'sample_id': 'S3_L0002_box', 'raw_text': point_json('box', proj('S3_L0002_box', (0.0, 0.015)))},
        {'sample_id': 'S3_L0002_can', 'raw_text': point_json('box', proj('S3_L0002_can'))},          # wrong object
        {'sample_id': 'S3_L0002_cube', 'raw_text': point_json('cube', (640.0, 400.0))},             # false accept
        {'sample_id': 'S3_L0003_can', 'raw_text': '{"object_id":"can","object_id":"can","present":false}'},
        {'sample_id': 'S3_L0003_cube', 'raw_text': point_json('cube', present=False)},             # false reject
        {'sample_id': 'S3_OTHER_x', 'raw_text': point_json('box', (1.0, 1.0))},                    # not in dataset
    ]   # S3_L0003_box has no prediction at all
    for i, p in enumerate(preds, start=1):
        p['method'] = 'm'
        p['latency_s'] = float(i)
    predictions = tmp_path / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(p) + '\n' for p in preds))
    return {'dir': tmp_path, 'dataset': dataset, 'predictions': predictions, 'camera': cam, 'gt': gt}


# ----------------------------------------------------------------------------- parsing
def test_parse_strict_and_lenient():
    good = '{"object_id": "box", "present": true, "point_px": [12, 34.5]}'
    r = parse_point_answer('  ' + good + '\n', 'strict')
    assert r.ok and r.obj == {'object_id': 'box', 'present': True, 'point_px': [12.0, 34.5]}
    fenced = '```json\n' + good + '\n```'
    assert not parse_point_answer(fenced, 'strict').ok
    assert parse_point_answer(fenced, 'lenient').ok
    assert parse_point_answer('Sure! Here it is: ' + good + ' Hope this helps.', 'lenient').ok
    assert not parse_point_answer('Sure! ' + good, 'strict').ok
    absent_null = '{"object_id": "box", "present": false, "point_px": null}'
    assert parse_point_answer(absent_null).ok and parse_point_answer(absent_null).obj['point_px'] is None
    assert parse_point_answer('{"object_id": "box", "present": false}').ok


@pytest.mark.parametrize('text', [
    '{"object_id": "box", "object_id": "box", "present": false}',             # duplicate key
    '{"object_id": "box", "present": true, "point_px": [NaN, 2]}',            # NaN
    '{"object_id": "box", "present": true, "point_px": [Infinity, 2]}',       # Infinity
    '{"object_id": "box", "present": true}',                                  # missing point_px
    '{"object_id": "box", "present": true, "point_px": null}',
    '{"object_id": "box", "present": false, "point_px": [1, 2]}',             # point although absent
    '{"object_id": "box", "present": "true", "point_px": [1, 2]}',            # string bool
    '{"object_id": "box", "present": 1, "point_px": [1, 2]}',                 # int as bool
    '{"object_id": "box", "present": true, "point_px": [true, 2]}',           # bool as number
    '{"object_id": "box", "present": true, "point_px": [1, 2, 3]}',
    '{"object_id": "", "present": false}',
    '{"object_id": "box", "present": false, "score": 0.3}',                   # extra key
    '[1, 2]', '', 'no json here', None,
])
def test_parse_rejects_in_both_readings(text):
    assert not parse_point_answer(text, 'strict').ok
    assert not parse_point_answer(text, 'lenient').ok


def test_lenient_block_extraction_respects_strings():
    text = 'x {"object_id": "a}b{", "present": false} y {"z": 1}'
    assert first_json_object(text) == '{"object_id": "a}b{", "present": false}'
    assert parse_point_answer(text, 'lenient').obj['object_id'] == 'a}b{'


def test_parse_xyz():
    r = parse_xyz_answer('```json\n{"object_id": "box", "target_xyz_m": [0.3, 0.1, 0.24]}\n```', 'lenient')
    assert r.ok and r.obj['target_xyz_m'] == [0.3, 0.1, 0.24]
    assert not parse_xyz_answer('{"object_id": "box", "target_xyz_m": [0.3, 0.1]}').ok
    assert not parse_xyz_answer('{"object_id": "box", "present": true, "target_xyz_m": [0.3, 0.1, 0.2]}').ok


# ----------------------------------------------------------------------------- metrics
def test_metric_values_exact(scene):
    rows = M.load_dataset([scene['dataset']], 'S3')
    preds = M.load_predictions([scene['predictions']])['m']
    result = M.evaluate_method(rows, preds, 'auto')
    assert result['kind'] == 'point_px' and result['extra_predictions'] == 1
    s = result['readings']['strict']
    assert (s['n_rows'], s['n_present'], s['n_absent'], s['n_layouts']) == (9, 8, 1, 3)
    assert s['n_predictions'] == 8
    assert s['validity_strict'] == pytest.approx(6 / 9)
    assert s['validity_lenient'] == pytest.approx(7 / 9)
    assert s['correct_object'] == pytest.approx(5 / 9)
    assert s['presence_accuracy'] == pytest.approx(4 / 9)
    assert s['false_accept_rate'] == pytest.approx(1.0)
    assert s['false_reject_rate'] == pytest.approx(1 / 8)
    assert s['n_error'] == 3
    assert s['median_error_mm'] == pytest.approx(7.0, abs=1e-6)
    assert s['p90_error_mm'] == pytest.approx(13.4, abs=1e-6)
    assert (s['success_at_5'], s['success_at_10'], s['success_at_20']) == pytest.approx((1 / 8, 2 / 8, 3 / 8))
    assert s['latency_median_s'] == pytest.approx(4.5)            # latencies 1..8 of matched rows
    assert s['latency_p95_s'] == pytest.approx(np.percentile([1, 2, 3, 4, 5, 6, 7, 8], 95))
    errors = {r['sample_id']: r['error_mm'] for r in result['rows']['strict']}
    assert errors['S3_L0001_box'] == pytest.approx(0.0, abs=1e-6)
    assert errors['S3_L0001_can'] == pytest.approx(7.0, abs=1e-6)
    assert errors['S3_L0002_box'] == pytest.approx(15.0, abs=1e-6)
    assert errors['S3_L0001_cube'] is None and errors['S3_L0002_can'] is None
    reasons = {r['sample_id']: r['parse_reason'] for r in result['rows']['strict']}
    assert 'duplicate' in reasons['S3_L0003_can'] and 'missing' in reasons['S3_L0003_box']
    lenient = result['readings']['lenient']
    assert lenient['correct_object'] == pytest.approx(6 / 9)
    assert lenient['presence_accuracy'] == pytest.approx(5 / 9)
    assert lenient['median_error_mm'] == pytest.approx(3.5, abs=1e-6)
    assert (lenient['success_at_5'], lenient['success_at_10'], lenient['success_at_20']) == pytest.approx((2 / 8, 3 / 8, 4 / 8))


def test_bootstrap_is_deterministic_and_bounded(scene):
    rows = M.load_dataset([scene['dataset']], 'S3')
    preds = M.load_predictions([scene['predictions']])['m']
    a = M.evaluate_method(rows, preds, 'point_px', B=500)
    b = M.evaluate_method(rows, preds, 'point_px', B=500)
    assert a['readings']['strict']['ci95'] == b['readings']['strict']['ci95']
    ci = a['readings']['strict']['ci95']
    for key in ('validity_strict', 'correct_object', 'presence_accuracy', 'success_at_10'):
        assert 0.0 <= ci[key][0] <= ci[key][1] <= 1.0
    assert ci['median_error_mm'][0] <= ci['median_error_mm'][1]
    assert a['readings']['strict']['n_clusters'] == 3


def test_bootstrap_single_cluster_and_no_errors():
    rows = [{'session': 'S3', 'layout_id': 'L1', 'gt_present': True, 'valid_strict': False, 'correct_object': False,
             'presence_correct': False, 'error_mm': None, 'success_at_5': False, 'success_at_10': False,
             'success_at_20': False}]
    ci = M.bootstrap_ci(rows, B=50)['ci95']
    assert ci['success_at_10'] == [0.0, 0.0] and ci['median_error_mm'] is None


def test_xyz_variant(scene):
    rows = M.load_dataset([scene['dataset']], 'S3')
    preds = {}
    for r in rows:
        if r['present']:
            x, y, z = r['gt_robot_xyz_m']
            text = json.dumps({'object_id': r['object_id'], 'target_xyz_m': [x + 0.006, y, z + 0.1]})
            preds[r['sample_id']] = {'sample_id': r['sample_id'], 'method': 'meters', 'raw_text': text}
    result = M.evaluate_method(rows, preds, 'auto')
    assert result['kind'] == 'target_xyz_m'
    s = result['readings']['strict']
    assert s['n_error'] == 8 and s['median_error_mm'] == pytest.approx(6.0, abs=1e-6)
    assert s['success_at_5'] == 0.0 and s['success_at_10'] == pytest.approx(1.0)
    assert s['false_accept_rate'] is None or s['false_accept_rate'] == 0.0   # absent row has no prediction
    assert s['validity_strict'] == pytest.approx(8 / 9)


def test_missing_calibration_is_reported(scene):
    rows = M.load_dataset([scene['dataset']], 'S3')
    for r in rows:
        r['calibration_file'] = 'missing.json'
    preds = M.load_predictions([scene['predictions']])['m']
    with pytest.raises(M.EvalError):
        M.evaluate_method(rows, preds, 'point_px', B=10)


def test_duplicate_predictions_rejected(tmp_path):
    p = tmp_path / 'p.jsonl'
    p.write_text('{"sample_id":"a","method":"m","raw_text":"{}"}\n{"sample_id":"a","method":"m","raw_text":"{}"}\n')
    with pytest.raises(M.EvalError):
        M.load_predictions([p])


# ----------------------------------------------------------------------------- CLI
def test_evaluate_cli_writes_and_refuses_overwrite(scene, capsys):
    out = scene['dir'] / 'eval_out'
    args = ['--dataset', str(scene['dataset']), '--predictions', str(scene['predictions']),
            '--out-dir', str(out), '--session', 'S3', '--bootstrap', '200']
    assert E.main(args) == 0
    for name in E.OUTPUT_FILES:
        assert (out / name).exists()
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['methods']['m']['strict']['success_at_10'] == pytest.approx(2 / 8)
    assert summary['primary_threshold_mm'] == 10.0
    table = (out / 'table.md').read_text()
    assert 'striktní' in table and 'shovívavé' in table and '25,0 %' in table
    rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    assert len(rows) == 18 and {r['reading'] for r in rows} == {'strict', 'lenient'}
    assert E.main(args) == 2
    assert 'už existuje' in capsys.readouterr().err


# ----------------------------------------------------------------------------- zero-shot logic
class FakeDetector(Z.Detector):
    name = 'fake'
    model_id = 'fake/1'

    def __init__(self):
        self.calls = []

    def detect(self, image, texts):
        self.calls.append((image, list(texts)))
        table = {'red box': [(0.3, [0, 0, 10, 10]), (0.9, [100.0, 50.0, 140.0, 90.0])],
                 'blue can': [(0.05, [10.0, 10.0, 20.0, 20.0])], 'green cube': []}
        return [table.get(t, []) for t in texts]


def test_zero_shot_predict_rows_logic():
    rows = []
    for layout in ('L1', 'L2'):
        for oid in ('box', 'can', 'cube'):
            rows.append({'sample_id': f'{layout}_{oid}', 'object_id': oid, 'object_name': NAMES[oid],
                         'image': f'{layout}.png', '_dataset_dir': '/data', 'present': True})
    det = FakeDetector()
    out = Z.predict_rows(rows, det, threshold=0.1, method='zero_shot_fake', load_image=lambda p: str(p))
    assert len(det.calls) == 3                                   # 1 untimed warm-up + one pass per image
    assert det.calls[0] == det.calls[1] and det.calls[1][0].endswith('L1.png')
    assert det.calls[1][1] == ['red box', 'blue can', 'green cube']
    det_no_warmup = FakeDetector()
    again = Z.predict_rows(rows, det_no_warmup, 0.1, 'zero_shot_fake', load_image=lambda p: str(p), warmup=0)
    assert len(det_no_warmup.calls) == 2
    assert [o['raw_text'] for o in again] == [o['raw_text'] for o in out]
    by = {o['sample_id']: o for o in out}
    box = json.loads(by['L1_box']['raw_text'])
    assert box == {'object_id': 'box', 'present': True, 'point_px': [119.5, 69.5]}
    assert by['L1_box']['score'] == 0.9 and by['L1_box']['box_xyxy'] == [99.5, 49.5, 139.5, 89.5]
    assert json.loads(by['L1_can']['raw_text']) == {'object_id': 'can', 'present': False}
    assert by['L1_cube']['score'] is None and json.loads(by['L1_cube']['raw_text'])['present'] is False
    assert by['L1_box']['latency_s'] == by['L1_cube']['latency_s'] >= 0
    for o in out:                                                # output parses strictly in the model format
        assert parse_point_answer(o['raw_text'], 'strict').ok


def test_zero_shot_predictions_carry_source_sample_id():
    """Same record shape as train/predict.py: sample_id, source_sample_id, method, raw_text, latency_s, ...
    (train/pipeline.py prefixes sample_id with the session folder; the original ID is needed by robot/approach.py)."""
    rows = [{'sample_id': f'S3_20261023T080000Z/S3_L0001_{oid}', 'source_sample_id': f'S3_L0001_{oid}',
             'object_id': oid, 'object_name': NAMES[oid], 'image': '/data/S3_20261023T080000Z/layouts/L0001/rgb.png',
             '_dataset_dir': '/run/datasets', 'present': True} for oid in ('box', 'can')]
    out = Z.predict_rows(rows, FakeDetector(), 0.1, 'owlv2_zero_shot', load_image=lambda p: str(p))
    assert [o['source_sample_id'] for o in out] == ['S3_L0001_box', 'S3_L0001_can']
    assert [o['sample_id'] for o in out] == [r['sample_id'] for r in rows]
    assert list(out[0])[:5] == ['sample_id', 'source_sample_id', 'method', 'raw_text', 'latency_s']
    raw = [dict(rows[0], sample_id='S3_L0001_box')]
    del raw[0]['source_sample_id']                                # dataset.jsonl of one session: field is None
    assert Z.predict_rows(raw, FakeDetector(), 0.1, 'x', load_image=lambda p: str(p))[0]['source_sample_id'] is None


def test_select_threshold_rule():
    pairs = [(0.9, True), (0.2, False), (0.15, True), (None, False), (0.5, False)]
    result = Z.select_threshold(pairs)
    assert result['threshold'] == pytest.approx(0.51) and result['presence_accuracy'] == pytest.approx(0.8)
    tie = Z.select_threshold([(0.4, True), (0.1, False)], grid=[0.2, 0.3, 0.05])
    assert tie['threshold'] == 0.2


def test_select_threshold_cli_refuses_test_session(scene, tmp_path):
    scores = tmp_path / 'scores.jsonl'
    scores.write_text(''.join(json.dumps({'sample_id': f'S3_L0001_{o}', 'method': 'x', 'score': 0.5}) + '\n'
                              for o in ('box', 'can', 'cube')))
    out = tmp_path / 'thr.json'
    assert Z.main(['select-threshold', '--dataset', str(scene['dataset']), '--scores', str(scores),
                   '--out', str(out)]) == 2
    assert not out.exists()
    rows = [json.loads(line) for line in scene['dataset'].read_text().splitlines()]
    for r in rows:
        r['session'] = 'S2'
    s2 = tmp_path / 's2.jsonl'
    s2.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    scores2 = tmp_path / 'scores2.jsonl'
    scores2.write_text(''.join(json.dumps({'sample_id': r['sample_id'], 'method': 'x',
                                           'score': 0.8 if r['present'] else 0.3}) + '\n' for r in rows))
    assert Z.main(['select-threshold', '--dataset', str(s2), '--scores', str(scores2), '--out', str(out)]) == 0
    chosen = json.loads(out.read_text())
    assert chosen['threshold'] == pytest.approx(0.31) and chosen['presence_accuracy'] == 1.0
    assert Z.main(['select-threshold', '--dataset', str(s2), '--scores', str(scores2), '--out', str(out)]) == 2


def test_predict_requires_explicit_threshold(scene, tmp_path):
    out = tmp_path / 'p.jsonl'
    assert Z.main(['predict', '--dataset', str(scene['dataset']), '--out', str(out)]) == 2
    assert not out.exists()
