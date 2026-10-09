"""Tests of train/ without a model: answer masking, image padding, prompts, subsets, the S3 gate,
the input check of the pipeline and the report (fake evaluator output). The model path itself is
exercised by tests/train_smoke.py with a tiny random Qwen2.5-VL (needs torch/transformers/peft)."""
import json
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.util import sha256_file, write_json, write_jsonl  # noqa: E402
from train import common as C  # noqa: E402
from train.core import CompletionCollator, completion_labels  # noqa: E402

GOLD = '{"object_id":"blue_cube","present":true,"point_px":[310,158]}'
RENDERER = ROOT / 'data_gen' / 'renderer.py'


class FakeTokenizer:
    eos_token_id = 99


class FakeProcessor:
    tokenizer = FakeTokenizer()
    bad_grid = False

    def apply_chat_template(self, messages, **kwargs):
        return 'FULL' if messages[-1]['role'] == 'assistant' else 'PREFIX'

    def __call__(self, text, **kwargs):
        is_full = text == ['FULL']
        ids = [10, 77, 77, 11, 12] + ([20, 21, 99, 30, 0] if is_full else [])
        return {'input_ids': [ids], 'attention_mask': [[1] * (len(ids) - 1) + [0]] if is_full else [[1] * len(ids)],
                'image_grid_thw': [[1, 16 if is_full and self.bad_grid else 14, 14]], 'pixel_values': [1, 2]}


def loader(padded=(196, 196)):
    return lambda row: (object(), {'size': list(padded), 'padded': list(padded)})


def test_collator_masks_prompt_images_padding_and_post_eos():
    c = CompletionCollator(FakeProcessor(), 100, image_token_ids=[77], image_loader=loader(),
                           label_factory=lambda value: value)
    result = c([{'answer': GOLD, 'query': 'where', 'sample_id': 's'}])
    assert result['labels'] == [[-100] * 5 + [20, 21, 99, -100, -100]]
    assert c.audits[0]['supervised_tokens'] == 3 and c.audits[0]['prompt_and_tail_fully_masked']


def test_masking_fails_closed():
    with pytest.raises(C.TrainError, match='identity mismatch'):
        completion_labels([1, 2, 3, 99], [1, 7], [1] * 4, [99])
    with pytest.raises(C.TrainError, match='missing answer or EOS'):
        completion_labels([1, 2, 3], [1, 2], [1] * 3, [99])
    p = FakeProcessor()
    p.bad_grid = True
    with pytest.raises(C.TrainError, match='image-grid mismatch'):
        CompletionCollator(p, 100, image_loader=loader(), label_factory=lambda x: x)([{'answer': GOLD, 'query': 'q'}])
    with pytest.raises(C.TrainError, match='truncation forbidden'):
        CompletionCollator(FakeProcessor(), 5, image_loader=loader(), label_factory=lambda x: x)(
            [{'answer': GOLD, 'query': 'q'}])
    with pytest.raises(C.TrainError, match='změnil velikost'):          # processor resized the padded image
        CompletionCollator(FakeProcessor(), 100, image_loader=loader((224, 196)), label_factory=lambda x: x)(
            [{'answer': GOLD, 'query': 'q'}])
    with pytest.raises(C.TrainError, match='neplatná cílová odpověď'):  # fenced target is never trained
        CompletionCollator(FakeProcessor(), 100, image_loader=loader(), label_factory=lambda x: x)(
            [{'answer': '```json\n' + GOLD + '\n```', 'query': 'q', 'sample_id': 'x'}])


def test_language_attention_pattern_excludes_visual_and_mlp():
    pat = re.compile(C.LANGUAGE_ATTENTION_RE)
    assert pat.fullmatch('model.language_model.layers.0.self_attn.q_proj')
    for name in ['model.visual.blocks.0.attn.q_proj', 'model.language_model.layers.0.mlp.up_proj',
                 'model.language_model.layers.0.self_attn.q_proj.extra']:
        assert pat.fullmatch(name) is None


def test_padding_keeps_pixel_frame(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(tmp_path / 'a.png')
    img, info = C.load_padded_image(tmp_path / 'a.png')
    assert info == {'size': [640, 480], 'padded': [644, 504]}
    arr = np.asarray(img)
    assert np.array_equal(arr[:480, :640], rgb) and arr[480:].max() == 0 and arr[:, 640:].max() == 0
    assert C.padded_size(1280, 800) == (1288, 812) and 1288 * 812 // 784 == 1334 <= C.MAX_VISUAL_TOKENS
    C.check_grid([[1, 36, 46]], [644, 504])
    with pytest.raises(C.TrainError):
        C.check_grid([[1, 32, 44]], [644, 504])
    Image.fromarray(np.zeros((1400, 1400, 3), np.uint8)).save(tmp_path / 'big.png')
    with pytest.raises(C.TrainError, match='zmenšování je zakázané'):
        C.load_padded_image(tmp_path / 'big.png')


def rows_for(session, n_layouts, objects=('a', 'b', 'c')):
    return [{'sample_id': f'{session}_L{i:04d}_{o}', 'session': session, 'layout_id': f'L{i:04d}', 'object_id': o}
            for i in range(1, n_layouts + 1) for o in objects]


def test_subsets_nested_deterministic_seed_dependent():
    rows = rows_for('S1', 50)
    sub10, l10 = C.subset_rows(rows, 10, 61)
    sub20, l20 = C.subset_rows(rows, 20, 61)
    sub40, l40 = C.subset_rows(rows, 40, 61)
    assert len(sub10) == 30 and len(sub40) == 120
    assert set(l10) < set(l20) < set(l40)
    assert C.subset_rows(rows, 10, 61)[1] == l10
    assert C.subset_rows(rows, 10, 62)[1] != l10
    with pytest.raises(C.TrainError):
        C.subset_rows(rows, 51, 61)


def test_s3_gate(tmp_path):
    from train.predict import test_gate
    rows = rows_for('S3', 2)
    with pytest.raises(C.TrainError, match='S3'):
        C.refuse_test(rows, 'trénink')
    with pytest.raises(C.TrainError, match='--selection'):
        test_gate(rows, None, 'x')
    write_json(tmp_path / 'selection.json', {'schema': C.SELECTION_SCHEMA, 'status': 'running'})
    with pytest.raises(C.TrainError, match='není dokončený'):
        test_gate(rows, str(tmp_path / 'selection.json'), 'x')
    write_json(tmp_path / 'selection.json', {'schema': C.SELECTION_SCHEMA, 'status': 'selected'})
    assert test_gate(rows, str(tmp_path / 'selection.json'), 'x')['status'] == 'selected'
    assert (tmp_path / 's3_access.jsonl').read_text().count('\n') == 1
    assert test_gate(rows_for('S2', 2), None, 'x') is None


@pytest.mark.skipif(not RENDERER.exists(), reason='renderer not available')
def test_metres_prompt_reproduces_original_and_follows_calibration(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location('r', RENDERER)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    T = R.CAMERA['T_virtual_base_from_camera']
    for name in R.IDS:
        text = C.metres_prompt_text(name, list(R.IDS), 0.10, 640, 480, 790.0, 790.0, 320.0, 240.0, T,
                                    [0.25, 0.45], [-0.12, 0.12], 0.10)
        assert text == R.prompt(name)
    # same prompt from a session folder whose calibration is the renderer camera (OpenCV cx = 319.5)
    from geometry.camera import CALIBRATION_SCHEMA, CameraModel
    from geometry.planes import Plane
    K = np.array([[790.0, 0, 319.5], [0, 790.0, 239.5], [0, 0, 1]])
    rvec, tvec = CameraModel.pose_from_T_base_to_cam(R.CAMERA['T_virtual_base_to_optical'])
    cam = CameraModel(K, np.zeros(5), 640, 480, rvec, tvec)
    write_json(tmp_path / 'calibration.json', {'schema': CALIBRATION_SCHEMA, 'status': 'PASS', **cam.to_dict(),
                                               'table_plane': Plane.horizontal(0.10).to_dict()})
    cfg = {'workspace': {'x_m': [0.25, 0.45], 'y_m': [-0.12, 0.12]}, 'table': {'z_m': 0.10},
           'objects': [{'id': i} for i in R.IDS], 'approach': {'hover_above_top_m': 0.10}}
    write_json(tmp_path / 'session.json', {'session': 'S3', 'config': cfg})
    row = {'object_id': 'blue_cube', 'image_size': [640, 480], 'calibration_file': 'calibration.json',
           '_dataset_dir': str(tmp_path)}
    text = C.metres_prompt(row, C.SessionContext())
    original = R.prompt('blue_cube')
    pattern = re.compile(r'T_virtual_base_from_camera=(\[\[.*?\]\])')
    assert pattern.sub('T', text) == pattern.sub('T', original)
    got = np.array(json.loads(pattern.search(text).group(1)))
    assert np.abs(got - np.array(T)).max() < 1e-12
    user, system = C.prompt_for(row, 'metres', C.SessionContext())
    assert system == C.METRES_SYSTEM_PROMPT and user == text
    assert C.prompt_for({'query': 'q'}, 'point') == ('q', None)


def make_session(base: Path, name: str, n_layouts: int, absent_every: int = 0, utc: str = '20261023T080000Z') -> Path:
    d = base / f'{name}_{utc}'
    (d / 'layouts').mkdir(parents=True)
    write_json(d / 'session.json', {'session': name, 'config': {}})
    write_json(d / 'calibration.json', {'status': 'PASS', 'gates': {'rms_px_value': 0.5}})
    sha = sha256_file(d / 'calibration.json')
    rows = []
    for i in range(1, n_layouts + 1):
        lid = f'L{i:04d}'
        ld = d / 'layouts' / lid
        ld.mkdir()
        Image.fromarray(np.zeros((48, 64, 3), np.uint8)).save(ld / 'rgb.png')
        absent = bool(absent_every) and i % absent_every == 0
        objs = [{'id': 'a', 'where': 'table', 'x': 0.30, 'y': 0.0},
                {'id': 'b', 'where': 'parking' if absent else 'table', 'x': 0.30, 'y': 0.11}]
        write_json(ld / 'meta.json', {'layout_id': lid, 'status': 'ok', 'condition': 'absent' if absent else 'normal',
                                      'objects': objs})
        for o in objs:
            present = o['where'] == 'table'
            ans = {'object_id': o['id'], 'present': present}
            row = {'sample_id': f'{name}_{lid}_{o["id"]}', 'session': name, 'layout_id': lid, 'object_id': o['id'],
                   'object_name': o['id'], 'query': 'q', 'present': present, 'image': f'layouts/{lid}/rgb.png',
                   'image_size': [64, 48], 'calibration_file': 'calibration.json', 'calibration_sha256': sha,
                   'center_plane': {'normal': [0, 0, 1], 'd': 0.12}}
            if present:
                ans['point_px'] = [10, 20]
                row.update(point_px=[10, 20], gt_robot_xyz_m=[o['x'], o['y'], 0.12], point_in_image=True)
            row['answer'] = json.dumps(ans, separators=(',', ':'))
            rows.append(row)
    write_jsonl(d / 'dataset.jsonl', rows)
    return d


def test_pipeline_check(tmp_path, capsys):
    from train import pipeline as P
    data = tmp_path / 'data'
    make_session(data, 'S1', 4, absent_every=2)
    make_session(data, 'S2', 2)
    s3 = make_session(data, 'S3', 3, absent_every=3)
    args = SimpleNamespace(data=str(data), s1=None, s2=None, s3=None)
    run = tmp_path / 'run'
    run.mkdir()
    P.step_check(args, run)
    check = json.loads((run / 'check.json').read_text())
    assert check['status'] == 'PASS' and check['sessions']['S1']['absent_layouts'] == 2
    assert check['sessions']['S3']['min_separation_mm'] == pytest.approx(110.0)
    assert any('protokol' in w for w in check['warnings'])          # counts differ from 50/10, 10/2, 40/10
    # later steps read the merged datasets: IDs prefixed by the folder, absolute paths, original IDs kept
    merged = [json.loads(line) for line in (run / 'datasets' / 'S3.jsonl').read_text().splitlines()]
    assert P.datasets(run)['S3'] == str(run / 'datasets' / 'S3.jsonl') and len(merged) == 6
    assert merged[0]['sample_id'] == 'S3_20261023T080000Z/S3_L0001_a' and merged[0]['source_sample_id'] == 'S3_L0001_a'
    assert merged[0]['layout_id'] == 'S3_20261023T080000Z/L0001' and Path(merged[0]['image']).is_absolute()
    assert Path(merged[0]['image']).exists() and Path(merged[0]['calibration_file']).exists()
    from eval.metrics import load_dataset
    assert len(load_dataset([run / 'datasets' / 'S3.jsonl'], 'S3')) == 6
    (s3 / 'layouts' / 'L0002' / 'rgb.png').unlink()
    run2 = tmp_path / 'run2'
    run2.mkdir()
    with pytest.raises(P.PipelineError, match='kontrola vstupu neprošla'):
        P.step_check(args, run2)
    assert any('chybí 1 snímků' in e for e in json.loads(next(run2.glob('check_FAIL_*.json')).read_text())['errors'])


def test_pipeline_split_session(tmp_path):
    """One session in two folders (new calibration in the middle): same sample_id L0001... in both."""
    from train import pipeline as P
    data = tmp_path / 'data'
    a = make_session(data, 'S1', 3, utc='20261023T080000Z')
    b = make_session(data, 'S1', 2, utc='20261023T120000Z')
    make_session(data, 'S2', 2)
    make_session(data, 'S3', 2, utc='20261024T080000Z')
    run = tmp_path / 'run_auto'
    run.mkdir()
    with pytest.raises(P.PipelineError):                    # found automatically -> must be listed explicitly
        P.step_check(SimpleNamespace(data=str(data), s1=None, s2=None, s3=None), run)
    fail = json.loads(next(run.glob('check_FAIL_*.json')).read_text())
    assert any('--s1' in e and 'S1_20261023T120000Z' in e for e in fail['errors'])
    run = tmp_path / 'run_explicit'
    run.mkdir()
    P.step_check(SimpleNamespace(data=str(data), s1=[str(a), str(b)], s2=None, s3=None), run)
    check = json.loads((run / 'check.json').read_text())
    assert check['sessions']['S1']['layouts_ok'] == 5 and len(check['sessions']['S1']['dirs']) == 2
    assert any('spojená ze 2 adresářů' in w for w in check['warnings'])
    rows = [json.loads(line) for line in (run / 'datasets' / 'S1.jsonl').read_text().splitlines()]
    assert len(rows) == 10 and len({r['sample_id'] for r in rows}) == 10
    assert {r['sample_id'] for r in rows if r['source_sample_id'] == 'S1_L0001_a'} == {
        'S1_20261023T080000Z/S1_L0001_a', 'S1_20261023T120000Z/S1_L0001_a'}
    sub, layouts = C.subset_rows(rows, 5, 61)               # 5 distinct layouts over both folders
    assert len(sub) == 10 and len(set(layouts)) == 5
    with pytest.raises(P.PipelineError):                    # a folder of another session is refused
        P.step_check(SimpleNamespace(data=str(data), s1=[str(a), str(data / 'S2_20261023T080000Z')], s2=None,
                                     s3=None), tmp_path / 'run_bad')


def fake_reading(success, median, valid=1.0, latency=None):
    return {'validity_strict': valid, 'validity_lenient': valid, 'valid_in_reading': valid, 'correct_object': valid,
            'presence_accuracy': valid, 'false_accept_rate': 0.0, 'false_reject_rate': 0.0, 'success_at_5': success / 2,
            'success_at_10': success, 'success_at_20': min(1.0, success * 1.5), 'median_error_mm': median,
            'p90_error_mm': None if median is None else 2 * median, 'n_error': 10, 'n_rows': 12, 'n_present': 10,
            'n_absent': 2, 'latency_median_s': latency, 'latency_p95_s': latency,
            'ci95': {'success_at_10': [max(0.0, success - 0.1), min(1.0, success + 0.1)], 'median_error_mm': None}}


def test_report_table_and_curve(tmp_path):
    pytest.importorskip('matplotlib')
    from train import report as Rp
    methods = {'owlv2_zero_shot': {'kind': 'point_px', 'strict': fake_reading(0.5, 9.0), 'lenient': fake_reading(0.5, 9.0)},
               'qwen_base_point': {'kind': 'point_px', 'strict': fake_reading(0.0, None, 0.0),
                                   'lenient': fake_reading(0.1, 40.0, 0.9)},
               'qwen_base_metres': {'kind': 'target_xyz_m', 'strict': fake_reading(0.0, None, 0.0),
                                    'lenient': fake_reading(0.0, 300.0, 1.0)}}
    for n, s in [(10, 61), (10, 62), (20, 61), (20, 62)]:
        methods[f'lora_n{n}_s{s}'] = {'kind': 'point_px', 'strict': fake_reading(n / 40 + s / 1000, 20 - n / 2),
                                      'lenient': fake_reading(0.0, None)}
    summary = {'n_rows': 12, 'n_present': 10, 'n_absent': 2, 'n_layouts': 4, 'methods': methods}
    lat = tmp_path / 'lat'
    lat.mkdir()
    write_json(lat / 'qwen_base_point.json', {'method': 'qwen_base_point', 'median_s': 1.25, 'p95_s': 1.5, 'n': 100})
    write_json(tmp_path / 'summary.json', summary)
    write_json(tmp_path / 'sel.json', {'chosen': {'epochs': 4, 'lr': 2e-4}, 'rule': 'r'})
    assert Rp.main(['--eval-summary', str(tmp_path / 'summary.json'), '--latency-dir', str(lat), '--selection',
                    str(tmp_path / 'sel.json'), '--out-dir', str(tmp_path / 'rep')]) == 0
    text = (tmp_path / 'rep' / 'tabulka.md').read_text()
    assert 'shovívavé' in text and 'LoRA, 20 rozmístění: průměr' in text and '1,25 / 1,50' in text
    assert '4 epoch' in text
    rep = json.loads((tmp_path / 'rep' / 'report_summary.json').read_text())
    assert rep['curve']['x_layouts'] == [0, 10, 20]
    assert math.isclose(rep['lora_by_size']['10']['mean_sd']['success_at_10'][0], 0.25 + 0.0615)
    assert (tmp_path / 'rep' / 'curve.png').stat().st_size > 1000 and (tmp_path / 'rep' / 'curve.pdf').exists()
    assert Rp.main(['--eval-summary', str(tmp_path / 'summary.json'), '--out-dir', str(tmp_path / 'rep')]) == 2
