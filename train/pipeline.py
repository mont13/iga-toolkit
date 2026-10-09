#!/usr/bin/env python3
"""Whole path "lab data -> fine-tuning -> evaluation" in a fixed order (plan 4.6, task A6).

  python train/pipeline.py --data <DATA> --run <RUN> [--steps all]

DATA = folder with the session folders S1_<UTC>, S2_<UTC>, S3_<UTC> written by collect/scene_maker.py, each
with dataset.jsonl from collect/make_labels.py (or give --s1/--s2/--s3 explicitly). A session split into
several folders (e.g. a new calibration in the middle of collection) is given explicitly, one option per
folder: --s1 <folder 1> --s1 <folder 2>. Its rows are merged; sample_id and layout_id get the folder name
as prefix ("<folder>/<id>"), so they stay unique. Several folders of one session found automatically in
DATA are an error (move superseded ones to old/ or list the right ones explicitly).
Steps (each one a separate process, log in <RUN>/logs/, finished steps are skipped, nothing is overwritten):
  check            input check -> <RUN>/check.json and the merged, prefixed datasets <RUN>/datasets/S1|S2|S3.jsonl
                   used by all later steps (stops on errors)
  owlv2-threshold  OWLv2 scores on S2, threshold chosen on S2 -> <RUN>/owlv2/threshold.json
  select           epochs + learning rate chosen once on S2 -> <RUN>/selection/selection.json
  train            LoRA sizes x seeds -> <RUN>/adapters/n<N>_s<seed>/adapter
  predict          S3 IS OPENED HERE (only after the three steps above): answers of all methods
                   -> <RUN>/predictions/<method>.jsonl
  latency          separate process per method, warm-up 5, 100 queries -> <RUN>/latency/<method>.json
  evaluate         eval/evaluate.py, all methods at once -> <RUN>/eval/
  report           train/report.py -> <RUN>/report/ (tabulka.md, report_summary.json, curve.png, curve.pdf)
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    _ROOT = pathlib.Path(__file__).resolve().parents[1]
    if sys.path and pathlib.Path(sys.path[0]).resolve() == pathlib.Path(__file__).resolve().parent:
        sys.path[0] = str(_ROOT)
    elif str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from common.util import append_jsonl, read_json, read_jsonl, sha256_file, stamp, utc_now, write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
STEPS = ('check', 'owlv2-threshold', 'select', 'train', 'predict', 'latency', 'evaluate', 'report')
PROTOCOL_COUNTS = {'S1': (50, 10), 'S2': (10, 2), 'S3': (40, 10)}     # docs/PROTOKOL.md (S2: change of 9 Oct 2026)
ROW_FIELDS = ('sample_id', 'session', 'layout_id', 'object_id', 'object_name', 'query', 'present', 'image',
              'image_size', 'calibration_file', 'center_plane', 'answer')
PRESENT_FIELDS = ('point_px', 'gt_robot_xyz_m')


class PipelineError(RuntimeError):
    pass


# --------------------------------------------------------------------------- check
def find_sessions(args) -> dict[str, tuple[list[Path], bool]]:
    """session -> (folders, given explicitly)."""
    data = Path(args.data).resolve() if args.data else None
    out = {}
    for name in ('S1', 'S2', 'S3'):
        given = getattr(args, name.lower()) or []
        if given:
            out[name] = ([Path(d).resolve() for d in given], True)
        elif data is not None:
            out[name] = (sorted(p for p in data.glob(f'{name}_*') if p.is_dir()), False)
        else:
            out[name] = ([], False)
    return out


def aggregate(infos: list[dict]) -> dict:
    """Counts of one session over its folders."""
    tokens = {}
    for i in infos:
        tokens.update(i.get('visual_tokens') or {})
    seps = [i['min_separation_mm'] for i in infos if i.get('min_separation_mm') is not None]
    return {'layouts_ok': sum(i.get('layouts_ok', 0) for i in infos),
            'absent_layouts': sum(i.get('absent_layouts', 0) for i in infos),
            'rows': sum(i.get('rows', 0) for i in infos),
            'image_sizes': sorted({tuple(s) for i in infos for s in i.get('image_sizes', [])}),
            'min_separation_mm': min(seps) if seps else None,
            'calibration_sha256': sorted({i['calibration_sha256'] for i in infos if i.get('calibration_sha256')}),
            'visual_tokens': tokens, 'dirs': infos}


def check_session(name: str, d: Path, errors: list, warnings: list) -> dict:
    from PIL import Image

    from eval.parse import parse_point_answer
    from train.common import MAX_VISUAL_TOKENS, padded_size
    info = {'dir': str(d), 'session': name}
    for f in ('session.json', 'calibration.json', 'dataset.jsonl'):
        if not (d / f).exists():
            hint = (f' - spusť: cd {ROOT} && python collect/make_labels.py --session-dir {d}'
                    if f == 'dataset.jsonl' else '')
            errors.append(f'{d}: chybí {f}{hint}')
    if errors and not (d / 'dataset.jsonl').exists():
        return info
    session = read_json(d / 'session.json')
    calib = read_json(d / 'calibration.json')
    if session.get('session') != name:
        errors.append(f'{d}: session.json říká relace {session.get("session")!r}, adresář je {name}')
    if calib.get('status') != 'PASS':
        errors.append(f'{d}: kalibrace má stav {calib.get("status")} (musí být PASS)')
    info['calibration_sha256'] = sha256_file(d / 'calibration.json')
    info['calibration_gates'] = calib.get('gates')
    metas = [read_json(p) for p in sorted((d / 'layouts').glob('*/meta.json'))]
    status = {}
    for m in metas:
        status[m.get('status')] = status.get(m.get('status'), 0) + 1
    info['layouts_status'] = status
    ok = [m for m in metas if m.get('status') == 'ok']
    info['layouts_ok'] = len(ok)
    info['absent_layouts'] = sum(m.get('condition') == 'absent' for m in ok)
    info['conditions'] = {}
    for m in ok:
        info['conditions'][m.get('condition')] = info['conditions'].get(m.get('condition'), 0) + 1
    min_sep = []
    for m in ok:
        pts = [(o['x'], o['y']) for o in m.get('objects', []) if o.get('where') == 'table']
        dists = [math.dist(a, b) for i, a in enumerate(pts) for b in pts[:i]]
        if dists:
            min_sep.append(min(dists))
    info['min_separation_mm'] = 1000 * min(min_sep) if min_sep else None
    if min_sep and min(min_sep) < 0.1 - 1e-6:
        warnings.append(f'{name}: místa blíž než 100 mm ({1000 * min(min_sep):.1f} mm)')
    rows = read_jsonl(d / 'dataset.jsonl')
    info['rows'] = len(rows)
    info['rows_present'] = sum(1 for r in rows if r.get('present') is True)
    info['rows_absent'] = sum(1 for r in rows if r.get('present') is False)
    sizes, bad = set(), 0
    layouts_in_rows = {r.get('layout_id') for r in rows}
    if layouts_in_rows != {m['layout_id'] for m in ok}:
        errors.append(f'{name}: rozmístění v dataset.jsonl neodpovídají rozmístěním se stavem ok '
                      f'({len(layouts_in_rows)} proti {len(ok)})')
    checked_images = {}
    for r in rows:
        miss = [k for k in ROW_FIELDS if k not in r]
        if r.get('present') is True:
            miss += [k for k in PRESENT_FIELDS if r.get(k) is None]
        if miss:
            bad += 1
            if bad <= 5:
                errors.append(f'{name}/{r.get("sample_id")}: chybí pole {miss}')
            continue
        if r['session'] != name:
            errors.append(f'{r["sample_id"]}: pole session {r["session"]!r} v adresáři relace {name}')
        parsed = parse_point_answer(r['answer'], 'strict')
        if not parsed.ok or parsed.obj['present'] != r['present'] or parsed.obj['object_id'] != r['object_id']:
            errors.append(f'{r["sample_id"]}: pole answer neodpovídá present/object_id ({r["answer"]!r})')
        if r['present'] and r.get('point_in_image') is False:
            errors.append(f'{r["sample_id"]}: promítnutý střed leží mimo obraz')
        if r.get('calibration_sha256') and r['calibration_sha256'] != info['calibration_sha256']:
            errors.append(f'{r["sample_id"]}: calibration_sha256 nesedí s {d / "calibration.json"}')
        img = (d / r['image']) if not Path(r['image']).is_absolute() else Path(r['image'])
        if img not in checked_images:
            if not img.exists():
                checked_images[img] = None
            else:
                with Image.open(img) as im:
                    checked_images[img] = im.size
        size = checked_images[img]
        if size is None:
            continue
        if list(size) != list(r['image_size']):
            errors.append(f'{r["sample_id"]}: snímek má {size}, dataset říká {r["image_size"]}')
        else:
            sizes.add(tuple(size))
    missing_images = sum(1 for v in checked_images.values() if v is None)
    if missing_images:
        errors.append(f'{name}: chybí {missing_images} snímků (zkopíruj celé adresáře relací i s layouts/)')
    info['image_sizes'] = sorted(sizes)
    for w, h in sizes:
        w2, h2 = padded_size(w, h)
        tokens = w2 * h2 // 784
        info.setdefault('visual_tokens', {})[f'{w}x{h}'] = tokens
        if tokens > MAX_VISUAL_TOKENS:
            errors.append(f'{name}: snímek {w} x {h} = {tokens} vizuálních tokenů > {MAX_VISUAL_TOKENS}')
    info['dataset_sha256'] = sha256_file(d / 'dataset.jsonl')
    return info


def step_check(args, run: Path) -> None:
    from train.common import namespaced_rows
    sessions = find_sessions(args)
    errors, warnings, out = [], [], {'created_utc': utc_now(), 'sessions': {}}
    for name, (dirs, explicit) in sessions.items():
        flag = f'--{name.lower()}'
        if not dirs:
            errors.append(f'{name}: nenalezen adresář relace {name}_<UTC> v {args.data}; zadej ho přes {flag}')
            continue
        if len(dirs) > 1 and not explicit:
            errors.append(f'{name}: nalezeno {len(dirs)} adresářů relace ({", ".join(d.name for d in dirs)}). Patří-li '
                          f'všechny k relaci {name} (např. nová kalibrace uprostřed sběru), zadej je výslovně: '
                          + ' '.join(f'{flag} {d}' for d in dirs) + ' (spojí se, sample_id a layout_id dostanou '
                          'předponu adresáře). Nepotřebné adresáře přesuň do old/ mimo DATA.')
            continue
        if len({d.name for d in dirs}) != len(dirs):
            errors.append(f'{name}: dva zadané adresáře mají stejné jméno ({[str(d) for d in dirs]})')
            continue
        bad = [d for d in dirs if not d.name.startswith(name + '_')]
        if bad:
            errors.append(f'{name}: adresář {bad[0]} nepatří k relaci {name} (jméno musí začínat {name}_)')
            continue
        out['sessions'][name] = aggregate([check_session(name, d, errors, warnings) for d in dirs])
        if len(dirs) > 1:
            warnings.append(f'{name}: relace spojená ze {len(dirs)} adresářů ({", ".join(d.name for d in dirs)}); '
                            'sample_id a layout_id mají předponu adresáře')
    s = out['sessions']
    for name, (n, absent) in PROTOCOL_COUNTS.items():
        if name in s and (s[name]['layouts_ok'], s[name]['absent_layouts']) != (n, absent):
            warnings.append(f'{name}: {s[name]["layouts_ok"]} rozmístění, z toho {s[name]["absent_layouts"]} '
                            f's nepřítomným předmětem (protokol: {n} a {absent})')
    if all(k in s for k in ('S1', 'S2', 'S3')):
        if len({tuple(map(tuple, s[k]['image_sizes'])) for k in ('S1', 'S2', 'S3')}) != 1:
            warnings.append('relace mají různá rozlišení snímků')
        if set(s['S1']['calibration_sha256']) & set(s['S3']['calibration_sha256']):
            warnings.append('S3 má stejnou kalibraci jako S1 (plán: test jiný den, kamera znovu postavená a kalibrovaná)')
    merged = {}
    if not errors:
        for name, (dirs, _) in sessions.items():
            merged[name] = [row for d in dirs for row in namespaced_rows(d)]
            ids = [r['sample_id'] for r in merged[name]]
            if len(ids) != len(set(ids)):
                errors.append(f'{name}: duplicitní sample_id uvnitř jednoho adresáře')
    out.update(errors=errors, warnings=warnings, status='PASS' if not errors else 'FAIL')
    if not errors:
        target_dir = run / 'datasets'
        target_dir.mkdir(parents=True, exist_ok=True)
        for name, rows in merged.items():
            path = target_dir / f'{name}.jsonl'
            if path.exists():
                raise PipelineError(f'{path} už existuje bez check.json - přesuň ho do old/ nebo zvol nový --run')
            write_jsonl(path, rows)
            s[name].update(dataset=str(path), dataset_sha256=sha256_file(path), merged_rows=len(rows))
    target = run / ('check.json' if not errors else f'check_FAIL_{stamp()}.json')
    write_json(target, out)
    for w in warnings:
        print('VAROVÁNÍ: ' + w)
    for e in errors:
        print('CHYBA: ' + e)
    if errors:
        raise PipelineError(f'kontrola vstupu neprošla ({len(errors)} chyb), viz {target}')
    for name, info in s.items():
        sep = '–' if info['min_separation_mm'] is None else f'{info["min_separation_mm"]:.1f} mm'
        print(f'{name}: {info["layouts_ok"]} rozmístění ({info["absent_layouts"]} s nepřítomným), {info["rows"]} dotazů, '
              f'snímky {info["image_sizes"]}, min. rozestup {sep}, adresáře {[i["dir"] for i in info["dirs"]]}')


# --------------------------------------------------------------------------- helpers
def datasets(run: Path) -> dict[str, str]:
    """Merged, prefixed datasets written by the check step (used by every later step)."""
    check = read_json(run / 'check.json')
    return {name: info['dataset'] for name, info in check['sessions'].items()}


def model_args(args) -> list[str]:
    out = ['--model', args.model, '--revision', args.revision, '--device', args.device]
    if args.processor:
        out += ['--processor', args.processor]
    if args.processor_revision:
        out += ['--processor-revision', args.processor_revision]
    if args.allow_download:
        out += ['--allow-download']
    if args.allow_other_versions:
        out += ['--allow-other-versions']
    return out


def call(run: Path, step: str, name: str, cmd: list[str], env: dict) -> None:
    log = run / 'logs' / f'{step}__{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f'[{time.strftime("%H:%M:%S")}] {step}: {name} ...', flush=True)
    with log.open('a') as fh:
        fh.write(f'\n$ {" ".join(cmd)}\n')
        fh.flush()
        rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    duration = time.time() - started
    append_jsonl(run / 'pipeline_log.jsonl', {'utc': utc_now(), 'step': step, 'name': name, 'rc': rc,
                                              'duration_s': duration, 'cmd': cmd, 'log': str(log)})
    print(f'[{time.strftime("%H:%M:%S")}] {step}: {name} rc={rc} ({duration:.0f} s), log {log}', flush=True)
    if rc != 0:
        raise PipelineError(f'{step}/{name} selhal (rc {rc}), viz {log}')


def lora_methods(args) -> list[tuple[str, int, int]]:
    return [(f'lora_n{n}_s{s}', n, s) for n in map(int, args.sizes.split(',')) for s in map(int, args.seeds.split(','))]


def require(path: Path, what: str) -> None:
    if not path.exists():
        raise PipelineError(f'{what} chybí ({path}) - nejdřív předchozí krok')


# --------------------------------------------------------------------------- steps
def step_owlv2(args, run, env):
    ds = datasets(run)
    out = run / 'owlv2'
    if (out / 'threshold.json').exists():
        print('owlv2-threshold: hotovo dříve, přeskočeno')
        return
    out.mkdir(parents=True, exist_ok=True)
    scores = out / 'S2_scores.jsonl'
    if not scores.exists():
        call(run, 'owlv2-threshold', 'S2_scores', [sys.executable, 'eval/zero_shot.py', 'predict', '--dataset', ds['S2'],
                                                   '--session', 'S2', '--out', str(scores), '--model', 'owlv2',
                                                   '--threshold', '0.0', '--device', args.owlv2_device,
                                                   '--method', 'owlv2_zero_shot'], env)
    call(run, 'owlv2-threshold', 'select', [sys.executable, 'eval/zero_shot.py', 'select-threshold', '--dataset', ds['S2'],
                                            '--session', 'S2', '--scores', str(scores),
                                            '--out', str(out / 'threshold.json')], env)


def step_select(args, run, env):
    ds = datasets(run)
    if (run / 'selection' / 'selection.json').exists():
        print('select: hotovo dříve, přeskočeno')
        return
    cmd = [sys.executable, 'train/lora.py', 'select', '--train-dataset', ds['S1'], '--val-dataset', ds['S2'],
           '--out', str(run / 'selection'), '--layouts', str(args.selection_layouts), '--seed', str(args.selection_seed),
           '--lrs', args.lrs, '--max-epochs', str(args.max_epochs)] + model_args(args)
    call(run, 'select', 'S2', cmd, env)


def step_train(args, run, env):
    ds = datasets(run)
    require(run / 'selection' / 'selection.json', 'výběr nastavení')
    if all((run / 'adapters' / f'n{n}_s{s}' / 'DONE').exists() for _, n, s in lora_methods(args)):
        print('train: všechny běhy hotové dříve, přeskočeno')
        return
    cmd = [sys.executable, 'train/lora.py', 'train', '--train-dataset', ds['S1'], '--selection',
           str(run / 'selection' / 'selection.json'), '--sizes', args.sizes, '--seeds', args.seeds,
           '--out', str(run / 'adapters')] + model_args(args)
    call(run, 'train', 'adapters', cmd, env)


def gate(args, run) -> Path:
    """S3 is opened only after the threshold, the selection and all adapters exist."""
    require(run / 'owlv2' / 'threshold.json', 'práh OWLv2 z S2')
    sel = run / 'selection' / 'selection.json'
    require(sel, 'výběr nastavení na S2')
    for _, n, s in lora_methods(args):
        require(run / 'adapters' / f'n{n}_s{s}' / 'DONE', f'adaptér n{n}_s{s}')
    return sel


def step_predict(args, run, env):
    ds = datasets(run)
    sel = gate(args, run)
    out = run / 'predictions'
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'owlv2_zero_shot.jsonl').exists():
        append_jsonl(sel.parent / 's3_access.jsonl', {'utc': utc_now(), 'what': 'predict owlv2_zero_shot',
                                                      'selection_sha256': sha256_file(sel)})
        call(run, 'predict', 'owlv2_zero_shot', [sys.executable, 'eval/zero_shot.py', 'predict', '--dataset', ds['S3'],
                                                 '--session', 'S3', '--out', str(out / 'owlv2_zero_shot.jsonl'),
                                                 '--model', 'owlv2', '--threshold-file', str(run / 'owlv2' / 'threshold.json'),
                                                 '--device', args.owlv2_device, '--method', 'owlv2_zero_shot'], env)
    jobs = [('qwen_base_point', 'point', None), ('qwen_base_metres', 'metres', None)]
    jobs += [(m, 'point', str(run / 'adapters' / f'n{n}_s{s}' / 'adapter')) for m, n, s in lora_methods(args)]
    for method, prompt, adapter in jobs:
        target = out / f'{method}.jsonl'
        if target.exists():
            continue
        cmd = [sys.executable, 'train/predict.py', '--dataset', ds['S3'], '--session', 'S3', '--prompt', prompt,
               '--method', method, '--selection', str(sel), '--out', str(target)] + model_args(args)
        if adapter:
            cmd += ['--adapter', adapter]
        call(run, 'predict', method, cmd, env)


def step_latency(args, run, env):
    ds = datasets(run)
    sel = gate(args, run)
    out = run / 'latency'
    out.mkdir(parents=True, exist_ok=True)
    common = ['--dataset', ds['S3'], '--session', 'S3', '--selection', str(sel), '--n', str(args.latency_n),
              '--warmup', str(args.latency_warmup)]
    if not (out / 'owlv2_zero_shot.json').exists():
        cmd = [sys.executable, 'train/latency.py', '--kind', 'owlv2', '--method', 'owlv2_zero_shot', '--threshold-file',
               str(run / 'owlv2' / 'threshold.json'), '--out', str(out / 'owlv2_zero_shot.json'), '--device',
               args.owlv2_device] + common
        if args.allow_other_versions:
            cmd += ['--allow-other-versions']
        call(run, 'latency', 'owlv2_zero_shot', cmd, env)
    jobs = [('qwen_base_point', 'point', None), ('qwen_base_metres', 'metres', None)]
    jobs += [(m, 'point', str(run / 'adapters' / f'n{n}_s{s}' / 'adapter')) for m, n, s in lora_methods(args)]
    for method, prompt, adapter in jobs:
        target = out / f'{method}.json'
        if target.exists():
            continue
        cmd = [sys.executable, 'train/latency.py', '--kind', 'qwen', '--prompt', prompt, '--method', method,
               '--out', str(target)] + common + model_args(args)
        if adapter:
            cmd += ['--adapter', adapter]
        call(run, 'latency', method, cmd, env)


def step_evaluate(args, run, env):
    ds = datasets(run)
    if (run / 'eval' / 'summary.json').exists():
        print('evaluate: hotovo dříve, přeskočeno')
        return
    preds = sorted(str(p) for p in (run / 'predictions').glob('*.jsonl'))
    expected = 3 + len(lora_methods(args))
    if len(preds) != expected:
        raise PipelineError(f'predikcí je {len(preds)}, očekávám {expected}')
    call(run, 'evaluate', 'S3', [sys.executable, 'eval/evaluate.py', '--dataset', ds['S3'], '--predictions', *preds,
                                 '--session', 'S3', '--out-dir', str(run / 'eval')], env)


def step_report(args, run, env):
    require(run / 'eval' / 'summary.json', 'vyhodnocení')
    if (run / 'report' / 'tabulka.md').exists():
        print('report: hotovo dříve, přeskočeno')
        return
    call(run, 'report', 'S3', [sys.executable, 'train/report.py', '--eval-summary', str(run / 'eval' / 'summary.json'),
                               '--latency-dir', str(run / 'latency'), '--selection',
                               str(run / 'selection' / 'selection.json'), '--out-dir', str(run / 'report')], env)


def main(argv=None) -> int:
    from train.common import MODEL_ID, MODEL_REVISION
    from train.lora import DEFAULT_LRS, DEFAULT_MAX_EPOCHS, SELECTION_LAYOUTS, SELECTION_SEED
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='adresář s relacemi S1_*, S2_*, S3_*')
    ap.add_argument('--s1', action='append', help='adresář relace S1 (místo hledání v --data)')
    ap.add_argument('--s2', action='append')
    ap.add_argument('--s3', action='append')
    ap.add_argument('--run', required=True, help='výstupní adresář běhu')
    ap.add_argument('--steps', default='all', help='all nebo čárkami: ' + ','.join(STEPS))
    ap.add_argument('--sizes', default='10,20,40')
    ap.add_argument('--seeds', default='61,62,63')
    ap.add_argument('--selection-layouts', type=int, default=SELECTION_LAYOUTS)
    ap.add_argument('--selection-seed', type=int, default=SELECTION_SEED)
    ap.add_argument('--lrs', default=','.join(f'{v:g}' for v in DEFAULT_LRS))
    ap.add_argument('--max-epochs', type=int, default=DEFAULT_MAX_EPOCHS)
    ap.add_argument('--latency-n', type=int, default=100)
    ap.add_argument('--latency-warmup', type=int, default=5)
    ap.add_argument('--model', default=MODEL_ID)
    ap.add_argument('--revision', default=MODEL_REVISION)
    ap.add_argument('--processor', default=None)
    ap.add_argument('--processor-revision', default=None)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--owlv2-device', default=None, help='výchozí = --device')
    ap.add_argument('--hf-home', default=None, help='cache modelů (HF_HOME)')
    ap.add_argument('--allow-download', action='store_true')
    ap.add_argument('--allow-other-versions', action='store_true', help='jen testy kódu')
    args = ap.parse_args(argv)
    args.owlv2_device = args.owlv2_device or args.device
    steps = STEPS if args.steps == 'all' else tuple(s.strip() for s in args.steps.split(','))
    unknown = set(steps) - set(STEPS)
    if unknown:
        print(f'CHYBA: neznámé kroky {sorted(unknown)}', file=sys.stderr)
        return 2
    run = Path(args.run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    if args.hf_home:
        env['HF_HOME'] = str(Path(args.hf_home).resolve())
    if not args.allow_download:
        env['HF_HUB_OFFLINE'] = '1'
    append_jsonl(run / 'pipeline_log.jsonl', {'utc': utc_now(), 'event': 'start', 'argv': sys.argv, 'steps': steps})
    funcs = {'owlv2-threshold': step_owlv2, 'select': step_select, 'train': step_train, 'predict': step_predict,
             'latency': step_latency, 'evaluate': step_evaluate, 'report': step_report}
    try:
        for step in STEPS:
            if step not in steps:
                continue
            t0 = time.time()
            if step == 'check':
                if (run / 'check.json').exists():
                    before = {k: sorted(i['dir'] for i in v['dirs'])
                              for k, v in read_json(run / 'check.json')['sessions'].items()}
                    now = {k: sorted(str(d) for d in dirs) for k, (dirs, _) in find_sessions(args).items()}
                    if any(now[k] and now[k] != before.get(k) for k in now):
                        raise PipelineError(f'{run} už má check.json pro jiná data ({before}); zvol nový --run')
                    print('check: hotovo dříve, přeskočeno')
                else:
                    step_check(args, run)
            else:
                if not (run / 'check.json').exists():
                    raise PipelineError('chybí check.json - nejdřív krok check')
                funcs[step](args, run, env)
            append_jsonl(run / 'pipeline_log.jsonl', {'utc': utc_now(), 'event': 'step_done', 'step': step,
                                                      'duration_s': time.time() - t0})
    except PipelineError as exc:
        append_jsonl(run / 'pipeline_log.jsonl', {'utc': utc_now(), 'event': 'failed', 'reason': str(exc)})
        print(f'CHYBA: {exc}', file=sys.stderr)
        return 2
    print(f'Hotovo: kroky {", ".join(steps)} -> {run}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
