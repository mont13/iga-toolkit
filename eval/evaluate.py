#!/usr/bin/env python3
"""Evaluate saved model answers on a dataset (one script for every method of plan section 4.6).

Usage (from the toolkit root):
    python eval/evaluate.py --dataset data/S3_.../dataset.jsonl \
        --predictions preds_base.jsonl preds_lora.jsonl preds_owlv2.jsonl \
        --session S3 --out-dir results/S3_eval

Inputs
  dataset.jsonl   rows written by collect/make_labels.py (one row per query).
  predictions     JSONL rows {"sample_id", "method", "raw_text", "latency_s"?}; several methods
                  may share a file, the field "method" groups them.
Outputs (never overwritten; the script refuses an existing output)
  summary.json    all numbers incl. bootstrap intervals, input hashes and metric definitions;
  table.md        Czech table: strict reading per method plus a lenient-reading row;
  rows.jsonl      per-row results (method, reading, parse reason, error in mm, ...).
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
import sys
from pathlib import Path

from common.util import sha256_file, utc_now, write_json, write_jsonl
from eval import metrics as M

OUTPUT_FILES = ('summary.json', 'table.md', 'rows.jsonl')
SCHEMA = 'iga-toolkit/eval-summary/v1'
READING_LABEL = {'strict': 'striktní', 'lenient': 'shovívavé'}


def _num(value, digits=1):
    if value is None:
        return '–'
    return f'{value:.{digits}f}'.replace('.', ',')


def _pct(value):
    return '–' if value is None else _num(100.0 * value, 1) + ' %'


def _pct_ci(value, ci):
    text = _pct(value)
    if ci:
        text += f' [{_num(100 * ci[0], 1)}; {_num(100 * ci[1], 1)}]'
    return text


def _mm_ci(value, ci):
    text = _num(value, 1)
    if ci and value is not None:
        text += f' [{_num(ci[0], 1)}; {_num(ci[1], 1)}]'
    return text


def render_table(summary: dict) -> str:
    lines = [
        '# Vyhodnocení odpovědí',
        '',
        f'Relace: {summary["session_filter"] or "všechny"}; dotazů {summary["n_rows"]} '
        f'(přítomných {summary["n_present"]}, nepřítomných {summary["n_absent"]}), rozmístění {summary["n_layouts"]}.',
        f'Primární práh úspěchu {_num(M.PRIMARY_THRESHOLD_MM, 0)} mm. Intervaly: 95% bootstrap po rozmístěních, '
        f'B = {summary["bootstrap"]["B"]}, seed {summary["bootstrap"]["seed"]}.',
        'Jmenovatel je vždy celý počet dotazů (u úspěchu počet přítomných); chybějící nebo neplatná odpověď je neúspěch.',
        '',
        '| Metoda | Čtení | Platnost striktní | Platnost shovívavá | Správný předmět | Přítomnost '
        '| Úspěch do 5 mm | Úspěch do 10 mm | Úspěch do 20 mm | Medián chyby [mm] | P90 chyby [mm] | n chyb '
        '| Latence medián / p95 [s] |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for method, info in summary['methods'].items():
        for reading in ('strict', 'lenient'):
            s = info[reading]
            ci = s.get('ci95') or {}
            latency = (f'{_num(s["latency_median_s"], 2)} / {_num(s["latency_p95_s"], 2)}'
                       if s['latency_median_s'] is not None else '–')
            lines.append(
                f'| {method} ({info["kind"]}) | {READING_LABEL[reading]} '
                f'| {_pct_ci(s["validity_strict"], ci.get("validity_strict"))} | {_pct(s["validity_lenient"])} '
                f'| {_pct_ci(s["correct_object"], ci.get("correct_object"))} '
                f'| {_pct_ci(s["presence_accuracy"], ci.get("presence_accuracy"))} '
                f'| {_pct_ci(s["success_at_5"], ci.get("success_at_5"))} '
                f'| {_pct_ci(s["success_at_10"], ci.get("success_at_10"))} '
                f'| {_pct_ci(s["success_at_20"], ci.get("success_at_20"))} '
                f'| {_mm_ci(s["median_error_mm"], ci.get("median_error_mm"))} | {_num(s["p90_error_mm"], 1)} '
                f'| {s["n_error"]} | {latency} |')
    lines += ['', 'Falešné přijetí (nepřítomný předmět označen jako přítomný) a falešné odmítnutí:', '',
              '| Metoda | Čtení | Falešné přijetí | Falešné odmítnutí | Predikcí navíc (mimo dataset) |',
              '|---|---|---|---|---|']
    for method, info in summary['methods'].items():
        for reading in ('strict', 'lenient'):
            s = info[reading]
            lines.append(f'| {method} | {READING_LABEL[reading]} | {_pct(s["false_accept_rate"])} '
                         f'| {_pct(s["false_reject_rate"])} | {info["extra_predictions"]} |')
    return '\n'.join(lines) + '\n'


def run(dataset_paths, prediction_paths, out_dir, session=None, kind='auto',
        B=M.BOOTSTRAP_B, seed=M.BOOTSTRAP_SEED) -> dict:
    out_dir = Path(out_dir).expanduser().resolve()
    existing = [name for name in OUTPUT_FILES if (out_dir / name).exists()]
    if existing:
        raise M.EvalError(f'výstup už existuje ({", ".join(existing)} v {out_dir}); zvol nový --out-dir')
    rows = M.load_dataset(dataset_paths, session)
    if not rows:
        raise M.EvalError('po filtru relace nezbyl žádný řádek datasetu')
    predictions = M.load_predictions(prediction_paths)
    if not predictions:
        raise M.EvalError('soubory s predikcemi jsou prázdné')
    results = M.evaluate_all(rows, predictions, kind, B, seed)
    first = next(iter(results.values()))['readings']['strict']
    summary = {
        'schema': SCHEMA, 'created_utc': utc_now(), 'session_filter': session,
        'n_rows': first['n_rows'], 'n_present': first['n_present'], 'n_absent': first['n_absent'],
        'n_layouts': first['n_layouts'],
        'thresholds_mm': list(M.THRESHOLDS_MM), 'primary_threshold_mm': M.PRIMARY_THRESHOLD_MM,
        'bootstrap': {'B': B, 'seed': seed, 'level': M.CI_LEVEL, 'unit': 'layout (session, layout_id)'},
        'inputs': {
            'datasets': [{'path': str(Path(p).resolve()), 'sha256': sha256_file(p)} for p in dataset_paths],
            'predictions': [{'path': str(Path(p).resolve()), 'sha256': sha256_file(p)} for p in prediction_paths],
            'evaluator': {'path': str(Path(M.__file__).resolve()), 'sha256': sha256_file(M.__file__)},
        },
        'definitions': M.__doc__,
        'methods': {method: {'kind': r['kind'], 'extra_predictions': r['extra_predictions'],
                             'strict': r['readings']['strict'], 'lenient': r['readings']['lenient']}
                    for method, r in results.items()},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    per_row = []
    for method, r in results.items():
        for reading in ('strict', 'lenient'):
            for row in r['rows'][reading]:
                per_row.append(dict(row, method=method))
    write_jsonl(out_dir / 'rows.jsonl', per_row)
    (out_dir / 'table.md').write_text(render_table(summary), encoding='utf-8')
    write_json(out_dir / 'summary.json', summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', nargs='+', action='extend', required=True, help='dataset.jsonl (jeden nebo více)')
    parser.add_argument('--predictions', nargs='+', action='extend', required=True, help='predikce JSONL')
    parser.add_argument('--out-dir', required=True, help='nový adresář pro výstup')
    parser.add_argument('--session', default=None, help='jen tato relace, např. S3')
    parser.add_argument('--kind', default='auto', choices=M.KINDS)
    parser.add_argument('--bootstrap', type=int, default=M.BOOTSTRAP_B, help='počet bootstrap vzorků')
    parser.add_argument('--seed', type=int, default=M.BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    try:
        summary = run(args.dataset, args.predictions, args.out_dir, args.session, args.kind,
                      args.bootstrap, args.seed)
    except (M.EvalError, OSError, ValueError, KeyError) as exc:
        print(f'CHYBA: {exc}', file=sys.stderr)
        return 2
    print(f'Hotovo: {summary["n_rows"]} dotazů, metody: {", ".join(summary["methods"])}. '
          f'Výstup: {Path(args.out_dir).resolve()}')
    for method, info in summary['methods'].items():
        s = info['strict']
        print(f'  {method}: platnost {_pct(s["validity_strict"])}, správný předmět {_pct(s["correct_object"])}, '
              f'úspěch do 10 mm {_pct(s["success_at_10"])}, medián chyby {_num(s["median_error_mm"])} mm')
    return 0


if __name__ == '__main__':
    sys.exit(main())
