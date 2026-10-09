#!/usr/bin/env python3
"""Synthetic demo: renderer -> dataset.jsonl -> zero-shot detector (no training) -> evaluation.

CPU only, no robot, no camera, no GPU. Every step is a toolkit command run as a separate process:

  1. data_gen/render_dataset.py           validation set (session S2) and test set (session S3),
                                          rendered with the project renderer and its known camera
  2. eval/zero_shot.py predict            OWLv2 scores on S2 (threshold 0)
  3. eval/zero_shot.py select-threshold   score threshold chosen on S2 only
  4. eval/zero_shot.py predict            answers on S3 with the S2 threshold (S3 is used once)
  5. eval/evaluate.py                     validity, response time, error in mm, success within 5/10/20 mm,
                                          95 % bootstrap intervals over layouts

The first run downloads the OWLv2 weights (about 0.6 GB) into the Hugging Face cache (HF_HOME).
The numbers are a software check on synthetic images, not a measurement: every layout contains all
three objects (no absent object, no occlusion) on a flat background.

Usage (toolkit root):
    python examples/synthetic_demo.py --out runs/demo
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHOD = 'owlv2_zero_shot'


def step(title: str, args: list[str], timings: dict) -> None:
    print(f'\n== {title}\n$ python {" ".join(args)}', flush=True)
    t0 = time.monotonic()
    subprocess.run([sys.executable] + args, cwd=ROOT, check=True)
    timings[title] = round(time.monotonic() - t0, 1)
    print(f'   ({timings[title]} s)', flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='new output folder (refused if it exists)')
    ap.add_argument('--val-layouts', type=int, default=4, help='layouts of the validation set S2 (default 4)')
    ap.add_argument('--test-layouts', type=int, default=8, help='layouts of the test set S3 (default 8)')
    ap.add_argument('--model', default='owlv2', choices=['owlv2', 'grounding-dino'])
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args(argv)
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        print(f'ERROR: {out} already exists; choose a new --out folder', file=sys.stderr)
        return 2
    out.mkdir(parents=True)
    val, test = out / 'val', out / 'test'
    timings: dict[str, float] = {}
    t_start = time.monotonic()
    step('1a. render validation set (S2)', ['data_gen/render_dataset.py', '--out', str(val), '--layouts',
                                            str(args.val_layouts), '--prefix', 'demo_val', '--session', 'S2'], timings)
    step('1b. render test set (S3)', ['data_gen/render_dataset.py', '--out', str(test), '--layouts',
                                      str(args.test_layouts), '--prefix', 'demo_test', '--session', 'S3'], timings)
    step('2. detector scores on S2', ['eval/zero_shot.py', 'predict', '--dataset', str(val / 'dataset.jsonl'),
                                      '--threshold', '0.0', '--out', str(val / 'owlv2_val_predictions.jsonl'),
                                      '--model', args.model, '--device', args.device, '--method', METHOD], timings)
    step('3. threshold chosen on S2', ['eval/zero_shot.py', 'select-threshold', '--dataset', str(val / 'dataset.jsonl'),
                                       '--scores', str(val / 'owlv2_val_predictions.jsonl'),
                                       '--out', str(val / 'threshold.json'), '--model', args.model], timings)
    step('4. answers on S3', ['eval/zero_shot.py', 'predict', '--dataset', str(test / 'dataset.jsonl'),
                              '--threshold-file', str(val / 'threshold.json'),
                              '--out', str(test / 'owlv2_predictions.jsonl'),
                              '--model', args.model, '--device', args.device, '--method', METHOD], timings)
    step('5. evaluation on S3', ['eval/evaluate.py', '--dataset', str(test / 'dataset.jsonl'),
                                 '--predictions', str(test / 'owlv2_predictions.jsonl'),
                                 '--out-dir', str(test / 'eval'), '--session', 'S3'], timings)

    summary = json.loads((test / 'eval' / 'summary.json').read_text())
    s = summary['methods'][METHOD]['strict']
    ci = s.get('ci95') or {}
    threshold = json.loads((val / 'threshold.json').read_text())['threshold']

    def pct(v):
        return 'n/a' if v is None else f'{100 * v:.1f} %'

    def num(v, unit, digits=1):
        return 'n/a' if v is None else f'{v:.{digits}f} {unit}'

    lines = [
        f'Test set S3: {summary["n_rows"]} queries in {summary["n_layouts"]} layouts; '
        f'method {METHOD} (no training), threshold {threshold} chosen on S2.',
        f'  validity of the answer (strict JSON):  {pct(s["validity_strict"])}',
        f'  response time (median / p95):          {num(s["latency_median_s"], "s", 2)} / {num(s["latency_p95_s"], "s", 2)}',
        f'  position error (median / p90):         {num(s["median_error_mm"], "mm")} / {num(s["p90_error_mm"], "mm")}',
        f'  success within 10 mm:                  {pct(s["success_at_10"])}'
        + (f'  (95 % CI over layouts {pct(ci["success_at_10"][0])} - {pct(ci["success_at_10"][1])})'
           if ci.get('success_at_10') else ''),
        f'  success within 5 / 20 mm:              {pct(s["success_at_5"])} / {pct(s["success_at_20"])}',
    ]
    total = round(time.monotonic() - t_start, 1)
    print('\n== result (synthetic software check, not a measurement)')
    print('\n'.join(lines))
    print(f'\nFiles: {test / "eval" / "summary.json"}, {test / "eval" / "table.md"}, {test / "eval" / "rows.jsonl"}')
    print(f'Total time: {total} s')
    (out / 'demo_summary.json').write_text(json.dumps({
        'method': METHOD, 'threshold_from_S2': threshold, 'n_rows': summary['n_rows'],
        'n_layouts': summary['n_layouts'], 'validity_strict': s['validity_strict'],
        'latency_median_s': s['latency_median_s'], 'latency_p95_s': s['latency_p95_s'],
        'median_error_mm': s['median_error_mm'], 'p90_error_mm': s['p90_error_mm'],
        'success_at_5': s['success_at_5'], 'success_at_10': s['success_at_10'], 'success_at_20': s['success_at_20'],
        'ci95_success_at_10': ci.get('success_at_10'), 'step_seconds': timings, 'total_seconds': total,
    }, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
