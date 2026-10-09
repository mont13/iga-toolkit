#!/usr/bin/env python3
"""Response time by the protocol: separate process, warm-up, 100 queries, median and 95th percentile.

One query = one dataset row: read the stored image, build the input, run the model, decode the answer
(the same work as one answer of train/predict.py). Rows are taken in sample_id order, cyclically, after
--warmup untimed queries. Same procedure for every method:
  --kind qwen  [--adapter DIR] --prompt point|metres     (base model or LoRA)
  --kind owlv2 --threshold-file F                        (zero-shot detector, one text query per row)
Percentiles: numpy linear interpolation (as eval/metrics.py).

Example: python train/latency.py --dataset S3/dataset.jsonl --session S3 --kind qwen --prompt point \
             --method qwen_base_point --selection run/selection/selection.json --out run/latency/qwen_base_point.json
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
import sys
import time
from pathlib import Path

import numpy as np

from common.util import read_json, utc_now, write_json
from train import qwen
from train.common import (SessionContext, TrainError, file_record, image_path, load_rows, prompt_for,
                          toolkit_revision, versions)
from train.predict import test_gate


def owlv2_query(detector, threshold: float):
    from PIL import Image

    from eval.zero_shot import answer_for

    def run(row):
        with Image.open(image_path(row)) as im:
            image = im.convert('RGB')
        per_text = detector.detect(image, [row['object_name']])
        best = max(per_text[0], key=lambda c: c[0]) if per_text and per_text[0] else None
        ans = answer_for(row, best[0] if best else None, best[1] if best else None, threshold)
        return json.dumps(ans, separators=(',', ':'))
    return run


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', required=True)
    ap.add_argument('--session', default=None)
    ap.add_argument('--kind', choices=('qwen', 'owlv2'), required=True)
    ap.add_argument('--prompt', choices=('point', 'metres'), default='point')
    ap.add_argument('--adapter', default=None)
    ap.add_argument('--threshold-file', default=None)
    ap.add_argument('--detector-model-id', default=None)
    ap.add_argument('--method', required=True)
    ap.add_argument('--selection', default=None)
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--allow-other-versions', action='store_true', help='jen testy kódu')
    qwen.add_model_args(ap)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    try:
        if out.exists():
            raise TrainError(f'{out} už existuje - nic se nepřepisuje')
        rows = sorted(load_rows(args.dataset, args.session), key=lambda r: r['sample_id'])
        test_gate(rows, args.selection, f'latency {args.method}')
        started = time.perf_counter()
        torch = None
        if args.kind == 'qwen':
            model, processor, torch, _, _ = qwen.load(args, args.adapter, not args.allow_other_versions)
            ctx = SessionContext()

            def run(row):
                text, system = prompt_for(row, args.prompt, ctx)
                return qwen.answer(model, processor, torch, row, text, system, args.device)['raw_text']
        else:
            if not args.threshold_file:
                raise TrainError('--kind owlv2 potřebuje --threshold-file (práh vybraný na S2)')
            from eval.zero_shot import make_detector
            threshold = float(read_json(args.threshold_file)['threshold'])
            detector = make_detector('owlv2', args.detector_model_id, args.device)
            run = owlv2_query(detector, threshold)
            import torch as _torch
            torch = _torch
        loading_s = time.perf_counter() - started
        for i in range(args.warmup):
            run(rows[i % len(rows)])
        times, answers = [], []
        for i in range(args.n):
            row = rows[i % len(rows)]
            qwen.sync(torch, args.device)
            t0 = time.perf_counter()
            text = run(row)
            qwen.sync(torch, args.device)
            times.append(time.perf_counter() - t0)
            answers.append({'sample_id': row['sample_id'], 'latency_s': times[-1], 'raw_text': text})
        arr = np.asarray(times, float)
        result = {'created_utc': utc_now(), 'method': args.method, 'kind': args.kind, 'prompt_kind': args.prompt,
                  'adapter': args.adapter, 'n': args.n, 'warmup': args.warmup,
                  'median_s': float(np.median(arr)), 'p95_s': float(np.percentile(arr, 95)),
                  'mean_s': float(arr.mean()), 'min_s': float(arr.min()), 'max_s': float(arr.max()),
                  'loading_s': loading_s, 'definition': 'stored image -> decoded answer, one dataset row per query, '
                  'rows cyclically in sample_id order after the warm-up; separate process',
                  'model': qwen.model_info(args) if args.kind == 'qwen' else {'detector': 'owlv2',
                                                                              'device': args.device},
                  'gpu': qwen.gpu_info(torch, args.device), 'datasets': [file_record(p) for p in args.dataset],
                  'toolkit_revision': toolkit_revision(), 'versions': versions(), 'queries': answers}
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, result)
        print(f'{args.method}: medián {result["median_s"]:.3f} s, p95 {result["p95_s"]:.3f} s (n = {args.n}) -> {out}')
        return 0
    except TrainError as exc:
        print(f'CHYBA: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
