#!/usr/bin/env python3
"""Answers of the base model or of a LoRA adapter for every row of a dataset -> predictions JSONL for
eval/evaluate.py: {"sample_id", "method", "raw_text", "latency_s", ...}.

--prompt point   : user text = row['query'] (configuration template), no system prompt;
--prompt metres  : original metres prompt of the synthetic experiment with this session's numbers + its
                   system prompt (base model only; plan 4.6, item 3).
Rows of the test session S3 are answered only with --selection pointing to a finished selection
(selection.json, status "selected"): S3 is opened once, after everything was chosen on S2. Every opening
is appended to <selection dir>/s3_access.jsonl.

latency_s per row = stored image -> decoded answer (after --warmup untimed answers on the first rows).
The protocol latency (separate process, warm-up, 100 queries) is train/latency.py.

Example: python train/predict.py --dataset S3/dataset.jsonl --session S3 --prompt point --method qwen_base_point \
             --selection run/selection/selection.json --out run/predictions/qwen_base_point.jsonl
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
from pathlib import Path

from common.util import append_jsonl, read_json, utc_now, write_json
from train import qwen
from train.common import (SELECTION_SCHEMA, SessionContext, TrainError, file_record, is_test_row, load_rows,
                          prompt_for, toolkit_revision, versions)


def test_gate(rows: list[dict], selection: str | None, what: str) -> dict | None:
    """S3 rows need a finished selection; logs the opening. Returns the selection record (or None)."""
    if not any(is_test_row(r) for r in rows):
        return None
    if not selection:
        raise TrainError(f'{what}: řádky testu S3 jen s --selection (dokončený výběr nastavení na S2)')
    record = read_json(selection)
    if record.get('schema') != SELECTION_SCHEMA or record.get('status') != 'selected':
        raise TrainError(f'{selection}: výběr nastavení není dokončený - S3 zůstává zavřená')
    append_jsonl(Path(selection).resolve().parent / 's3_access.jsonl',
                 {'utc': utc_now(), 'what': what, 'selection_sha256': file_record(selection)['sha256']})
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', nargs='+', required=True)
    ap.add_argument('--session', default=None)
    ap.add_argument('--prompt', choices=('point', 'metres'), required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--adapter', default=None, help='adresář adaptéru LoRA (…/adapter)')
    ap.add_argument('--selection', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--limit', type=int, default=None, help='jen prvních N řádků (testy)')
    ap.add_argument('--allow-other-versions', action='store_true', help='jen testy kódu')
    qwen.add_model_args(ap)
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    try:
        if out.exists():
            raise TrainError(f'{out} už existuje - nic se nepřepisuje')
        if args.adapter and args.prompt != 'point':
            raise TrainError('adaptér je doladěný jen na zadání "bod v obraze"')
        rows = load_rows(args.dataset, args.session)
        rows = sorted(rows, key=lambda r: r['sample_id'])[:args.limit]
        test_gate(rows, args.selection, f'predict {args.method}')
        model, processor, torch, _, loading_s = qwen.load(args, args.adapter, not args.allow_other_versions)
        ctx = SessionContext()
        for row in rows[:max(0, args.warmup)]:
            text, system = prompt_for(row, args.prompt, ctx)
            qwen.answer(model, processor, torch, row, text, system, args.device)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {'method': args.method, 'prompt_kind': args.prompt, 'adapter': args.adapter, **qwen.model_info(args)}
        with out.open('x') as fh:
            for i, row in enumerate(rows, 1):
                text, system = prompt_for(row, args.prompt, ctx)
                res = qwen.answer(model, processor, torch, row, text, system, args.device)
                fh.write(json.dumps({'sample_id': row['sample_id'], 'source_sample_id': row.get('source_sample_id'),
                                     'method': args.method, 'raw_text': res['raw_text'],
                                     'latency_s': res['latency_s'], 'generation_s': res['generation_s'],
                                     'generated_tokens': res['generated_tokens'], 'prompt_tokens': res['prompt_tokens'],
                                     'prompt_kind': args.prompt, 'adapter': args.adapter}, ensure_ascii=False) + '\n')
                fh.flush()
                if i % 30 == 0:
                    print(f'{args.method}: {i}/{len(rows)}', flush=True)
        write_json(out.with_suffix('.meta.json'), {**meta, 'created_utc': utc_now(), 'rows': len(rows),
                                                   'datasets': [file_record(p) for p in args.dataset],
                                                   'loading_s': loading_s, 'warmup': args.warmup,
                                                   'gpu': qwen.gpu_info(torch, args.device),
                                                   'toolkit_revision': toolkit_revision(), 'versions': versions(),
                                                   'adapter_record': (file_record(Path(args.adapter) /
                                                                                  'adapter_model.safetensors')
                                                                      if args.adapter else None)})
        print(f'Hotovo: {len(rows)} odpovědí {args.method} -> {out}')
        return 0
    except TrainError as exc:
        print(f'CHYBA: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
