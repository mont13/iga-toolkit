#!/usr/bin/env python3
"""LoRA fine-tuning of Qwen2.5-VL-3B for the point answer (plan 4.6, item 4).

select  - chooses the number of epochs and the learning rate ONCE on S2 (validation), before S3 is opened:
          one training run per learning rate on the first --layouts layouts of S1 (order of --seed), after
          every epoch greedy answers on all S2 rows are scored with eval/metrics.py (strict reading).
          Rule: highest S2 success <= 10 mm; tie -> lower S2 median error; tie -> fewer epochs; tie -> lower
          learning rate. Writes selection.json (status "selected"); no adapter of the selection is kept.
train   - final runs with the selected epochs and learning rate, unchanged, for every size x seed:
          <out>/n<N>_s<seed>/adapter (+ config.json, training_log.jsonl, training_summary.json, DONE).
          An unfinished run directory (no DONE) is moved to <out>/old/ and repeated.

Both commands refuse rows of the test session S3.

Examples (toolkit root, GPU server):
  python train/lora.py select --train-dataset S1/dataset.jsonl --val-dataset S2/dataset.jsonl --out run/selection
  python train/lora.py train --train-dataset S1/dataset.jsonl --selection run/selection/selection.json \
      --sizes 10,20,40 --seeds 61,62,63 --out run/adapters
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
import gc
import json
import math
import random
import re
import shutil
import statistics
import sys
import time
from pathlib import Path

from common.util import read_json, stamp, utc_now, write_json, write_jsonl
from train import qwen
from train.common import (LANGUAGE_ATTENTION_RE, LORA, MAX_SEQUENCE_TOKENS, OPTIMIZER, SELECTION_SCHEMA,
                          TRAIN_SCHEMA, TrainError, file_record, layout_order, load_rows, prompt_for,
                          refuse_test, subset_rows, toolkit_revision, versions)
from train.core import CompletionCollator

DEFAULT_LRS = (1e-4, 2e-4, 4e-4)
DEFAULT_MAX_EPOCHS = 8
SELECTION_LAYOUTS = 20
SELECTION_SEED = 60
SELECTION_RULE = ('highest S2 success_at_10 (strict); tie -> lower S2 median error; tie -> fewer epochs; '
                  'tie -> lower learning rate')


def emit(event: str, **kw) -> None:
    print(json.dumps({'utc': utc_now(), 'event': event, **kw}, ensure_ascii=False), flush=True)


# --------------------------------------------------------------------------- one training run
def score_rows(rows, predictions: dict) -> dict:
    """S2 metrics of greedy answers (eval/metrics.py, point_px, strict reading)."""
    from eval.metrics import evaluate_method
    res = evaluate_method(rows, predictions, kind='point_px', B=200, seed=0)
    s = res['readings']['strict']
    return {k: s[k] for k in ('validity_strict', 'correct_object', 'presence_accuracy', 'success_at_5',
                              'success_at_10', 'success_at_20', 'median_error_mm', 'p90_error_mm', 'n_error')}


def run_training(args, train_rows: list[dict], epochs: int, lr: float, seed: int, out: Path,
                 val_rows: list[dict] | None = None, save_final: bool = True, label: str = '') -> dict:
    """Train one adapter; optionally score val_rows (greedy answers) after every epoch."""
    torch, transformers, peft = qwen.stack(not args.allow_other_versions)
    random.seed(seed)
    torch.manual_seed(seed)
    if args.device.startswith('cuda'):
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    processor = qwen.load_processor(args, transformers)
    model = qwen.load_model(args, torch, transformers)
    loading_s = time.perf_counter() - started
    pattern = re.compile(LANGUAGE_ATTENTION_RE)
    targets = [name for name, _ in model.named_modules() if pattern.fullmatch(name)]
    if not targets or any('visual' in name for name in targets):
        raise TrainError('nenalezeny jazykové attention moduly pro LoRA')
    model = peft.get_peft_model(model, peft.LoraConfig(target_modules=LANGUAGE_ATTENTION_RE, **LORA))
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable or any('lora_' not in n or '.language_model.' not in n for n in trainable):
        raise TrainError('trénovatelné parametry mimo LoRA jazykové attention')
    image_tokens = [model.config.image_token_id, model.config.vision_start_token_id, model.config.vision_end_token_id]
    collator = CompletionCollator(processor, MAX_SEQUENCE_TOKENS, image_tokens)
    optimizer = torch.optim.AdamW(list(trainable.values()), lr=lr, weight_decay=OPTIMIZER['weight_decay'],
                                  betas=tuple(OPTIMIZER['betas']))
    out.mkdir(parents=True, exist_ok=False)
    log_rows = []
    # preflight: the two longest sequences forward + backward without an update (memory check)
    worst = sorted(train_rows, key=lambda r: len(processor.tokenizer.encode(r['query'] + r['answer'],
                                                                             add_special_tokens=False)),
                   reverse=True)[:2]
    model.train()
    for row in worst:
        optimizer.zero_grad(set_to_none=True)
        batch = qwen.move(collator([row]), args.device)
        with qwen.autocast(torch, args.device):
            pre = model(**batch, use_cache=False)
        pre.loss.backward()
    optimizer.zero_grad(set_to_none=True)
    qwen.sync(torch, args.device)
    preflight = {'sample_ids': [r['sample_id'] for r in worst]}
    if args.device.startswith('cuda'):
        free, total = torch.cuda.mem_get_info()
        preflight.update(free_bytes=free, total_bytes=total, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if free < 1024 ** 3:
            raise TrainError('po nejdelších sekvencích zbývá < 1 GiB VRAM')
    del pre, batch
    accum = int(OPTIMIZER['grad_accumulation'])
    steps, step_times, epochs_out = 0, [], []
    t_train = time.perf_counter()
    for epoch in range(1, epochs + 1):
        order = list(train_rows)
        random.Random(seed + epoch * 100003).shuffle(order)
        model.train()
        losses = []
        for offset in range(0, len(order), accum):
            group = order[offset:offset + accum]
            optimizer.zero_grad(set_to_none=True)
            t0 = time.perf_counter()
            group_loss = 0.0
            for row in group:
                batch = qwen.move(collator([row]), args.device)
                with qwen.autocast(torch, args.device):
                    result = model(**batch, use_cache=False)
                    loss = result.loss / len(group)
                if not torch.isfinite(loss):
                    raise TrainError(f'nekonečná ztráta ({row["sample_id"]})')
                loss.backward()
                group_loss += float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_(list(trainable.values()), OPTIMIZER['grad_clip_norm'])
            optimizer.step()
            qwen.sync(torch, args.device)
            steps += 1
            step_times.append(time.perf_counter() - t0)
            losses.append(group_loss)
            log_rows.append({'epoch': epoch, 'step': steps, 'rows': len(group), 'loss': group_loss,
                             'step_s': step_times[-1]})
        record = {'epoch': epoch, 'optimizer_steps': steps, 'mean_loss': statistics.mean(losses)}
        if val_rows:
            model.eval()
            preds = {}
            pred_rows = []
            for row in val_rows:
                text, system = prompt_for(row, 'point')
                res = qwen.answer(model, processor, torch, row, text, system, args.device)
                preds[row['sample_id']] = {'sample_id': row['sample_id'], 'method': label, 'raw_text': res['raw_text'],
                                           'latency_s': res['latency_s']}
                pred_rows.append({**preds[row['sample_id']], 'generated_tokens': res['generated_tokens'], 'epoch': epoch})
            write_jsonl(out / f'val_predictions_epoch_{epoch:02d}.jsonl', pred_rows)
            record['val'] = score_rows(val_rows, preds)
            model.train()
        epochs_out.append(record)
        emit('epoch_done', run=label, epoch=epoch, steps=steps, mean_loss=record['mean_loss'], val=record.get('val'))
    train_s = time.perf_counter() - t_train
    write_jsonl(out / 'training_log.jsonl', log_rows)
    summary = {'schema': TRAIN_SCHEMA, 'label': label, 'epochs': epochs, 'lr': lr, 'seed': seed,
               'train_rows': len(train_rows), 'optimizer_steps': steps, 'epoch_records': epochs_out,
               'loading_s': loading_s, 'training_s': train_s,
               'step_s_median': statistics.median(step_times) if step_times else None,
               'preflight': preflight, 'lora_targets': len(targets),
               'trainable_parameters': sum(p.numel() for p in trainable.values()),
               'token_audit': {'calls': len(collator.audits),
                               'min_tokens': min(a['total_tokens'] for a in collator.audits),
                               'max_tokens': max(a['total_tokens'] for a in collator.audits),
                               'examples': collator.audits[:3]}}
    if args.device.startswith('cuda'):
        summary['max_vram_allocated_bytes'] = torch.cuda.max_memory_allocated()
    if save_final:
        adapter = out / 'adapter'
        model.save_pretrained(adapter, safe_serialization=True)
        from safetensors.torch import load_file
        saved = load_file(str(adapter / 'adapter_model.safetensors'), device='cpu')
        live = peft.get_peft_model_state_dict(model)
        if set(saved) != set(live) or any(not torch.equal(saved[k], live[k].detach().cpu()) for k in saved):
            raise TrainError('uložený adaptér se liší od vah v paměti')
        summary['adapter'] = {'path': str(adapter), 'files': {p.name: file_record(p)['sha256']
                                                              for p in adapter.iterdir() if p.is_file()}}
    write_json(out / 'training_summary.json', summary)
    del model, processor, optimizer, trainable, collator
    gc.collect()
    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()
    return summary


def base_record(args, train_paths, extra: dict | None = None) -> dict:
    return {'created_utc': utc_now(), 'model': qwen.model_info(args), 'lora': LORA,
            'lora_target_regex': LANGUAGE_ATTENTION_RE, 'optimizer': OPTIMIZER,
            'max_sequence_tokens': MAX_SEQUENCE_TOKENS, 'train_datasets': [file_record(p) for p in train_paths],
            'toolkit_revision': toolkit_revision(), 'versions': versions(), **(extra or {})}


# --------------------------------------------------------------------------- select
def choose(table: list[dict]) -> dict:
    def key(r):
        med = r['val']['median_error_mm']
        return (-(r['val']['success_at_10'] or 0.0), med if med is not None else math.inf, r['epoch'], r['lr'])
    return min(table, key=key)


def cmd_select(args) -> int:
    out = Path(args.out).resolve()
    if (out / 'selection.json').exists():
        raise TrainError(f'{out / "selection.json"} už existuje (výběr se dělá jednou)')
    train = load_rows(args.train_dataset, args.train_session)
    val = load_rows(args.val_dataset, args.val_session)
    refuse_test(train, 'výběr nastavení (trénink)')
    refuse_test(val, 'výběr nastavení (validace)')
    if {r['sample_id'] for r in train} & {r['sample_id'] for r in val}:
        raise TrainError('trénovací a validační řádky se překrývají')
    subset, layouts = subset_rows(train, args.layouts, args.seed)
    lrs = [float(v) for v in args.lrs.split(',')]
    out.mkdir(parents=True, exist_ok=True)
    record = base_record(args, args.train_dataset, {
        'schema': SELECTION_SCHEMA, 'status': 'running', 'rule': SELECTION_RULE, 'lrs': lrs,
        'max_epochs': args.max_epochs, 'selection_layouts': args.layouts, 'selection_seed': args.seed,
        'subset_layouts': layouts, 'val_datasets': [file_record(p) for p in args.val_dataset],
        'val_rows': len(val), 'train_rows': len(subset)})
    write_json(out / 'selection_running.json', record)
    table = []
    for lr in lrs:
        run_dir = out / f'lr_{lr:g}'
        if run_dir.exists():           # unfinished earlier attempt: keep it, never delete
            (out / 'old').mkdir(exist_ok=True)
            shutil.move(str(run_dir), str(out / 'old' / f'{run_dir.name}_{stamp()}'))
        summ = run_training(args, subset, args.max_epochs, lr, args.seed, run_dir, val_rows=val, save_final=False,
                            label=f'select_lr{lr:g}')
        for rec in summ['epoch_records']:
            table.append({'lr': lr, 'epoch': rec['epoch'], 'mean_loss': rec['mean_loss'], 'val': rec['val']})
        write_json(out / 'selection_running.json', {**record, 'table': table})
    best = choose(table)
    record.update(status='selected', finished_utc=utc_now(), table=table,
                  chosen={'epochs': best['epoch'], 'lr': best['lr'], 'val': best['val']})
    write_json(out / 'selection.json', record)
    (out / 'selection_running.json').unlink()
    emit('selected', epochs=best['epoch'], lr=best['lr'], val=best['val'])
    return 0


# --------------------------------------------------------------------------- train
def cmd_train(args) -> int:
    out = Path(args.out).resolve()
    selection = read_json(args.selection)
    if selection.get('schema') != SELECTION_SCHEMA or selection.get('status') != 'selected':
        raise TrainError(f'{args.selection} není dokončený výběr nastavení')
    epochs, lr = int(selection['chosen']['epochs']), float(selection['chosen']['lr'])
    train = load_rows(args.train_dataset, args.train_session)
    refuse_test(train, 'trénink')
    sizes = [int(v) for v in args.sizes.split(',')]
    seeds = [int(v) for v in args.seeds.split(',')]
    available = len(layout_order([f'{r["session"]}/{r["layout_id"]}' for r in train], 0))
    for n in sizes:
        if n > available:
            raise TrainError(f'velikost {n} > počet rozmístění v trénovací sadě ({available})')
    out.mkdir(parents=True, exist_ok=True)
    plan = base_record(args, args.train_dataset, {'selection': file_record(args.selection), 'epochs': epochs,
                                                  'lr': lr, 'sizes': sizes, 'seeds': seeds})
    write_json(out / f'plan_{stamp()}.json', plan)
    for n in sizes:
        for seed in seeds:
            name = f'n{n}_s{seed}'
            run_dir = out / name
            if (run_dir / 'DONE').exists():
                emit('skip_done', run=name)
                continue
            if run_dir.exists():
                (out / 'old').mkdir(exist_ok=True)
                shutil.move(str(run_dir), str(out / 'old' / f'{name}_{stamp()}'))
            subset, layouts = subset_rows(train, n, seed)
            config = base_record(args, args.train_dataset, {'schema': TRAIN_SCHEMA, 'name': name, 'layouts': n,
                                                           'seed': seed, 'epochs': epochs, 'lr': lr,
                                                           'subset_layouts': layouts, 'train_rows': len(subset),
                                                           'selection': file_record(args.selection)})
            emit('run_start', run=name, rows=len(subset))
            summ = run_training(args, subset, epochs, lr, seed, run_dir, label=name)
            write_json(run_dir / 'config.json', config)
            (run_dir / 'DONE').write_text(utc_now() + '\n')
            emit('run_done', run=name, steps=summ['optimizer_steps'], training_s=summ['training_s'])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('select', 'train'):
        p = sub.add_parser(name)
        p.add_argument('--train-dataset', nargs='+', required=True)
        p.add_argument('--train-session', default='S1')
        p.add_argument('--out', required=True)
        p.add_argument('--allow-other-versions', action='store_true', help='jen testy kódu')
        qwen.add_model_args(p)
        if name == 'select':
            p.add_argument('--val-dataset', nargs='+', required=True)
            p.add_argument('--val-session', default='S2')
            p.add_argument('--layouts', type=int, default=SELECTION_LAYOUTS)
            p.add_argument('--seed', type=int, default=SELECTION_SEED)
            p.add_argument('--lrs', default=','.join(f'{v:g}' for v in DEFAULT_LRS))
            p.add_argument('--max-epochs', type=int, default=DEFAULT_MAX_EPOCHS)
        else:
            p.add_argument('--selection', required=True)
            p.add_argument('--sizes', default='10,20,40')
            p.add_argument('--seeds', default='61,62,63')
    args = ap.parse_args(argv)
    try:
        return cmd_select(args) if args.command == 'select' else cmd_train(args)
    except TrainError as exc:
        print(f'CHYBA: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
