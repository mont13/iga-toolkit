#!/usr/bin/env python3
"""Smoke test of the whole train/pipeline.py path on CPU with a TINY RANDOM Qwen2.5-VL (code test only,
the numbers mean nothing). Uses the real processor (tokenizer, chat template, image processor) of
Qwen/Qwen2.5-VL-3B-Instruct at the pinned revision and the real OWLv2; both are downloaded into --hf-home.

  python tests/train_smoke.py --data <folder with S1_*, S2_*, S3_*> --run <new folder> --hf-home <cache>
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build_tiny_model(out: Path) -> None:
    from transformers import AutoConfig, Qwen2_5_VLForConditionalGeneration

    from train.common import MODEL_ID, MODEL_REVISION
    import torch
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    text = getattr(cfg, 'text_config', cfg)
    for c in {id(cfg): cfg, id(text): text}.values():
        c.hidden_size, c.intermediate_size = 64, 128
        c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads = 2, 4, 2
        c.max_window_layers = 2
        c.layer_types = ['full_attention'] * 2
        c.rope_scaling = {'type': 'mrope', 'rope_type': 'default', 'mrope_section': [2, 3, 3]}
    vision = cfg.vision_config
    vision.depth, vision.hidden_size, vision.intermediate_size, vision.num_heads = 2, 32, 64, 2
    vision.out_hidden_size = 64
    vision.fullatt_block_indexes = [1]
    model = Qwen2_5_VLForConditionalGeneration(cfg)
    model.save_pretrained(out)
    print(f'tiny model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters -> {out}')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--hf-home', required=True)
    args = ap.parse_args()
    os.environ['HF_HOME'] = str(Path(args.hf_home).resolve())
    run = Path(args.run).resolve()
    tiny = run.parent / (run.name + '_tiny_model')
    if not tiny.exists():
        build_tiny_model(tiny)
    from train.common import MODEL_ID
    cmd = [sys.executable, str(ROOT / 'train' / 'pipeline.py'), '--data', args.data, '--run', str(run),
           '--model', str(tiny), '--processor', MODEL_ID, '--device', 'cpu', '--hf-home', args.hf_home,
           '--allow-download', '--sizes', '2,4', '--seeds', '61,62', '--selection-layouts', '2',
           '--lrs', '1e-3,2e-3', '--max-epochs', '2', '--latency-n', '5', '--latency-warmup', '1']
    print('$ ' + ' '.join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == '__main__':
    sys.exit(main())
