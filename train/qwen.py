"""Loading Qwen2.5-VL (+ LoRA adapter) and answering one dataset row. torch/transformers/peft are
imported lazily, so the rest of the toolkit works without them.

Model source: --model (default Qwen/Qwen2.5-VL-3B-Instruct at the pinned revision, from the local Hugging
Face cache only; download it once during setup) or a local directory (tests use a tiny random model).
"""
from __future__ import annotations

import contextlib
import importlib.metadata
import time
from pathlib import Path

from train.common import (GENERATION, MAX_PIXELS, MIN_PIXELS, MODEL_ID, MODEL_REVISION, PINNED, TrainError,
                          check_grid, image_path, load_padded_image)
from train.core import chat_messages


def stack(require_pinned: bool = True):
    import peft
    import torch
    import transformers
    if require_pinned:
        for name, version in PINNED.items():
            have = importlib.metadata.version(name)
            if have != version:
                raise TrainError(f'{name} {have} != {version} (stejné verze jako syntetický experiment; '
                                 'nainstaluj train/requirements-train.txt)')
    return torch, transformers, peft


def add_model_args(ap) -> None:
    ap.add_argument('--model', default=MODEL_ID, help='Hugging Face id nebo lokální adresář modelu')
    ap.add_argument('--revision', default=MODEL_REVISION, help='revize modelu (u lokálního adresáře se ignoruje)')
    ap.add_argument('--processor', default=None, help='procesor (výchozí = --model)')
    ap.add_argument('--processor-revision', default=None, help='revize procesoru (výchozí = --revision)')
    ap.add_argument('--device', default='cuda', help='cuda | cpu (cpu jen pro testy kódu)')
    ap.add_argument('--allow-download', action='store_true', help='povolit stahování (jinak jen lokální cache)')


def _rev(source: str, revision: str | None):
    return None if Path(source).is_dir() else revision


def model_info(args) -> dict:
    return {'model': args.model, 'revision': _rev(args.model, args.revision),
            'processor': args.processor or args.model,
            'processor_revision': _rev(args.processor or args.model, args.processor_revision or args.revision),
            'device': args.device}


def load_processor(args, transformers):
    source = args.processor or args.model
    return transformers.AutoProcessor.from_pretrained(
        source, revision=_rev(source, args.processor_revision or args.revision), min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS, use_fast=False, local_files_only=not args.allow_download)


def load_model(args, torch, transformers):
    dtype = torch.bfloat16 if args.device.startswith('cuda') else torch.float32
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():
            raise TrainError('CUDA není k dispozici')
        if not torch.cuda.is_bf16_supported():
            raise TrainError('GPU neumí BF16')
    model = transformers.Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, revision=_rev(args.model, args.revision), dtype=dtype, attn_implementation='sdpa',
        local_files_only=not args.allow_download).to(args.device)
    model.requires_grad_(False)
    model.eval()
    return model


def load(args, adapter: str | None = None, require_pinned: bool = True):
    """(model, processor, torch, peft, loading_s) - model in eval mode, adapter attached if given."""
    torch, transformers, peft = stack(require_pinned)
    started = time.perf_counter()
    processor = load_processor(args, transformers)
    model = load_model(args, torch, transformers)
    if adapter:
        model = peft.PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model.eval()
    sync(torch, args.device)
    return model, processor, torch, peft, time.perf_counter() - started


def sync(torch, device: str) -> None:
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()


def autocast(torch, device: str):
    if str(device).startswith('cuda'):
        return torch.autocast('cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def move(batch, device: str) -> dict:
    return {key: value.to(device) for key, value in batch.items()}


def answer(model, processor, torch, row: dict, prompt: str, system_prompt: str | None, device: str,
           max_new_tokens: int = GENERATION['max_new_tokens']) -> dict:
    """Stored image -> answer text. latency_s covers reading the image file to the decoded text."""
    started = time.perf_counter()
    image, info = load_padded_image(image_path(row))
    messages = chat_messages(prompt, system_prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors='pt', padding=False)
    check_grid(inputs['image_grid_thw'], info['padded'])
    prompt_tokens = int(inputs['input_ids'].shape[1])
    inputs = move(inputs, device)
    sync(torch, device)
    generation_started = time.perf_counter()
    with torch.inference_mode(), autocast(torch, device):
        output = model.generate(**inputs, do_sample=GENERATION['do_sample'], num_beams=GENERATION['num_beams'],
                                max_new_tokens=max_new_tokens, use_cache=True)
    sync(torch, device)
    generation_s = time.perf_counter() - generation_started
    new = output[:, prompt_tokens:]
    raw = processor.batch_decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    return {'raw_text': raw, 'latency_s': time.perf_counter() - started, 'generation_s': generation_s,
            'generated_tokens': int(new.shape[1]), 'prompt_tokens': prompt_tokens, 'padded_size': info['padded']}


def gpu_info(torch, device: str) -> dict:
    if not str(device).startswith('cuda'):
        return {'device': device}
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {'device': device, 'name': props.name, 'total_bytes': props.total_memory, 'free_bytes_at_start': free,
            'cuda': torch.version.cuda}
