"""Completion-only supervision for one image + one query (adapted from the training core of the
authors' synthetic experiment, without its data-freeze bindings).

The loss covers exactly the assistant answer and its end-of-turn token; the prompt, the image tokens,
padding and everything after the end-of-turn token get the label -100. Truncation is an error.
"""
from __future__ import annotations

from eval.parse import parse_point_answer
from train.common import TrainError, check_grid, image_path, load_padded_image, point_prompt


def single_ids(tensor):
    values = tensor.tolist() if hasattr(tensor, 'tolist') else tensor
    if not isinstance(values, list) or len(values) != 1 or not isinstance(values[0], list):
        raise TrainError('collator requires exactly one item per batch')
    return values[0]


def completion_labels(full_ids, prompt_ids, attention_mask, eos_ids, image_token_ids=()):
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise TrainError('full/prefix token identity mismatch: cannot safely mask completion')
    if len(attention_mask) != len(full_ids):
        raise TrainError('attention-mask length mismatch')
    start = len(prompt_ids)
    eos = set(eos_ids)
    ends = [i for i in range(start, len(full_ids)) if full_ids[i] in eos]
    if not ends or ends[0] == start:
        raise TrainError('missing answer or EOS')
    end = ends[0]
    image_tokens = set(image_token_ids)
    labels = [-100] * len(full_ids)
    for i in range(start, end + 1):
        if not attention_mask[i] or full_ids[i] in image_tokens:
            raise TrainError('padding/image token found in supervised answer')
        labels[i] = full_ids[i]
    return labels, {'prompt_tokens': start, 'answer_tokens': end - start, 'supervised_tokens': end - start + 1,
                    'total_tokens': len(full_ids),
                    'prompt_and_tail_fully_masked': all(v == -100 for v in labels[:start] + labels[end + 1:])}


def chat_messages(prompt: str, system_prompt: str | None = None) -> list[dict]:
    messages = [{'role': 'system', 'content': system_prompt}] if system_prompt else []
    messages.append({'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]})
    return messages


class CompletionCollator:
    """Point task: user text = row['query'], target = row['answer'] (validated strictly), no system prompt."""

    def __init__(self, processor, max_length: int, image_token_ids=(), label_factory=None, image_loader=None):
        self.processor = processor
        self.max_length = int(max_length)
        self.image_token_ids = tuple(image_token_ids)
        self.label_factory = label_factory
        self.image_loader = image_loader or (lambda row: load_padded_image(image_path(row)))
        self.audits: list[dict] = []

    def __call__(self, rows):
        if len(rows) != 1:
            raise TrainError('microbatch must equal one')
        row = rows[0]
        answer = row['answer']
        if not parse_point_answer(answer, 'strict').ok:
            raise TrainError(f'{row.get("sample_id")}: neplatná cílová odpověď {answer!r}')
        image, info = self.image_loader(row)
        messages = chat_messages(point_prompt(row))
        prefix = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        full = self.processor.apply_chat_template(messages + [{'role': 'assistant', 'content': answer}],
                                                  tokenize=False, add_generation_prompt=False)
        prefix_encoded = self.processor(text=[prefix], images=[image], return_tensors='pt', padding=False)
        encoded = self.processor(text=[full], images=[image], return_tensors='pt', padding=False)
        prefix_grid, full_grid = prefix_encoded['image_grid_thw'], encoded['image_grid_thw']
        prefix_grid = prefix_grid.tolist() if hasattr(prefix_grid, 'tolist') else prefix_grid
        full_grid = full_grid.tolist() if hasattr(full_grid, 'tolist') else full_grid
        if prefix_grid != full_grid:
            raise TrainError('full/prefix image-grid mismatch')
        check_grid(full_grid, info['padded'])
        full_ids, prefix_ids = single_ids(encoded['input_ids']), single_ids(prefix_encoded['input_ids'])
        if len(full_ids) > self.max_length:
            raise TrainError(f'sequence has {len(full_ids)} tokens > {self.max_length}; truncation forbidden')
        eos = self.processor.tokenizer.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        labels, audit = completion_labels(full_ids, prefix_ids, single_ids(encoded['attention_mask']), eos,
                                          self.image_token_ids)
        if self.label_factory:
            encoded['labels'] = self.label_factory([labels])
        else:
            import torch
            encoded['labels'] = torch.tensor([labels], dtype=torch.long)
        audit.update(sample_id=row.get('sample_id'), image_grid_thw=full_grid, padded=info['padded'])
        self.audits.append(audit)
        return encoded
