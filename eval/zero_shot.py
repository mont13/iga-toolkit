#!/usr/bin/env python3
"""Zero-shot detector (no training) as the reference method of plan section 4.6, item 1.

Detector: OWLv2 (default google/owlv2-base-patch16-ensemble) or Grounding DINO
(IDEA-Research/grounding-dino-tiny) from Hugging Face transformers. torch/transformers are
imported only when a real model is used.

predict
    For every image of the dataset the detector runs ONCE with all object names of that image
    as text queries (the text is row['object_name'], unchanged). For each row the best box of
    its text is taken: score >= threshold -> {"present": true, "point_px": centre of the box},
    otherwise {"present": false}. Output rows:
        {"sample_id", "method", "raw_text", "latency_s", "score", "box_xyxy", "threshold", ...}
    raw_text is JSON in the model format {"object_id", "present", "point_px"}.
    latency_s = wall time of one detector pass for the image (pre-processing + forward pass +
    post-processing, without reading the file), i.e. the same value for all queries of one image.
    One untimed warm-up pass on the first image precedes the timing (--warmup).
    Coordinates (point_px, box_xyxy) are pixels of the original image in the OpenCV convention
    (pixel centres at integers): the Hugging Face boxes are continuous (image spans 0..W), so
    0.5 px is subtracted.

select-threshold
    Chooses the score threshold on the VALIDATION session (S2) only: the threshold from the grid
    with the highest presence accuracy (ties -> lower threshold). Refuses rows of session S3.

Examples (toolkit root):
    python eval/zero_shot.py select-threshold --dataset data/S2/dataset.jsonl --out results/owlv2_threshold.json
    python eval/zero_shot.py predict --dataset data/S3/dataset.jsonl --threshold-file results/owlv2_threshold.json \
        --out results/S3_owlv2.jsonl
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
from collections import OrderedDict
from pathlib import Path

from common.util import read_json, read_jsonl, sha256_file, utc_now, write_json, write_jsonl
from eval.metrics import EvalError, load_dataset

MODELS = {
    'owlv2': 'google/owlv2-base-patch16-ensemble',
    'grounding-dino': 'IDEA-Research/grounding-dino-tiny',
}
DEFAULT_GRID = [round(0.01 * i, 2) for i in range(1, 61)]
PIXEL_SHIFT = 0.5   # continuous (0..W) -> OpenCV pixel-centre convention


class Detector:
    """Interface: detect(image_rgb PIL.Image, texts) -> per text a list of (score, [x0,y0,x1,y1]).

    Boxes in continuous image coordinates (left image edge = 0, right edge = width)."""
    name = 'detector'
    model_id = None
    device = 'cpu'

    def detect(self, image, texts):  # pragma: no cover - interface
        raise NotImplementedError


class Owlv2Detector(Detector):
    name = 'owlv2'

    def __init__(self, model_id: str | None = None, device: str = 'cpu'):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.model_id = model_id or MODELS['owlv2']
        self.device = device
        self.processor = Owlv2Processor.from_pretrained(self.model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(self.model_id).to(device).eval()

    def detect(self, image, texts):
        torch = self.torch
        width, height = image.size
        inputs = self.processor(text=[list(texts)], images=image, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square (bottom/right) before resizing, so boxes are relative to
        # the padded square: scale with the square size to get original-image pixels.
        side = max(width, height)
        target = torch.tensor([[side, side]])
        post = getattr(self.processor, 'post_process_grounded_object_detection', None)
        result = None
        if post is not None:
            try:
                result = post(outputs=outputs, target_sizes=target, threshold=0.0, text_labels=[list(texts)])[0]
            except TypeError:
                result = None
        if result is None:
            result = self.processor.post_process_object_detection(outputs=outputs, target_sizes=target,
                                                                  threshold=0.0)[0]
        per_text = [[] for _ in texts]
        for score, label, box in zip(result['scores'].tolist(), result['labels'].tolist(), result['boxes'].tolist()):
            if isinstance(label, int) and 0 <= label < len(texts):
                per_text[label].append((float(score), [float(v) for v in box]))
        return per_text


class GroundingDinoDetector(Detector):
    name = 'grounding-dino'

    def __init__(self, model_id: str | None = None, device: str = 'cpu'):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.torch = torch
        self.model_id = model_id or MODELS['grounding-dino']
        self.device = device
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(device).eval()

    @staticmethod
    def _match(phrase: str, texts) -> int | None:
        phrase = (phrase or '').strip().lower()
        lowered = [t.lower() for t in texts]
        if phrase in lowered:
            return lowered.index(phrase)
        words = set(phrase.split())
        overlap = [len(words & set(t.split())) for t in lowered]
        best = max(overlap) if overlap else 0
        return overlap.index(best) if best > 0 else None

    def detect(self, image, texts):
        torch = self.torch
        width, height = image.size
        prompt = '. '.join(t.lower() for t in texts) + '.'
        inputs = self.processor(images=image, text=prompt, return_tensors='pt').to(self.device)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        target = [(height, width)]
        post = self.processor.post_process_grounded_object_detection
        try:
            result = post(outputs, inputs.input_ids, threshold=0.05, text_threshold=0.05, target_sizes=target)[0]
        except TypeError:
            result = post(outputs, inputs.input_ids, box_threshold=0.05, text_threshold=0.05, target_sizes=target)[0]
        labels = result.get('text_labels', result.get('labels'))
        per_text = [[] for _ in texts]
        for score, label, box in zip(result['scores'].tolist(), labels, result['boxes'].tolist()):
            index = self._match(label if isinstance(label, str) else '', texts)
            if index is not None:
                per_text[index].append((float(score), [float(v) for v in box]))
        return per_text


def make_detector(model: str, model_id: str | None = None, device: str = 'cpu') -> Detector:
    if model == 'owlv2':
        return Owlv2Detector(model_id, device)
    if model == 'grounding-dino':
        return GroundingDinoDetector(model_id, device)
    raise EvalError(f'neznámý detektor {model!r} (owlv2 | grounding-dino)')


def _image_path(row: dict) -> Path:
    path = Path(row['image'])
    if not path.is_absolute():
        path = Path(row['_dataset_dir']) / path
    return path


def _group_by_image(rows):
    groups: 'OrderedDict[Path, list[dict]]' = OrderedDict()
    for row in rows:
        groups.setdefault(_image_path(row), []).append(row)
    return groups


def detect_rows(rows: list[dict], detector: Detector, load_image=None, warmup: int = 1) -> list[dict]:
    """Run the detector once per image; return per row {'row', 'score', 'box', 'latency_s'}.

    `warmup` untimed passes on the first image precede the timed loop (same rule as for the
    language models: separate process, warm-up, then timing)."""
    if load_image is None:
        from PIL import Image

        def load_image(path):
            with Image.open(path) as im:
                return im.convert('RGB')
    out = []
    groups = _group_by_image(rows)
    if groups and warmup > 0:
        first_path, first_group = next(iter(groups.items()))
        first_image = load_image(first_path)
        first_texts = list(OrderedDict.fromkeys(r['object_name'] for r in first_group))
        for _ in range(warmup):
            detector.detect(first_image, first_texts)
    for path, group in groups.items():
        image = load_image(path)
        texts = list(OrderedDict.fromkeys(r['object_name'] for r in group))
        start = time.perf_counter()
        per_text = detector.detect(image, texts)
        latency = time.perf_counter() - start
        for row in group:
            candidates = per_text[texts.index(row['object_name'])]
            best = max(candidates, key=lambda c: c[0]) if candidates else None
            out.append({'row': row, 'score': best[0] if best else None, 'box': best[1] if best else None,
                        'latency_s': latency})
    return out


def answer_for(row: dict, score, box, threshold: float) -> dict:
    """Model-format answer for one row, OpenCV pixel convention."""
    if score is not None and box is not None and score >= threshold:
        u = (box[0] + box[2]) / 2.0 - PIXEL_SHIFT
        v = (box[1] + box[3]) / 2.0 - PIXEL_SHIFT
        return {'object_id': row['object_id'], 'present': True, 'point_px': [round(u, 2), round(v, 2)]}
    return {'object_id': row['object_id'], 'present': False}


def predict_rows(rows: list[dict], detector: Detector, threshold: float, method: str, load_image=None,
                 warmup: int = 1) -> list[dict]:
    out = []
    for item in detect_rows(rows, detector, load_image, warmup):
        row, score, box = item['row'], item['score'], item['box']
        answer = answer_for(row, score, box, threshold)
        out.append({
            'sample_id': row['sample_id'], 'source_sample_id': row.get('source_sample_id'), 'method': method,
            'raw_text': json.dumps(answer, separators=(',', ':')),
            'latency_s': item['latency_s'], 'score': score,
            'box_xyxy': [round(v - PIXEL_SHIFT, 2) for v in box] if box is not None else None,
            'threshold': threshold, 'model': detector.name, 'model_id': detector.model_id,
            'device': detector.device, 'text_query': row['object_name'],
        })
    return out


def select_threshold(scores_and_truth: list[tuple[float | None, bool]], grid=DEFAULT_GRID) -> dict:
    """Threshold with the highest presence accuracy on validation rows; ties -> the lower threshold."""
    if not scores_and_truth:
        raise EvalError('žádné validační řádky pro výběr prahu')
    table = []
    for threshold in sorted(grid):
        correct = sum(((score is not None and score >= threshold) == truth) for score, truth in scores_and_truth)
        table.append({'threshold': threshold, 'presence_accuracy': correct / len(scores_and_truth)})
    best = max(table, key=lambda r: (r['presence_accuracy'], -r['threshold']))
    return {'threshold': best['threshold'], 'presence_accuracy': best['presence_accuracy'], 'grid': table,
            'rule': 'max presence accuracy on validation rows, ties -> lower threshold'}


def _refuse_existing(path: Path):
    if path.exists():
        raise EvalError(f'výstup už existuje: {path}; zvol nový soubor')


def _refuse_test_session(rows):
    sessions = sorted({str(r.get('session')) for r in rows})
    if any(s.upper().startswith('S3') for s in sessions):
        raise EvalError(f'práh se nesmí vybírat na testu S3 (relace v datasetu: {sessions})')


def cmd_predict(args) -> int:
    out = Path(args.out).expanduser().resolve()
    _refuse_existing(out)
    if (args.threshold is None) == (args.threshold_file is None):
        raise EvalError('zadej právě jedno z --threshold nebo --threshold-file')
    threshold = float(args.threshold) if args.threshold is not None else float(read_json(args.threshold_file)['threshold'])
    rows = load_dataset(args.dataset, args.session)
    if not rows:
        raise EvalError('dataset je po filtru prázdný')
    detector = make_detector(args.model, args.model_id, args.device)
    method = args.method or f'zero_shot_{args.model}'
    predictions = predict_rows(rows, detector, threshold, method)
    write_jsonl(out, predictions)
    latencies = sorted({p['latency_s'] for p in predictions})
    print(f'Hotovo: {len(predictions)} odpovědí metody {method} (práh {threshold}) -> {out}')
    print(f'  snímků {len(latencies)}, doba průchodu medián {latencies[len(latencies) // 2]:.2f} s')
    return 0


def cmd_select_threshold(args) -> int:
    out = Path(args.out).expanduser().resolve()
    _refuse_existing(out)
    rows = load_dataset(args.dataset, args.session)
    _refuse_test_session(rows)
    grid = [float(v) for v in args.grid.split(',')] if args.grid else DEFAULT_GRID
    if args.scores:
        by_id = {}
        for p in read_jsonl(args.scores):
            by_id[p['sample_id']] = p.get('score')
        pairs = [(by_id.get(r['sample_id']), bool(r['present'])) for r in rows]
        source = {'scores_file': str(Path(args.scores).resolve()), 'scores_sha256': sha256_file(args.scores)}
        model_id = None
    else:
        detector = make_detector(args.model, args.model_id, args.device)
        pairs = [(item['score'], bool(item['row']['present'])) for item in detect_rows(rows, detector)]
        source = {'model': detector.name}
        model_id = detector.model_id
    result = select_threshold(pairs, grid)
    result.update({'created_utc': utc_now(), 'model': args.model, 'model_id': model_id or args.model_id,
                   'datasets': [{'path': str(Path(p).resolve()), 'sha256': sha256_file(p)} for p in args.dataset],
                   'sessions': sorted({str(r.get('session')) for r in rows}), 'n_rows': len(rows), **source})
    write_json(out, result)
    print(f'Vybraný práh {result["threshold"]} (přesnost přítomnosti {100 * result["presence_accuracy"]:.1f} %) -> {out}')
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('predict', 'select-threshold'):
        p = sub.add_parser(name)
        p.add_argument('--dataset', nargs='+', action='extend', required=True)
        p.add_argument('--session', default=None)
        p.add_argument('--out', required=True)
        p.add_argument('--model', default='owlv2', choices=sorted(MODELS))
        p.add_argument('--model-id', default=None)
        p.add_argument('--device', default='cpu')
        if name == 'predict':
            p.add_argument('--threshold', type=float, default=None)
            p.add_argument('--threshold-file', default=None)
            p.add_argument('--method', default=None)
        else:
            p.add_argument('--grid', default=None, help='čárkami oddělené prahy')
            p.add_argument('--scores', default=None, help='predikce z predict --threshold 0 (pole score)')
    args = parser.parse_args(argv)
    try:
        return cmd_predict(args) if args.command == 'predict' else cmd_select_threshold(args)
    except (EvalError, OSError, ValueError, KeyError) as exc:
        print(f'CHYBA: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
