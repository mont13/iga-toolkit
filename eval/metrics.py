"""Row-wise evaluation of model answers against dataset.jsonl, summary and layout bootstrap.

Definitions (fixed before any real data; see docs/PROTOKOL.md):
  * Denominator: every dataset row of the evaluated session (present and absent objects).
    A missing prediction counts as an invalid answer.
  * validity_strict / validity_lenient: share of rows whose raw text parses in that reading.
  * Downstream metrics are computed separately for each reading ('strict' is primary):
      correct_object     valid answer whose object_id equals the queried object_id (all rows);
      presence_accuracy  valid answer whose present flag equals ground truth (invalid = wrong);
      false_accept_rate  absent rows with a valid answer present=true / absent rows;
      false_reject_rate  present rows with a valid answer present=false / present rows.
  * Position error (mm): horizontal xy distance between the predicted centre and gt_robot_xyz_m.
    For point_px answers the pixel is back-projected with the session calibration onto the
    row's center_plane (table plane shifted to the object's centre height, heights from the
    configuration). Defined only for present rows with a valid answer, correct object and
    present=true. For target_xyz_m answers the predicted xy is used directly.
  * success_at_T: present rows with error <= T mm / all present rows (T = 5, 10, 20; 10 primary).
  * median / p90 error over rows where the error is defined (numpy linear percentile).
  * Latency: median and p95 of latency_s over rows with a numeric latency.
  * 95 % percentile bootstrap intervals by layouts (cluster = (session, layout_id)),
    B = 2000, seed 0.
"""
from __future__ import annotations

import math
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Callable

import numpy as np

from common.util import read_jsonl
from eval.parse import MODES, detect_kind, parse_answer
from geometry.planes import Plane

THRESHOLDS_MM = (5.0, 10.0, 20.0)
PRIMARY_THRESHOLD_MM = 10.0
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
CI_LEVEL = 0.95
CI_METRICS = ('validity_strict', 'correct_object', 'presence_accuracy',
              'success_at_5', 'success_at_10', 'success_at_20', 'median_error_mm')
KINDS = ('auto', 'point_px', 'target_xyz_m')


class EvalError(ValueError):
    pass


def success_key(threshold_mm: float) -> str:
    return f'success_at_{int(threshold_mm)}'


# --------------------------------------------------------------------------- loading
def load_dataset(paths, session: str | None = None) -> list[dict]:
    """Rows of one or more dataset.jsonl files (optionally only one session).

    Each row gets '_dataset_dir' / '_dataset_file' so relative paths (image, calibration_file)
    can be resolved against the directory of its dataset.jsonl.
    """
    rows, seen = [], set()
    for path in paths:
        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise EvalError(f'dataset neexistuje: {path}')
        for row in read_jsonl(path):
            if session is not None and row.get('session') != session:
                continue
            sid = row.get('sample_id')
            if not isinstance(sid, str) or not sid:
                raise EvalError(f'{path}: řádek bez sample_id')
            if sid in seen:
                raise EvalError(f'duplicitní sample_id v datasetu: {sid}')
            if type(row.get('present')) is not bool:
                raise EvalError(f'{sid}: present musí být true/false')
            seen.add(sid)
            row = dict(row)
            row['_dataset_dir'] = str(path.parent)
            row['_dataset_file'] = str(path)
            rows.append(row)
    return rows


def load_predictions(paths) -> 'OrderedDict[str, dict[str, dict]]':
    """method -> sample_id -> prediction row; duplicates are an error."""
    out: 'OrderedDict[str, dict[str, dict]]' = OrderedDict()
    for path in paths:
        path = Path(path).expanduser().resolve()
        if not path.exists():
            raise EvalError(f'soubor s predikcemi neexistuje: {path}')
        for row in read_jsonl(path):
            method, sid = row.get('method'), row.get('sample_id')
            if not isinstance(method, str) or not method:
                raise EvalError(f'{path}: predikce bez pole method')
            if not isinstance(sid, str) or not sid:
                raise EvalError(f'{path}: predikce bez sample_id')
            bucket = out.setdefault(method, {})
            if sid in bucket:
                raise EvalError(f'duplicitní predikce {method} / {sid}')
            row = dict(row)
            row['_predictions_file'] = str(path)
            bucket[sid] = row
    return out


class CameraCache:
    """Loads (once) the calibration referenced by a dataset row."""

    def __init__(self):
        self._cache: dict[Path, object] = {}

    def path_for(self, row: dict) -> Path:
        rel = row.get('calibration_file')
        if not rel:
            raise EvalError(f'{row.get("sample_id")}: chybí calibration_file')
        path = Path(rel)
        if not path.is_absolute():
            path = Path(row.get('_dataset_dir', '.')) / path
        return path.resolve()

    def __call__(self, row: dict):
        path = self.path_for(row)
        if path not in self._cache:
            from geometry.camera import load_calibration   # lazy: needs OpenCV
            if not path.exists():
                raise EvalError(f'kalibrace neexistuje: {path}')
            self._cache[path] = load_calibration(path)[0]
        return self._cache[path]


def resolve_kind(predictions: dict[str, dict], kind: str = 'auto') -> str:
    if kind not in KINDS:
        raise EvalError(f'neznámý druh odpovědi {kind!r}')
    if kind != 'auto':
        return kind
    counts = Counter(detect_kind(p.get('raw_text')) for p in predictions.values())
    return 'target_xyz_m' if counts['target_xyz_m'] > counts['point_px'] else 'point_px'


def _finite(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


# --------------------------------------------------------------------------- per row
def evaluate_row(row: dict, prediction: dict | None, kind: str, reading: str,
                 camera_for: Callable[[dict], object] | None) -> dict:
    if reading not in MODES:
        raise EvalError(f'neznámé čtení {reading!r}')
    gt_present = bool(row['present'])
    raw = prediction.get('raw_text') if prediction else None
    strict = parse_answer(raw, kind, 'strict')
    lenient = parse_answer(raw, kind, 'lenient')
    used = strict if reading == 'strict' else lenient
    obj = used.obj if used.ok else None
    pred_present = obj['present'] if obj else None
    pred_object = obj['object_id'] if obj else None
    correct_object = bool(obj is not None and pred_object == row['object_id'])
    presence_correct = bool(obj is not None and pred_present == gt_present)
    false_accept = bool(obj is not None and not gt_present and pred_present)
    false_reject = bool(obj is not None and gt_present and not pred_present)

    pred_xyz, error_mm, error_note = None, None, None
    if gt_present and obj is not None and correct_object and pred_present:
        gt = row.get('gt_robot_xyz_m')
        if kind == 'point_px':
            if camera_for is None:
                raise EvalError('pro point_px je potřeba kalibrace kamery')
            camera = camera_for(row)
            if not row.get('center_plane'):
                raise EvalError(f'{row["sample_id"]}: chybí center_plane')
            plane = Plane.from_dict(row['center_plane'])
            xyz = camera.pixel_to_plane(np.array([obj['point_px']], dtype=float), plane)[0]
            if np.all(np.isfinite(xyz)):
                pred_xyz = [float(v) for v in xyz]
            else:
                error_note = 'ray does not hit the centre plane'
        else:
            pred_xyz = list(obj['target_xyz_m'])
        if pred_xyz is not None:
            if gt is None or len(gt) < 2:
                error_note = 'missing gt_robot_xyz_m'
            else:
                error_mm = math.hypot(pred_xyz[0] - gt[0], pred_xyz[1] - gt[1]) * 1000.0
    latency = prediction.get('latency_s') if prediction else None
    out = {
        'sample_id': row['sample_id'], 'session': row.get('session'), 'layout_id': row.get('layout_id'),
        'object_id': row['object_id'], 'condition': row.get('condition'), 'gt_present': gt_present,
        'kind': kind, 'reading': reading, 'has_prediction': prediction is not None,
        'valid_strict': strict.ok, 'valid_lenient': lenient.ok, 'valid': used.ok,
        'parse_reason': used.reason, 'pred_object_id': pred_object, 'pred_present': pred_present,
        'pred_point_px': obj.get('point_px') if obj else None, 'pred_xyz_m': pred_xyz,
        'correct_object': correct_object, 'presence_correct': presence_correct,
        'false_accept': false_accept, 'false_reject': false_reject,
        'error_mm': error_mm, 'error_note': error_note,
        'latency_s': float(latency) if _finite(latency) else None,
    }
    for threshold in THRESHOLDS_MM:
        out[success_key(threshold)] = bool(gt_present and error_mm is not None and error_mm <= threshold)
    return out


# --------------------------------------------------------------------------- summary
def _frac(num: float, den: float):
    return float(num) / float(den) if den else None


def _pct(values, q):
    return float(np.percentile(np.asarray(values, float), q)) if len(values) else None


def summarize(rows_eval: list[dict]) -> dict:
    n = len(rows_eval)
    present = [r for r in rows_eval if r['gt_present']]
    absent = [r for r in rows_eval if not r['gt_present']]
    errors = [r['error_mm'] for r in rows_eval if r['error_mm'] is not None]
    latencies = [r['latency_s'] for r in rows_eval if r['latency_s'] is not None]
    out = {
        'n_rows': n, 'n_present': len(present), 'n_absent': len(absent),
        'n_layouts': len({(r['session'], r['layout_id']) for r in rows_eval}),
        'n_predictions': sum(r['has_prediction'] for r in rows_eval),
        'validity_strict': _frac(sum(r['valid_strict'] for r in rows_eval), n),
        'validity_lenient': _frac(sum(r['valid_lenient'] for r in rows_eval), n),
        'valid_in_reading': _frac(sum(r['valid'] for r in rows_eval), n),
        'correct_object': _frac(sum(r['correct_object'] for r in rows_eval), n),
        'presence_accuracy': _frac(sum(r['presence_correct'] for r in rows_eval), n),
        'false_accept_rate': _frac(sum(r['false_accept'] for r in absent), len(absent)),
        'false_reject_rate': _frac(sum(r['false_reject'] for r in present), len(present)),
        'n_error': len(errors),
        'median_error_mm': float(np.median(errors)) if errors else None,
        'p90_error_mm': _pct(errors, 90),
        'n_latency': len(latencies),
        'latency_median_s': float(np.median(latencies)) if latencies else None,
        'latency_p95_s': _pct(latencies, 95),
    }
    for threshold in THRESHOLDS_MM:
        key = success_key(threshold)
        out[key] = _frac(sum(r[key] for r in present), len(present))
    return out


def bootstrap_ci(rows_eval: list[dict], B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED,
                 level: float = CI_LEVEL) -> dict:
    """Percentile bootstrap over layouts (clusters (session, layout_id)), B draws, fixed seed."""
    if not rows_eval:
        return {'ci95': {m: None for m in CI_METRICS}, 'B': B, 'seed': seed, 'n_clusters': 0}
    clusters = sorted({(str(r['session']), str(r['layout_id'])) for r in rows_eval})
    index = {c: i for i, c in enumerate(clusters)}
    k = len(clusters)
    cid = np.array([index[(str(r['session']), str(r['layout_id']))] for r in rows_eval])
    ones = np.ones(len(rows_eval))
    present = np.array([1.0 if r['gt_present'] else 0.0 for r in rows_eval])

    def flag(key):
        return np.array([1.0 if r[key] else 0.0 for r in rows_eval])

    ratios = {
        'validity_strict': (flag('valid_strict'), ones),
        'correct_object': (flag('correct_object'), ones),
        'presence_accuracy': (flag('presence_correct'), ones),
    }
    for threshold in THRESHOLDS_MM:
        key = success_key(threshold)
        ratios[key] = (flag(key) * present, present)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    counts = np.zeros((B, k))
    np.add.at(counts, (np.repeat(np.arange(B), k), draws.ravel()), 1.0)
    lo_q, hi_q = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    ci = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for name, (num, den) in ratios.items():
            per_num = np.bincount(cid, weights=num, minlength=k)
            per_den = np.bincount(cid, weights=den, minlength=k)
            values = (counts @ per_num) / (counts @ per_den)
            values = values[np.isfinite(values)]
            ci[name] = [float(np.percentile(values, lo_q)), float(np.percentile(values, hi_q))] if len(values) else None
    err_rows = [(cid[i], r['error_mm']) for i, r in enumerate(rows_eval) if r['error_mm'] is not None]
    if err_rows:
        err_cid = np.array([c for c, _ in err_rows])
        err_val = np.array([e for _, e in err_rows])
        medians = []
        for b in range(B):
            weights = counts[b, err_cid].astype(int)
            sample = np.repeat(err_val, weights)
            if len(sample):
                medians.append(np.median(sample))
        ci['median_error_mm'] = ([float(np.percentile(medians, lo_q)), float(np.percentile(medians, hi_q))]
                                 if medians else None)
    else:
        ci['median_error_mm'] = None
    return {'ci95': {m: ci.get(m) for m in CI_METRICS}, 'B': B, 'seed': seed, 'level': level,
            'unit': 'layout (session, layout_id)', 'n_clusters': k}


def evaluate_method(dataset_rows: list[dict], predictions: dict[str, dict], kind: str = 'auto',
                    camera_for: Callable[[dict], object] | None = None,
                    B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> dict:
    """Evaluate one method in both readings. Returns {'kind', 'readings': {reading: {...}}, 'rows': {...}}."""
    kind = resolve_kind(predictions, kind)
    if camera_for is None and kind == 'point_px':
        camera_for = CameraCache()
    known = {r['sample_id'] for r in dataset_rows}
    result = {'kind': kind, 'extra_predictions': sum(1 for sid in predictions if sid not in known),
              'readings': {}, 'rows': {}}
    for reading in MODES:
        rows_eval = [evaluate_row(r, predictions.get(r['sample_id']), kind, reading, camera_for)
                     for r in dataset_rows]
        summary = summarize(rows_eval)
        summary.update(bootstrap_ci(rows_eval, B=B, seed=seed))
        result['readings'][reading] = summary
        result['rows'][reading] = rows_eval
    return result


def evaluate_all(dataset_rows: list[dict], predictions_by_method: dict[str, dict[str, dict]],
                 kind: str = 'auto', B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> dict:
    cameras = CameraCache()
    return OrderedDict((method, evaluate_method(dataset_rows, preds, kind, cameras, B, seed))
                       for method, preds in predictions_by_method.items())
