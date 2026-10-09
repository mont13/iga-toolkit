"""Shared definitions for fine-tuning and inference of Qwen2.5-VL on dataset.jsonl (plan 4.5/4.6, task A6).

Fixed before any real data (do not change after S3 is opened):
  * model Qwen/Qwen2.5-VL-3B-Instruct, revision 66285546d2b821cf421d4f5eb2576359d3770cd3 (as in the
    synthetic experiment of 4 Oct 2026), BF16, no quantisation;
  * LoRA rank 16, alpha 32, dropout 0.05 on the q/k/v/o projections of the language model only;
    AdamW (weight decay 0, betas 0.9/0.999), constant learning rate, gradient clipping 1.0,
    micro-batch 1 with gradient accumulation 8, gradient checkpointing; loss only on the answer tokens;
  * image: never downscaled; padded with black to the next multiple of 28 px on the right/bottom, so the
    model's pixel frame equals the camera pixel frame (Qwen2.5-VL answers in absolute pixels of its input);
  * point task: user text = row['query'] (prompt template of the configuration), no system prompt
    (the chat template inserts its default), target = row['answer'];
  * metres task (base model only, "original prompt"): the prompt of the synthetic experiment
    (data_gen/renderer.py, prompt()) with the numbers of THIS session
    (calibration K and pose, table plane, workspace, object ids), and its system prompt;
  * greedy decoding, at most 128 new tokens;
  * training subsets: layouts of S1 ordered by sha256("<seed>:<layout_id>"), the first N are used, so the
    subsets 10 c 20 c 40 are nested for one seed and differ between seeds.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np

from common.util import read_json, sha256_file

MODEL_ID = 'Qwen/Qwen2.5-VL-3B-Instruct'
MODEL_REVISION = '66285546d2b821cf421d4f5eb2576359d3770cd3'
PINNED = {'transformers': '4.57.6', 'peft': '0.18.0'}
LORA = {'r': 16, 'lora_alpha': 32, 'lora_dropout': 0.05, 'bias': 'none', 'task_type': 'CAUSAL_LM'}
LANGUAGE_ATTENTION_RE = r'^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$'
OPTIMIZER = {'name': 'AdamW', 'weight_decay': 0.0, 'betas': [0.9, 0.999], 'grad_clip_norm': 1.0,
             'micro_batch': 1, 'grad_accumulation': 8, 'lr_schedule': 'constant'}
GENERATION = {'do_sample': False, 'num_beams': 1, 'max_new_tokens': 128}
PATCH_MULTIPLE = 28                      # Qwen2.5-VL: 14 px patches merged 2 x 2
MAX_VISUAL_TOKENS = 2048                 # 1288 x 812 (OAK 1280 x 800 padded) = 1334 tokens fits
MIN_PIXELS = 4 * PATCH_MULTIPLE * PATCH_MULTIPLE
MAX_PIXELS = MAX_VISUAL_TOKENS * PATCH_MULTIPLE * PATCH_MULTIPLE
MAX_SEQUENCE_TOKENS = 2560               # no truncation: longer sequences are an error
METRES_SYSTEM_PROMPT = ("Follow the camera, coordinate frame and metre units in the user query. "
                        "Use the image to identify the requested object's position. "
                        "Return ONLY the requested JSON object, without Markdown or explanation.")
TEST_PREFIX = 'S3'
SELECTION_SCHEMA = 'iga-toolkit/lora-selection/v1'
TRAIN_SCHEMA = 'iga-toolkit/lora-run/v1'


class TrainError(ValueError):
    pass


# --------------------------------------------------------------------------- data
def load_rows(paths, session: str | None = None) -> list[dict]:
    """Rows of dataset.jsonl files (eval.metrics.load_dataset: unique sample_id, '_dataset_dir' added)."""
    from eval.metrics import load_dataset
    rows = load_dataset([str(p) for p in paths], session)
    if not rows:
        raise TrainError(f'žádné řádky v {", ".join(map(str, paths))} (relace {session})')
    return rows


NAMESPACE_SEP = '/'


def namespaced_rows(session_dir) -> list[dict]:
    """Rows of <session_dir>/dataset.jsonl with sample_id and layout_id prefixed by the directory name
    ('<directory>/<id>'), so IDs stay unique when one session is split into several directories (e.g. a new
    calibration in the middle of collection: S1_<UTC1>/S1_L0001_obj1 and S1_<UTC2>/S1_L0001_obj1).
    Relative paths become absolute; the original values are kept in source_sample_id, source_layout_id and
    source_dir. The dataset.jsonl written by collect/make_labels.py is not changed."""
    from common.util import read_jsonl
    d = Path(session_dir).resolve()
    out = []
    for r in read_jsonl(d / 'dataset.jsonl'):
        r = dict(r)
        r.update(source_dir=str(d), source_sample_id=r['sample_id'], source_layout_id=r.get('layout_id'),
                 sample_id=f'{d.name}{NAMESPACE_SEP}{r["sample_id"]}',
                 layout_id=f'{d.name}{NAMESPACE_SEP}{r.get("layout_id")}')
        for key in ('image', 'depth_image', 'calibration_file'):
            if r.get(key) and not Path(r[key]).is_absolute():
                r[key] = str((d / r[key]).resolve())
        out.append(r)
    return out


def is_test_row(row: dict) -> bool:
    return str(row.get('session', '')).upper().startswith(TEST_PREFIX)


def refuse_test(rows: list[dict], what: str) -> None:
    bad = sorted({str(r.get('session')) for r in rows if is_test_row(r)})
    if bad:
        raise TrainError(f'{what}: testovací relace {bad} se nesmí použít (S3 se otevírá jen jednou, po výběru nastavení)')


def image_path(row: dict) -> Path:
    path = Path(row['image'])
    if not path.is_absolute():
        path = Path(row['_dataset_dir']) / path
    return path


def padded_size(width: int, height: int) -> tuple[int, int]:
    return (int(math.ceil(width / PATCH_MULTIPLE) * PATCH_MULTIPLE),
            int(math.ceil(height / PATCH_MULTIPLE) * PATCH_MULTIPLE))


def load_padded_image(path: str | Path):
    """RGB image padded (black, right/bottom) to multiples of 28 px; never rescaled.

    Returns (PIL.Image, {'size': [W, H], 'padded': [W2, H2]})."""
    from PIL import Image
    with Image.open(path) as source:
        image = source.convert('RGB')
    w, h = image.size
    w2, h2 = padded_size(w, h)
    if w2 * h2 > MAX_PIXELS:
        raise TrainError(f'{path}: obraz {w} x {h} by potřeboval {w2 * h2 // 784} vizuálních tokenů '
                         f'(> {MAX_VISUAL_TOKENS}); zmenšování je zakázané')
    if (w2, h2) != (w, h):
        canvas = Image.new('RGB', (w2, h2), (0, 0, 0))
        canvas.paste(image, (0, 0))
        image = canvas
    return image, {'size': [w, h], 'padded': [w2, h2]}


def check_grid(grid_thw, padded) -> None:
    """The processor must not have resized the padded image (model pixel frame = camera pixel frame)."""
    grid = grid_thw.tolist() if hasattr(grid_thw, 'tolist') else grid_thw
    t, gh, gw = grid[0]
    if (gw * 14, gh * 14) != tuple(padded):
        raise TrainError(f'procesor změnil velikost obrazu: mřížka {grid[0]} neodpovídá {padded}')


# --------------------------------------------------------------------------- prompts
def point_prompt(row: dict) -> str:
    return row['query']


class SessionContext:
    """Configuration + calibration of the session a row belongs to (cached per calibration file)."""

    def __init__(self):
        self._cache: dict[Path, dict] = {}

    def __call__(self, row: dict) -> dict:
        calib = Path(row['calibration_file'])
        if not calib.is_absolute():
            calib = Path(row['_dataset_dir']) / calib
        calib = calib.resolve()
        if calib not in self._cache:
            session_json = calib.parent / 'session.json'
            if not session_json.exists():
                raise TrainError(f'{session_json} chybí: zadání v metrech potřebuje konfiguraci relace '
                                 '(dataset.jsonl má ležet v adresáři relace vedle session.json)')
            self._cache[calib] = {'calibration': read_json(calib), 'session': read_json(session_json),
                                  'calibration_path': str(calib)}
        return self._cache[calib]


def _g(value: float) -> str:
    return f'{float(value):g}'


def _f2(value: float) -> str:
    return f'{float(value):.2f}'


NUMBER_WORDS = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six'}


def metres_prompt_text(object_id: str, classes: list[str], plane_z: float, width: int, height: int,
                       fx: float, fy: float, cx_centre: float, cy_centre: float, T_base_from_camera,
                       ws_x, ws_y, hover: float) -> str:
    """Original metres prompt of the synthetic experiment (renderer.prompt) with the given numbers.

    cx_centre/cy_centre use the renderer convention (pixel centres at u + 0.5), i.e. OpenCV cx + 0.5."""
    focal = f'fx=fy={_g(fx)}' if abs(fx - fy) < 1e-9 else f'fx={_g(fx)}, fy={_g(fy)}'
    count = NUMBER_WORDS.get(len(classes), str(len(classes)))
    return ('This is a synthetic calibrated virtual-base inspection scene. The ' + count + ' foreground objects sit on a '
            'virtual plane at z=' + _f2(plane_z) + ' m. '
            'Ignore physical room background geometry. Return the INSPECT hover point ' + _f2(hover)
            + ' m above the upper center of the ' + object_id + '. '
            'Coordinates are SI meters in virtual_base. Reply with only strict JSON {"object_id":"' + object_id
            + '","target_xyz_m":[x,y,z]}. '
            'Classes are ' + ', '.join(classes) + '. Image ' + f'{int(width)}x{int(height)}' + ', pinhole ' + focal
            + ', cx=' + _g(cx_centre) + ', cy=' + _g(cy_centre) + ' in pixels. '
            'OpenCV optical convention x right, y down, z forward; pixel centers at (u+0.5,v+0.5). '
            'T_virtual_base_from_camera=' + json.dumps(T_base_from_camera, separators=(',', ':')) + '. '
            'Workspace x ' + _g(ws_x[0]) + ' to ' + _g(ws_x[1]) + ' m, y ' + _g(ws_y[0]) + ' to ' + _g(ws_y[1])
            + ' m. Target z equals object top z plus ' + _f2(hover) + ' m.')


def T_base_from_camera(rvec, tvec) -> list:
    import cv2
    R = cv2.Rodrigues(np.asarray(rvec, float).reshape(3))[0]
    T = np.eye(4)
    T[:3, :3] = R.T
    T[:3, 3] = -R.T @ np.asarray(tvec, float).reshape(3)
    return T.tolist()


def metres_prompt(row: dict, ctx: SessionContext) -> str:
    """Original metres prompt instantiated with the session's calibration and configuration."""
    from geometry.planes import Plane
    c = ctx(row)
    cal, cfg = c['calibration'], c['session']['config']
    K = np.asarray(cal['K'], float)
    w, h = row['image_size']
    ws = cfg['workspace']
    table = Plane.from_dict(cal['table_plane']) if cal.get('table_plane') else Plane.horizontal(cfg['table']['z_m'])
    xm, ym = (ws['x_m'][0] + ws['x_m'][1]) / 2, (ws['y_m'][0] + ws['y_m'][1]) / 2
    classes = [o['id'] for o in cfg['objects']]
    return metres_prompt_text(row['object_id'], classes, float(table.z_at(xm, ym)), w, h, K[0, 0], K[1, 1],
                              K[0, 2] + 0.5, K[1, 2] + 0.5, T_base_from_camera(cal['rvec'], cal['tvec']),
                              ws['x_m'], ws['y_m'], float(cfg['approach']['hover_above_top_m']))


def prompt_for(row: dict, kind: str, ctx: SessionContext | None = None) -> tuple[str, str | None]:
    """(user text, system prompt or None) for kind 'point' or 'metres'."""
    if kind == 'point':
        return point_prompt(row), None
    if kind == 'metres':
        return metres_prompt(row, ctx or SessionContext()), METRES_SYSTEM_PROMPT
    raise TrainError(f'neznámý druh zadání {kind!r} (point | metres)')


# --------------------------------------------------------------------------- subsets
def layout_key(row: dict) -> str:
    return f'{row["session"]}/{row["layout_id"]}'


def layout_order(keys, seed: int) -> list[str]:
    """Deterministic, library-independent order of layouts for one seed."""
    return sorted(set(keys), key=lambda k: hashlib.sha256(f'{int(seed)}:{k}'.encode()).hexdigest())


def subset_rows(rows: list[dict], n_layouts: int, seed: int) -> tuple[list[dict], list[str]]:
    order = layout_order([layout_key(r) for r in rows], seed)
    if n_layouts > len(order):
        raise TrainError(f'požadováno {n_layouts} rozmístění, k dispozici jen {len(order)}')
    chosen = order[:n_layouts]
    keep = set(chosen)
    return [r for r in rows if layout_key(r) in keep], chosen


# --------------------------------------------------------------------------- provenance
def versions() -> dict:
    out = {}
    for name in ('torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'Pillow', 'numpy'):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def file_record(path) -> dict:
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha256_file(path)}


def toolkit_revision() -> str | None:
    import subprocess
    root = Path(__file__).resolve().parents[1]
    try:
        rev = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'],
                               capture_output=True, text=True, timeout=10)
        if rev.returncode == 0:
            return rev.stdout.strip() + ('+dirty' if dirty.stdout.strip() else '')
    except (OSError, subprocess.SubprocessError):
        pass
    return None
