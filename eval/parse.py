"""Parsing of model answers.

Point answer (fixed decision 4.5 of the measurement plan):
    {"object_id": "<id>", "present": true, "point_px": [u, v]}
    {"object_id": "<id>", "present": false}            (point_px may also be null)

Metres answer (original prompt of the synthetic experiment):
    {"object_id": "<id>", "target_xyz_m": [x, y, z]}

Two readings of the same raw text:
  strict  - the whole text (after strip()) is one JSON object;
  lenient - code fences (```json ... ```) and surrounding text are removed and the first
            balanced {...} block is parsed.
Both readings use the same JSON rules (no duplicate keys, no NaN/Infinity) and the same
schema check; only the unwrapping differs.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

POINT_KEYS = {'object_id', 'present', 'point_px'}
XYZ_KEYS = {'object_id', 'target_xyz_m'}
MODES = ('strict', 'lenient')

_FENCE = re.compile(r'```[A-Za-z0-9_+-]*[ \t]*\r?\n?(.*?)```', re.DOTALL)


@dataclass
class ParseResult:
    ok: bool
    reason: str | None
    obj: dict | None
    mode: str

    def as_dict(self) -> dict:
        return {'ok': self.ok, 'reason': self.reason, 'obj': self.obj, 'mode': self.mode}


class _Reject(ValueError):
    pass


def _strict_loads(text: str) -> Any:
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise _Reject('duplicate JSON key: ' + str(key))
            out[key] = value
        return out

    def constant(name):
        raise _Reject('non-finite JSON number: ' + name)

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except _Reject:
        raise
    except (json.JSONDecodeError, ValueError, TypeError) as exc:
        raise _Reject('not valid JSON: ' + str(exc).split('\n')[0]) from None


def first_json_object(text: str) -> str | None:
    """First balanced {...} block (string- and escape-aware); None if there is none."""
    start = text.find('{')
    while start != -1:
        depth, in_string, escape = 0, False, False
        for index in range(start, len(text)):
            char = text[index]
            if in_string:
                if escape:
                    escape = False
                elif char == '\\':
                    escape = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == '{':
                depth += 1
            elif char == '}':
                depth -= 1
                if depth == 0:
                    return text[start:index + 1]
        start = text.find('{', start + 1)
    return None


def unwrap_lenient(text: str) -> str | None:
    """Remove code fences and surrounding text; return the first balanced JSON object text."""
    fenced = _FENCE.search(text)
    body = fenced.group(1) if fenced else text
    block = first_json_object(body)
    if block is None and fenced:
        block = first_json_object(text)
    return block


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _check_point(obj: Any) -> dict:
    if not isinstance(obj, dict):
        raise _Reject('answer is not a JSON object')
    extra = set(obj) - POINT_KEYS
    if extra:
        raise _Reject('unexpected keys: ' + ', '.join(sorted(map(str, extra))))
    object_id = obj.get('object_id')
    if not isinstance(object_id, str) or not object_id.strip():
        raise _Reject('object_id must be a non-empty string')
    present = obj.get('present', None)
    if type(present) is not bool:
        raise _Reject('present must be true or false')
    point = obj.get('point_px', None)
    if present:
        if not (isinstance(point, list) and len(point) == 2 and all(_number(v) for v in point)):
            raise _Reject('point_px must be [u, v] with two finite numbers when present is true')
        return {'object_id': object_id, 'present': True, 'point_px': [float(point[0]), float(point[1])]}
    if point is not None:
        raise _Reject('point_px must be missing or null when present is false')
    return {'object_id': object_id, 'present': False, 'point_px': None}


def _check_xyz(obj: Any) -> dict:
    if not isinstance(obj, dict):
        raise _Reject('answer is not a JSON object')
    if set(obj) != XYZ_KEYS:
        raise _Reject('keys must be exactly object_id and target_xyz_m')
    object_id = obj['object_id']
    if not isinstance(object_id, str) or not object_id.strip():
        raise _Reject('object_id must be a non-empty string')
    xyz = obj['target_xyz_m']
    if not (isinstance(xyz, list) and len(xyz) == 3 and all(_number(v) for v in xyz)):
        raise _Reject('target_xyz_m must be [x, y, z] with three finite numbers')
    return {'object_id': object_id, 'present': True, 'target_xyz_m': [float(v) for v in xyz]}


def _text_for_mode(raw_text: Any, mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f'unknown parse mode {mode!r}')
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise _Reject('empty or missing answer')
    if mode == 'strict':
        text = raw_text.strip()
        if not (text.startswith('{') and text.endswith('}')):
            raise _Reject('strict reading: text is not a bare JSON object')
        return text
    block = unwrap_lenient(raw_text)
    if block is None:
        raise _Reject('lenient reading: no JSON object found')
    return block


def _parse(raw_text: Any, mode: str, checker) -> ParseResult:
    try:
        text = _text_for_mode(raw_text, mode)
        return ParseResult(True, None, checker(_strict_loads(text)), mode)
    except _Reject as exc:
        return ParseResult(False, str(exc), None, mode)


def parse_point_answer(raw_text: Any, mode: str = 'strict') -> ParseResult:
    """Parse {"object_id", "present", "point_px"} in the given reading (strict | lenient)."""
    return _parse(raw_text, mode, _check_point)


def parse_xyz_answer(raw_text: Any, mode: str = 'strict') -> ParseResult:
    """Parse {"object_id", "target_xyz_m"} (metres variant) in the given reading."""
    return _parse(raw_text, mode, _check_xyz)


def detect_kind(raw_text: Any) -> str | None:
    """'point_px' / 'target_xyz_m' / None from the keys of the leniently unwrapped object."""
    if not isinstance(raw_text, str):
        return None
    block = unwrap_lenient(raw_text)
    if block is None:
        return None
    try:
        obj = _strict_loads(block)
    except _Reject:
        return None
    if not isinstance(obj, dict):
        return None
    if 'target_xyz_m' in obj:
        return 'target_xyz_m'
    if 'present' in obj or 'point_px' in obj:
        return 'point_px'
    return None


def parse_answer(raw_text: Any, kind: str, mode: str = 'strict') -> ParseResult:
    if kind == 'point_px':
        return parse_point_answer(raw_text, mode)
    if kind == 'target_xyz_m':
        return parse_xyz_answer(raw_text, mode)
    raise ValueError(f'unknown answer kind {kind!r}')
