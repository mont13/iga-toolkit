"""Check after every layout (plan 4.7): is there really an object of the right colour where the
robot believes it put it? Colour signatures are learned once per session (first layout) and
confirmed by the operator. Lab colour space: chroma (a, b) is robust to shading of faces.
"""
from __future__ import annotations

import cv2
import numpy as np

from geometry.camera import CameraModel
from geometry.planes import Plane
from geometry.shapes import visibility_masks


def full_masks(camera: CameraModel, placed: list[dict], table: Plane) -> dict:
    return visibility_masks(camera, placed, table, scale=1.0)


def _pixels(bgr: np.ndarray, mask: np.ndarray, erode_px: int) -> np.ndarray:
    m = mask.astype(np.uint8)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    return lab[m > 0].astype(float)


def learn_signatures(bgr: np.ndarray, masks: dict, cfg: dict) -> dict:
    bc = cfg['blob_check']
    out = {}
    for oid, m in masks.items():
        if m['visible'] is None:
            continue
        px = _pixels(bgr, m['visible'], int(bc['erode_px']))
        if len(px) < int(bc['min_visible_px']):
            continue
        out[oid] = {'L': float(np.median(px[:, 0])), 'a': float(np.median(px[:, 1])), 'b': float(np.median(px[:, 2])),
                    'n': int(len(px))}
    return out


def signature_warnings(bgr: np.ndarray, masks: dict, signatures: dict, cfg: dict) -> list[str]:
    """Signatures must differ from each other and from the surroundings (table)."""
    lim = float(cfg['blob_check']['max_chroma_dist'])
    warn = []
    ids = list(signatures)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            d = np.hypot(signatures[a]['a'] - signatures[b]['a'], signatures[a]['b'] - signatures[b]['b'])
            if d < lim:
                warn.append(f'předměty {a} a {b} mají podobnou barvu (rozdíl {d:.0f}) - kontrola je nespolehlivá')
    union = np.zeros(bgr.shape[:2], np.uint8)
    for m in masks.values():
        if m['full'] is not None:
            union |= m['full'].astype(np.uint8)
    ring = cv2.dilate(union, np.ones((41, 41), np.uint8)) & ~cv2.dilate(union, np.ones((11, 11), np.uint8))
    bg = _pixels(bgr, ring, 0)
    if len(bg):
        for oid, s in signatures.items():
            frac = float(np.mean(np.hypot(bg[:, 1] - s['a'], bg[:, 2] - s['b']) <= lim))
            if frac > 0.2:
                warn.append(f'barva předmětu {oid} je podobná okolí ({frac:.0%} pixelů okolí) - zvol barevnější předmět')
    return warn


def check_layout(bgr: np.ndarray, masks: dict, signatures: dict, cfg: dict, present_ids: list[str]) -> dict:
    bc = cfg['blob_check']
    out = {}
    for oid in present_ids:
        m = masks.get(oid)
        sig = signatures.get(oid)
        if sig is None:
            out[oid] = {'ok': False, 'reason': 'chybí barevný podpis předmětu', 'fraction': None}
            continue
        if m is None or m['visible'] is None:
            out[oid] = {'ok': False, 'reason': 'předmět by neměl být vidět', 'fraction': None}
            continue
        px = _pixels(bgr, m['visible'], int(bc['erode_px']))
        if len(px) < int(bc['min_visible_px']):
            out[oid] = {'ok': True, 'reason': 'příliš zakrytý, kontrola vynechána', 'fraction': None,
                        'visible_px': int(len(px))}
            continue
        match = (np.hypot(px[:, 1] - sig['a'], px[:, 2] - sig['b']) <= float(bc['max_chroma_dist'])) & \
                (np.abs(px[:, 0] - sig['L']) <= float(bc['max_lightness_dist']))
        frac = float(match.mean())
        ok = frac >= float(bc['min_fraction'])
        out[oid] = {'ok': ok, 'fraction': frac, 'visible_px': int(len(px)),
                    'reason': '' if ok else f'u očekávané polohy je jen {frac:.0%} pixelů barvy předmětu'}
    return out


def draw_overlay(bgr: np.ndarray, camera: CameraModel, table: Plane, placed: list[dict], results: dict | None = None,
                 points: dict | None = None) -> np.ndarray:
    img = bgr.copy()
    masks = full_masks(camera, placed, table)
    for p in placed:
        oid = p['obj']['id']
        m = masks.get(oid)
        if m is None or m['full'] is None:
            continue
        ok = results is None or results.get(oid, {}).get('ok', True)
        color = (0, 220, 0) if ok else (0, 0, 255)
        contours, _ = cv2.findContours(m['full'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, color, 2)
        if points and oid in points and points[oid] is not None:
            u, v = points[oid]
            cv2.drawMarker(img, (int(round(u)), int(round(v))), color, cv2.MARKER_CROSS, 18, 2)
            label = oid
            if results and oid in results and results[oid].get('fraction') is not None:
                label += f' {results[oid]["fraction"]:.0%}'
            cv2.putText(img, label, (int(u) + 10, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img
