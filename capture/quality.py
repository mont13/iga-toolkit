"""Image quality checks before a frame is saved (plan 4.7).

* sharpness: variance of the Laplacian (absolute gate, and relative to the session reference
  measured on the static background so that moved objects do not change the ratio);
* exposure: fraction of saturated / dark pixels and mean brightness;
* background motion: phase correlation of the static (non-workspace) region against the first
  frame of the session, plus normalized cross-correlation after alignment. A shift or a changed
  background means the camera moved (or something covers it): stop and recalibrate.

Masks: uint8/bool arrays of the image size, non-zero = use this pixel. None = whole image.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from common.config import DEFAULTS

SATURATED_LEVEL = 250   # any channel >= this counts as clipped
DARK_LEVEL = 5          # gray <= this counts as black
MIN_STATIC_PIXELS = 1000  # below this the background-motion check is not meaningful


def to_gray(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f'unsupported image shape {image.shape}')


def _mask(mask: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if mask is None:
        return None
    m = np.asarray(mask)
    if m.shape[:2] != tuple(shape):
        raise ValueError(f'mask shape {m.shape[:2]} does not match image {shape}')
    m = m > 0
    return m if m.any() else None


def sharpness(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Variance of the Laplacian (higher = sharper), optionally only inside the mask."""
    gray = to_gray(image)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    m = _mask(mask, gray.shape)
    values = lap[m] if m is not None else lap
    return float(values.var()) if values.size else 0.0


def exposure_stats(image: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float]:
    img = np.asarray(image)
    gray = to_gray(img)
    m = _mask(mask, gray.shape)
    peak = img.max(axis=2) if img.ndim == 3 else img
    sel = (lambda a: a[m]) if m is not None else (lambda a: a.ravel())
    g, p = sel(gray), sel(peak)
    n = max(int(g.size), 1)
    return {'saturated_fraction': float(np.count_nonzero(p >= SATURATED_LEVEL)) / n,
            'dark_fraction': float(np.count_nonzero(g <= DARK_LEVEL)) / n,
            'mean': float(g.mean()) if g.size else 0.0}


def _highpass(gray: np.ndarray, sigma: float = 8.0) -> np.ndarray:
    g = gray.astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), sigma)


def _soft_weight(mask: np.ndarray | None, shape: tuple[int, int], sigma: float = 6.0) -> np.ndarray:
    if mask is None:
        return np.ones(shape, np.float32)
    m = (np.asarray(mask) > 0).astype(np.float32)
    r = int(math.ceil(2 * sigma))
    eroded = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return cv2.GaussianBlur(eroded, (0, 0), sigma) * m


def _ncc(a: np.ndarray, b: np.ndarray, sel: np.ndarray) -> float:
    x = a[sel].astype(np.float64)
    y = b[sel].astype(np.float64)
    if x.size < 16:
        return float('nan')
    x -= x.mean()
    y -= y.mean()
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else float('nan')


def background_shift(ref_gray: np.ndarray, cur_gray: np.ndarray,
                     static_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Global translation of the static region between the reference and the current frame.

    Returns dx, dy (content moved by +dx right, +dy down: cur(x, y) ~ ref(x - dx, y - dy)),
    shift_px = |(dx, dy)|, response (phase-correlation peak, 0..1) and ncc (normalized
    cross-correlation of the static region after undoing the shift, lightly smoothed).
    """
    ref = to_gray(ref_gray)
    cur = to_gray(cur_gray)
    if ref.shape != cur.shape:
        raise ValueError(f'reference {ref.shape} and current {cur.shape} differ in size')
    m = _mask(static_mask, ref.shape)
    factor = 2 if max(ref.shape) > 2000 else 1
    a, b, mm = ref, cur, m
    if factor > 1:
        size = (ref.shape[1] // factor, ref.shape[0] // factor)
        a = cv2.resize(ref, size, interpolation=cv2.INTER_AREA)
        b = cv2.resize(cur, size, interpolation=cv2.INTER_AREA)
        mm = cv2.resize(m.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0 if m is not None else None
    w = _soft_weight(mm, a.shape)
    ha, hb = _highpass(a), _highpass(b)
    wsum = float(w.sum()) or 1.0
    ha = (ha - float((ha * w).sum()) / wsum) * w
    hb = (hb - float((hb * w).sum()) / wsum) * w
    window = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(ha.astype(np.float32), hb.astype(np.float32), window)
    dx, dy = float(dx) * factor, float(dy) * factor
    # NCC of the static region after undoing the measured shift (smoothed to suppress sensor noise).
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    aligned = cv2.warpAffine(cur.astype(np.float32), M, (cur.shape[1], cur.shape[0]),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sa = cv2.GaussianBlur(ref.astype(np.float32), (0, 0), 1.0)
    sb = cv2.GaussianBlur(aligned, (0, 0), 1.0)
    border = int(math.ceil(max(abs(dx), abs(dy)))) + 3
    sel = np.zeros(ref.shape, bool)
    sel[border:ref.shape[0] - border, border:ref.shape[1] - border] = True
    if m is not None:
        sel &= m
    ncc = _ncc(sa, sb, sel)
    # NCC without undoing the shift: a real camera move is *explained* by the measured shift
    # (ncc > ncc_zero); a spurious estimate on a low-texture background makes it worse.
    ncc_zero = _ncc(sa, cv2.GaussianBlur(cur.astype(np.float32), (0, 0), 1.0), sel)
    return {'dx': dx, 'dy': dy, 'shift_px': math.hypot(dx, dy), 'response': float(response),
            'ncc': ncc, 'ncc_zero_shift': ncc_zero, 'ncc_gain': float(ncc - ncc_zero),
            'static_pixels': int(sel.sum())}


def check_frame(rgb: np.ndarray, reference_rgb: np.ndarray | None = None, qcfg: dict | None = None,
                static_mask: np.ndarray | None = None, roi_mask: np.ndarray | None = None,
                reference_sharpness: float | None = None) -> dict[str, Any]:
    """Quality gate for one frame. Returns {'ok', 'reasons' (Czech), 'metrics', 'camera_moved', 'retryable'}.

    reference_rgb: first frame of the session (None = only absolute checks).
    static_mask: background region that must not change (None = whole image).
    roi_mask: region for absolute sharpness and exposure (None = whole image).
    reference_sharpness: sharpness of the reference in the static region (computed if None).
    """
    q = dict(DEFAULTS['quality'])
    q.update(qcfg or {})
    img = np.asarray(rgb)
    gray = to_gray(img)
    reasons: list[str] = []
    metrics: dict[str, Any] = {}
    camera_moved = False
    setup_problem = False

    metrics['sharpness'] = sharpness(gray, roi_mask)
    if metrics['sharpness'] < q['min_laplacian_var']:
        reasons.append(f'neostrý snímek: rozptyl Laplaciánu {metrics["sharpness"]:.1f} < {q["min_laplacian_var"]}')
    exp = exposure_stats(img, roi_mask)
    metrics.update(exp)
    if exp['saturated_fraction'] > q['max_saturated_fraction']:
        reasons.append(f'přepálený snímek: {100 * exp["saturated_fraction"]:.2f} % pixelů saturováno '
                       f'(povoleno {100 * q["max_saturated_fraction"]:.2f} %)')
    if exp['dark_fraction'] > q['max_dark_fraction']:
        reasons.append(f'příliš tmavý snímek: {100 * exp["dark_fraction"]:.1f} % černých pixelů '
                       f'(povoleno {100 * q["max_dark_fraction"]:.1f} %)')
    lo, hi = q['mean_range']
    if not lo <= exp['mean'] <= hi:
        reasons.append(f'průměrný jas {exp["mean"]:.1f} je mimo rozsah [{lo}, {hi}]')

    if reference_rgb is not None:
        ref_gray = to_gray(np.asarray(reference_rgb))
        if ref_gray.shape != gray.shape:
            reasons.append(f'jiné rozlišení než referenční snímek relace ({gray.shape[::-1]} proti {ref_gray.shape[::-1]})')
            camera_moved = True
        else:
            cur_static = sharpness(gray, static_mask)
            ref_static = reference_sharpness if reference_sharpness is not None else sharpness(ref_gray, static_mask)
            metrics['sharpness_static'] = cur_static
            metrics['reference_sharpness_static'] = ref_static
            ratio = cur_static / ref_static if ref_static > 0 else float('inf')
            metrics['sharpness_ratio'] = ratio
            if ratio < q['min_sharpness_ratio']:
                reasons.append(f'snímek je méně ostrý než referenční snímek relace (poměr {ratio:.2f} < {q["min_sharpness_ratio"]})')
            shift = background_shift(ref_gray, gray, static_mask)
            metrics['background'] = shift
            if shift['static_pixels'] < MIN_STATIC_PIXELS:
                setup_problem = True
                reasons.append(f'statická oblast pozadí má jen {shift["static_pixels"]} px - nelze ověřit, že se kamera '
                               'nepohnula; zkontroluj masku pozadí')
            elif shift['shift_px'] > q['max_background_shift_px'] and (
                    shift['ncc_gain'] > q.get('min_shift_ncc_gain', 0.0005)
                    or shift['shift_px'] > q.get('definite_shift_px', 3.0)):
                camera_moved = True
                reasons.append(f'pozadí se posunulo o {shift["shift_px"]:.2f} px (dx {shift["dx"]:+.2f}, dy {shift["dy"]:+.2f}; '
                               f'povoleno {q["max_background_shift_px"]} px) - kamera se pohnula?')
            if not setup_problem and not (shift['ncc'] >= q['min_background_ncc']):
                camera_moved = True
                reasons.append(f'pozadí se změnilo (NCC {shift["ncc"]:.3f} < {q["min_background_ncc"]}) - kamera se pohnula, '
                               'něco zakrývá záběr, nebo se změnilo světlo')
    ok = not reasons
    return {'ok': ok, 'reasons': reasons, 'metrics': metrics, 'camera_moved': camera_moved,
            'setup_problem': setup_problem, 'retryable': (not ok) and not camera_moved and not setup_problem}
