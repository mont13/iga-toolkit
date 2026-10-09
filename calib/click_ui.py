"""Click on the pointer tip: whole image first, then a 10x zoom around the click for sub-pixel precision.

Keys in the window: left click = mark, Enter = accept, r = redo, s = skip point, Esc = abort.
Needs OpenCV with GUI (pip install opencv-python, not -headless).
"""
from __future__ import annotations

import cv2
import numpy as np


class Aborted(RuntimeError):
    pass


def _fit(img: np.ndarray, max_w: int = 1600, max_h: int = 950) -> float:
    h, w = img.shape[:2]
    return min(1.0, max_w / w, max_h / h)


def click_tip(image: np.ndarray, title: str, hint_uv=None, zoom: int = 10, half: int = 30):
    """Returns (u, v) in full-image pixels (OpenCV convention), or None if skipped."""
    scale = _fit(image)
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    state = {'rough': None, 'fine': None}
    win, zwin = 'IGA kalibrace: klikni na spicku hrotu', 'IGA zoom: klikni presne, Enter = potvrdit'

    def on_rough(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state['rough'] = ((x + 0.5) / scale - 0.5, (y + 0.5) / scale - 0.5)
            state['fine'] = None

    def on_fine(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and state['rough'] is not None:
            cu, cv_ = int(round(state['rough'][0])), int(round(state['rough'][1]))
            state['fine'] = (cu - half + (x + 0.5) / zoom - 0.5, cv_ - half + (y + 0.5) / zoom - 0.5)

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_rough)
    try:
        while True:
            canvas = view.copy()
            cv2.putText(canvas, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(canvas, 'klik = hrot, Enter = potvrdit, r = znovu, s = preskocit, Esc = konec',
                        (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
            if hint_uv is not None and np.isfinite(hint_uv).all():
                cv2.circle(canvas, (int(hint_uv[0] * scale), int(hint_uv[1] * scale)), 25, (255, 128, 0), 1)
            point = state['fine'] or state['rough']
            if point is not None:
                cv2.drawMarker(canvas, (int(round((point[0] + 0.5) * scale - 0.5)), int(round((point[1] + 0.5) * scale - 0.5))),
                               (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
            cv2.imshow(win, canvas)
            if state['rough'] is not None:
                cu, cv_ = int(round(state['rough'][0])), int(round(state['rough'][1]))
                pad = cv2.copyMakeBorder(image, half, half, half, half, cv2.BORDER_CONSTANT)
                crop = pad[cv_:cv_ + 2 * half + 1, cu:cu + 2 * half + 1]
                big = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
                if state['fine'] is not None:
                    fx = int(round((state['fine'][0] - (cu - half) + 0.5) * zoom - 0.5))
                    fy = int(round((state['fine'][1] - (cv_ - half) + 0.5) * zoom - 0.5))
                    cv2.drawMarker(big, (fx, fy), (0, 0, 255), cv2.MARKER_CROSS, 30, 1)
                cv2.imshow(zwin, big)
                cv2.setMouseCallback(zwin, on_fine)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10) and point is not None:
                return float(point[0]), float(point[1])
            if key == ord('r'):
                state['rough'] = state['fine'] = None
            if key == ord('s'):
                return None
            if key == 27:
                raise Aborted('kalibrace přerušena obsluhou')
    finally:
        cv2.destroyWindow(win)
        try:
            cv2.destroyWindow(zwin)
        except cv2.error:
            pass
