"""Tests for capture/: quality gates, synthetic camera, frame I/O, camera backends, CLI."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from capture.cameras import CameraError, FilesCamera, OakCamera, make_camera  # noqa: E402
from capture.frames import Frame, load_frame, save_frame  # noqa: E402
from capture.quality import background_shift, check_frame, exposure_stats, sharpness  # noqa: E402
from capture.synthetic import SyntheticCamera  # noqa: E402
from common.config import DEFAULTS  # noqa: E402
from geometry.camera import CameraModel  # noqa: E402
from geometry.planes import Plane  # noqa: E402
from geometry.shapes import object_center  # noqa: E402

Q = dict(DEFAULTS['quality'])


# ----------------------------------------------------------------------------- helpers
def textured(h=480, w=640, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.5) * 70
    tex += cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 12) * 250 + 128
    for _ in range(25):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        cv2.rectangle(tex, (x, y), (x + int(rng.integers(10, 80)), y + int(rng.integers(10, 80))),
                      float(rng.integers(50, 210)), -1)
    tex = np.clip(tex, 15, 240)
    return np.repeat(tex[:, :, None], 3, axis=2) * np.array([0.95, 1.0, 1.05], np.float32)


def shifted(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def noisy(img: np.ndarray, seed: int, sigma: float = 1.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(np.round(img + rng.normal(0, sigma, img.shape)), 0, 255).astype(np.uint8)


def camera_model(dist=None) -> CameraModel:
    K = np.array([[800.0, 0, 639.5], [0, 800.0, 399.5], [0, 0, 1]])
    origin, aim = np.array([0.45, -0.55, 0.60]), np.array([0.45, 0.0, 0.0])
    f = (aim - origin) / np.linalg.norm(aim - origin)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    return CameraModel(K, np.zeros(5) if dist is None else dist, 1280, 800, cv2.Rodrigues(R)[0].ravel(), -R @ origin)


BOX = {'id': 'box', 'shape': 'box', 'size_m': [0.06, 0.04], 'height_m': 0.08, 'color_bgr': (40, 40, 200)}
CAN = {'id': 'can', 'shape': 'cylinder', 'size_m': [0.066], 'height_m': 0.11, 'color_bgr': (200, 90, 40)}
CUBE = {'id': 'cube', 'shape': 'box', 'size_m': [0.05, 0.05], 'height_m': 0.05, 'color_bgr': (60, 170, 60)}


def ray_box_zdepth(cam: CameraModel, u: float, v: float, obj: dict, x: float, y: float, yaw: float, z0: float) -> float:
    """Exact camera z-depth of the first hit of the pixel ray with an upright box (slab method)."""
    origin, dirs = cam.pixel_to_ray(np.array([[u, v]], float))
    d = dirs[0]
    c, s = math.cos(-yaw), math.sin(-yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    ol, dl = Rz @ (origin - np.array([x, y, 0.0])), Rz @ d
    w, dd = obj['size_m']
    lo = np.array([-w / 2, -dd / 2, z0])
    hi = np.array([w / 2, dd / 2, z0 + obj['height_m']])
    with np.errstate(divide='ignore', invalid='ignore'):
        t1, t2 = (lo - ol) / dl, (hi - ol) / dl
    tnear, tfar = np.max(np.minimum(t1, t2)), np.min(np.maximum(t1, t2))
    assert 0 < tnear <= tfar, 'ray misses the box'
    return float(cam.to_camera((origin + tnear * d)[None])[0, 2])


def pixel_of(cam: CameraModel, point) -> tuple[int, int]:
    uv = cam.project(np.asarray(point, float)[None])[0]
    return int(round(uv[0])), int(round(uv[1]))


def workspace_static_mask(cam: CameraModel) -> np.ndarray:
    corners = np.array([[x, y, z] for x in (0.25, 0.65) for y in (-0.2, 0.2) for z in (0.0, 0.15)])
    uv = cam.project(corners).astype(np.float32)
    mask = np.ones((cam.height, cam.width), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv).astype(np.int32)), 0)
    return mask


# ----------------------------------------------------------------------------- quality
def test_sharp_frame_passes_blurred_fails():
    tex = textured()
    ref = noisy(tex, 1)
    cur = noisy(tex, 2)
    ok = check_frame(cur, ref, Q)
    assert ok['ok'], ok['reasons']
    blurred = noisy(cv2.GaussianBlur(tex, (0, 0), 3), 3)
    bad = check_frame(blurred, ref, Q)
    assert not bad['ok']
    assert any('ostr' in r for r in bad['reasons']), bad['reasons']
    assert bad['metrics']['sharpness_ratio'] < Q['min_sharpness_ratio']
    assert bad['retryable'] and not bad['camera_moved']
    # absolute gate alone (no reference): a noise-free sigma=3 blur is far below the threshold
    assert sharpness(np.round(cv2.GaussianBlur(tex, (0, 0), 3)).astype(np.uint8)) < Q['min_laplacian_var']


def test_saturated_patch_fails():
    img = noisy(textured(), 4)
    assert check_frame(img, None, Q)['ok']
    img[100:200, 100:240] = 255          # ~4.6 % of pixels clipped
    res = check_frame(img, None, Q)
    assert not res['ok']
    assert any('přepálen' in r for r in res['reasons']), res['reasons']
    assert exposure_stats(img)['saturated_fraction'] == pytest.approx(100 * 140 / (480 * 640), rel=0.02)


@pytest.mark.parametrize('dx,dy', [(3.0, 0.0), (0.0, -3.0), (2.1, 2.1)])
def test_background_shift_measured_and_rejected(dx, dy):
    tex = textured(seed=5)
    ref = noisy(tex, 10)
    cur = noisy(shifted(tex, dx, dy), 11)
    res = background_shift(ref, cur)
    assert res['dx'] == pytest.approx(dx, abs=0.3)
    assert res['dy'] == pytest.approx(dy, abs=0.3)
    assert res['shift_px'] == pytest.approx(math.hypot(dx, dy), abs=0.3)
    gate = check_frame(cur, ref, Q)
    assert not gate['ok'] and gate['camera_moved'] and not gate['retryable']
    assert any('posunulo' in r for r in gate['reasons']), gate['reasons']


def test_no_shift_passes():
    tex = textured(seed=6)
    ref, cur = noisy(tex, 20), noisy(tex, 21)
    res = background_shift(ref, cur)
    assert res['shift_px'] < 0.3
    assert res['ncc'] > 0.99
    gate = check_frame(cur, ref, Q)
    assert gate['ok'], gate['reasons']


def test_tiny_static_region_is_a_setup_problem_not_camera_motion():
    tex = textured(seed=8)
    mask = np.zeros((480, 640), np.uint8)
    mask[10:30, 10:30] = 1                     # 400 px only
    res = check_frame(noisy(tex, 40), noisy(tex, 41), Q, static_mask=mask)
    assert not res['ok'] and res['setup_problem'] and not res['camera_moved'] and not res['retryable']
    assert any('masku pozadí' in r for r in res['reasons']), res['reasons']


def test_masked_shift_ignores_changed_workspace():
    tex = textured(seed=7)
    ref = noisy(tex, 30)
    cur = noisy(tex, 31)
    cur[150:330, 200:440] = np.random.default_rng(1).integers(0, 255, (180, 240, 3), dtype=np.uint8)
    mask = np.ones((480, 640), np.uint8)
    mask[120:360, 160:480] = 0
    unmasked = check_frame(cur, ref, Q)
    masked = check_frame(cur, ref, Q, static_mask=mask)
    assert masked['ok'], masked['reasons']
    assert masked['metrics']['background']['shift_px'] < 0.3
    assert unmasked['metrics']['background']['ncc'] < masked['metrics']['background']['ncc']


# ----------------------------------------------------------------------------- synthetic camera
def test_synthetic_center_pixel_has_object_color():
    cam = camera_model()
    table = Plane.horizontal(0.0)
    scene = [{'obj': BOX, 'x': 0.40, 'y': -0.05, 'yaw': 0.4}, {'obj': CAN, 'x': 0.52, 'y': 0.06, 'yaw': 0.0},
             {'obj': CUBE, 'x': 0.35, 'y': 0.10, 'yaw': -0.3}]
    clean = SyntheticCamera(cam, table, lambda: scene, noise_sigma=0, blur_sigma=0)
    noisy_cam = SyntheticCamera(cam, table, lambda: scene)
    f_clean, f_noisy = clean.grab(), noisy_cam.grab()
    for p in scene:
        u, v = pixel_of(cam, object_center(p['obj'], p['x'], p['y'], table))
        color = np.asarray(p['obj']['color_bgr'], float)
        for frame, min_cos in ((f_clean, 0.999), (f_noisy, 0.98)):
            px = frame.rgb[v, u].astype(float)
            cos = float(px @ color / (np.linalg.norm(px) * np.linalg.norm(color)))
            assert cos > min_cos, (p['obj']['id'], px, color, cos)


def test_synthetic_depth_matches_visible_surface():
    cam = camera_model()
    table = Plane.horizontal(0.0)
    place = {'obj': BOX, 'x': 0.42, 'y': -0.02, 'yaw': 0.5}
    sc = SyntheticCamera(cam, table, lambda: [place])
    frame = sc.grab()
    assert frame.depth_aligned_mm is not None and frame.depth_aligned_mm.dtype == np.uint16
    u, v = pixel_of(cam, object_center(BOX, place['x'], place['y'], table))
    for du, dv in ((0, 0), (3, -4), (-5, 2)):
        expected = ray_box_zdepth(cam, u + du, v + dv, BOX, place['x'], place['y'], place['yaw'], 0.0)
        assert frame.depth_aligned_mm[v + dv, u + du] / 1000.0 == pytest.approx(expected, abs=0.002)
    # a table pixel far from the object: depth of the table plane along that ray
    tu, tv = pixel_of(cam, [0.45, 0.15, 0.0])
    origin, dirs = cam.pixel_to_ray(np.array([[tu, tv]], float))
    hit = cam.pixel_to_plane(np.array([[tu, tv]], float), table)[0]
    assert frame.depth_aligned_mm[tv, tu] / 1000.0 == pytest.approx(cam.to_camera(hit[None])[0, 2], abs=0.002)


def test_synthetic_nearer_object_occludes_farther():
    cam = camera_model()
    table = Plane.horizontal(0.0)
    near_obj = {'id': 'near', 'shape': 'box', 'size_m': [0.06, 0.06], 'height_m': 0.15, 'color_bgr': (30, 30, 210)}
    far_obj = {'id': 'far', 'shape': 'box', 'size_m': [0.05, 0.05], 'height_m': 0.05, 'color_bgr': (210, 60, 30)}
    near = {'obj': near_obj, 'x': 0.45, 'y': -0.02, 'yaw': 0.0}
    far = {'obj': far_obj, 'x': 0.45, 'y': 0.10, 'yaw': 0.0}
    both = SyntheticCamera(cam, table, lambda: [far, near], noise_sigma=0, blur_sigma=0).grab()
    alone = SyntheticCamera(cam, table, lambda: [far], noise_sigma=0, blur_sigma=0).grab()
    u, v = pixel_of(cam, object_center(far_obj, far['x'], far['y'], table))

    def is_color(px, col):
        px, col = px.astype(float), np.asarray(col, float)
        return px @ col / (np.linalg.norm(px) * np.linalg.norm(col)) > 0.999

    assert is_color(alone.rgb[v, u], far_obj['color_bgr'])
    assert is_color(both.rgb[v, u], near_obj['color_bgr'])
    assert both.depth_aligned_mm[v, u] < alone.depth_aligned_mm[v, u]
    expected_near = ray_box_zdepth(cam, u, v, near_obj, near['x'], near['y'], 0.0, 0.0)
    assert both.depth_aligned_mm[v, u] / 1000.0 == pytest.approx(expected_near, abs=0.002)
    # draw order must not matter (z-buffer)
    swapped = SyntheticCamera(cam, table, lambda: [near, far], noise_sigma=0, blur_sigma=0).grab()
    assert np.array_equal(swapped.rgb, both.rgb)


def test_synthetic_camera_moved_is_detected_objects_moved_is_not():
    cam = camera_model()
    table = Plane.horizontal(0.0)
    layout = {'v': [{'obj': BOX, 'x': 0.40, 'y': -0.05, 'yaw': 0.4}, {'obj': CAN, 'x': 0.52, 'y': 0.06, 'yaw': 0.0}]}
    sc = SyntheticCamera(cam, table, lambda: layout['v'], seed=3)
    ref = sc.grab()
    mask = workspace_static_mask(cam)
    layout['v'] = [{'obj': BOX, 'x': 0.50, 'y': 0.08, 'yaw': -0.2}, {'obj': CAN, 'x': 0.36, 'y': -0.08, 'yaw': 0.0}]
    moved_objects = sc.grab()
    res = check_frame(moved_objects.rgb, ref.rgb, Q, static_mask=mask)
    assert res['ok'], res['reasons']
    sc.shift_px = (3.0, 0.0)
    bumped = sc.grab()
    res = check_frame(bumped.rgb, ref.rgb, Q, static_mask=mask)
    assert not res['ok'] and res['camera_moved']
    assert res['metrics']['background']['dx'] == pytest.approx(3.0, abs=0.3)


def test_synthetic_camera_is_fast_enough():
    cam = camera_model()
    scene = [{'obj': BOX, 'x': 0.40, 'y': -0.05, 'yaw': 0.4}, {'obj': CAN, 'x': 0.52, 'y': 0.06, 'yaw': 0.0},
             {'obj': CUBE, 'x': 0.35, 'y': 0.10, 'yaw': -0.3}]
    sc = SyntheticCamera(cam, Plane.horizontal(0.0), lambda: scene)
    t0 = time.perf_counter()
    for _ in range(3):
        sc.grab()
    per_frame = (time.perf_counter() - t0) / 3
    assert per_frame < 1.0, per_frame
    intr = sc.intrinsics()
    assert intr['schema'] == 'iga-toolkit/intrinsics/v1' and intr['image_size'] == [1280, 800]


# ----------------------------------------------------------------------------- frames
def test_frame_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (60, 80, 3), dtype=np.uint8)
    depth = rng.integers(0, 3000, (48, 64), dtype=np.uint16)
    depth[:5] = 0
    aligned = rng.integers(0, 3000, (60, 80), dtype=np.uint16)
    amp = rng.uniform(0, 1234.5, (48, 64)).astype(np.float32)
    frame = Frame(rgb, depth, aligned, amp, t_utc='2026-10-23T08:00:00+00:00', t_mono=12.5, meta={'camera': 'test', 'n': 3})
    files = save_frame(frame, tmp_path / 'f')
    assert set(files) == {'rgb', 'depth_mm', 'depth_aligned_mm', 'amplitude', 'meta'}
    back = load_frame(tmp_path / 'f')
    assert np.array_equal(back.rgb, rgb)
    assert np.array_equal(back.depth_mm, depth) and back.depth_mm.dtype == np.uint16
    assert np.array_equal(back.depth_aligned_mm, aligned)
    assert back.amplitude.dtype == np.float32
    assert np.max(np.abs(back.amplitude - amp)) <= 1234.5 / 65535 + 1e-3
    assert back.meta == {'camera': 'test', 'n': 3} and back.t_utc == frame.t_utc and back.t_mono == 12.5
    meta = json.loads((tmp_path / 'f' / 'frame_meta.json').read_text())
    assert meta['depth_mm_valid_fraction'] == pytest.approx(float((depth > 0).mean()))


def test_save_frame_refuses_overwrite_and_bad_depth(tmp_path):
    frame = Frame(np.zeros((10, 10, 3), np.uint8))
    save_frame(frame, tmp_path / 'f')
    with pytest.raises(FileExistsError):
        save_frame(frame, tmp_path / 'f')
    save_frame(frame, tmp_path / 'f', overwrite=True)
    with pytest.raises(ValueError):
        save_frame(Frame(np.zeros((10, 10, 3), np.uint8), depth_mm=np.zeros((10, 10), np.float32)), tmp_path / 'g')


# ----------------------------------------------------------------------------- camera backends
def test_files_camera_images_and_frame_dirs(tmp_path):
    flat = tmp_path / 'flat'
    flat.mkdir()
    a, b = noisy(textured(seed=1), 1), noisy(textured(seed=2), 2)
    cv2.imwrite(str(flat / 'a.png'), a)
    cv2.imwrite(str(flat / 'b.png'), b)
    cv2.imwrite(str(flat / 'depth_x.png'), np.zeros((5, 5), np.uint16))
    (flat / 'intrinsics.json').write_text(json.dumps({'schema': 'iga-toolkit/intrinsics/v1', 'K': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                                      'dist': [], 'image_size': [640, 480], 'source': 'test'}))
    with FilesCamera({'files': {'dir': str(flat)}}) as cam:
        assert np.array_equal(cam.grab().rgb, a)
        assert np.array_equal(cam.grab().rgb, b)
        with pytest.raises(CameraError):
            cam.grab()
        assert cam.intrinsics()['source'] == 'test'
    with FilesCamera({'files': {'dir': str(flat), 'loop': True}}) as cam:
        for _ in range(3):
            cam.grab()
    frames = tmp_path / 'frames'
    for i in range(2):
        save_frame(Frame(noisy(textured(seed=i), i), depth_aligned_mm=np.full((480, 640), 700 + i, np.uint16)),
                   frames / f'{i + 1:04d}')
    with FilesCamera({}, directory=frames) as cam:
        assert cam.grab().depth_aligned_mm[0, 0] == 700
        assert cam.grab().depth_aligned_mm[0, 0] == 701
    with pytest.raises(CameraError):
        FilesCamera({'files': {'dir': str(tmp_path / 'missing')}}).open()


def test_oak_without_depthai_gives_clear_error(monkeypatch):
    monkeypatch.setitem(sys.modules, 'depthai', None)
    with pytest.raises(CameraError) as err:
        OakCamera({'type': 'oak'}).open()
    msg = str(err.value)
    assert 'depthai' in msg and 'pip install' in msg


def test_oak_with_old_depthai_gives_clear_error(monkeypatch):
    fake = types.ModuleType('depthai')
    fake.__version__ = '2.28.0.0'
    monkeypatch.setitem(sys.modules, 'depthai', fake)
    with pytest.raises(CameraError) as err:
        OakCamera({'type': 'oak'}).open()
    assert 'v3' in str(err.value)


def test_opencv_camera_reads_video_file(tmp_path):
    path = tmp_path / 'v.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (320, 240))
    for i in range(12):
        writer.write(np.full((240, 320, 3), 10 + 15 * i, np.uint8))
    writer.release()
    ccfg = {'type': 'opencv', 'opencv': {'url': str(path)}, 'warmup_frames': 2, 'grab_frames': 2}
    with make_camera({'camera': ccfg}) as cam:
        frame = cam.grab()
        assert frame.rgb.shape == (240, 320, 3) and frame.meta['camera'] == 'opencv'
        assert frame.meta['actual_size'] == [320, 240]
        assert abs(float(frame.rgb.mean()) - (10 + 15 * 3)) < 6    # warm-up reads frames 0-1, grab reads 2-3
        assert cam.intrinsics() is None
    with pytest.raises(CameraError):
        make_camera({'camera': {'type': 'opencv', 'opencv': {'url': str(tmp_path / 'none.avi')}}}).open()


class _FakeDai:
    """Minimal stand-in for the DepthAI v3 API shape used by OakCamera (not the real library)."""

    @staticmethod
    def build(style: str):
        import datetime as dt
        dai = types.ModuleType('depthai')
        dai.__version__ = '3.0.0'
        log = {'ctrl': [], 'links': [], 'stopped': False, 'device_ip': None, 'tof_build': None}
        dai._log = log

        class CameraBoardSocket:
            CAM_A, CAM_B, CAM_C, AUTO = 'CAM_A', 'CAM_B', 'CAM_C', 'AUTO'

        class ImgFrame:
            class Type:
                BGR888i = 'BGR888i'

        class ToFConfig:
            class Profile:
                MID_RANGE = 'MID_RANGE'

        class ImageFiltersPresetMode:
            TOF_MID_RANGE = 'TOF_MID_RANGE'

        class MedianFilter:
            MEDIAN_OFF = 'off'

        class CameraControl:
            def __getattr__(self, name):
                return lambda *args: log['ctrl'].append((name, args))

        class Transformation:
            def getIntrinsicMatrix(self):
                return [[800.0, 0, 639.5], [0, 800.0, 399.5], [0, 0, 1]]

            def getDistortionCoefficients(self):
                return [0.01] + [0.0] * 13

        class Msg:
            seq = 0

            def __init__(self, arr):
                Msg.seq += 1
                self.arr, self.n = arr, Msg.seq

            def getCvFrame(self):
                return self.arr.copy()

            def getFrame(self):
                return self.arr.copy()

            def getSequenceNum(self):
                return self.n

            def getTimestamp(self, *a):
                return dt.timedelta(seconds=self.n / 10)

            def getExposureTime(self):
                return dt.timedelta(microseconds=8000)

            def getSensitivity(self):
                return 200

            def getColorTemperature(self):
                return 5000

            def getLensPosition(self):
                return 0

            def getTransformation(self):
                return Transformation()

        class Queue:
            """Bounded like a real queue: a message is ready only every other poll."""

            def __init__(self, producer=None):
                self.producer = producer
                self.ready = True

            def tryGet(self):
                if not self.producer:
                    return None
                self.ready = not self.ready
                return Msg(self.producer()) if not self.ready else None

            def send(self, ctrl):
                pass

        class Output:
            def __init__(self, producer):
                self.producer = producer

            def createOutputQueue(self, maxSize=4, blocking=False):
                return Queue(self.producer)

            def link(self, target):
                log['links'].append(target.name)

        class Input:
            def __init__(self, name):
                self.name = name

            def createInputQueue(self):
                return Queue()

        def depth_frame():
            d = np.full((480, 640), 650, np.uint16)
            d[0, :10] = 65535
            return d

        class CameraNode:
            def build(self, socket):
                self.socket = socket
                self.inputControl = Input('ctrl')
                return self

            def requestOutput(self, size, type=None, resizeMode=None, fps=None, enableUndistortion=None):
                w, h = size
                return Output(lambda: np.full((h, w, 3), 120, np.uint8))

        class ToFNode:
            depth = Output(depth_frame)
            amplitude = Output(lambda: np.full((480, 640), 300, np.uint16))

            if style == 'new':
                def build(self, *, boardSocket, profile, fps):
                    log['tof_build'] = ('new', boardSocket, profile, fps)
                    return self
            else:
                def build(self, socket, preset, fps, /):
                    log['tof_build'] = ('old', socket, preset, fps)
                    return self

            def getInitialConfig(self):
                return types.SimpleNamespace(enableOpticalCorrection=False, phaseUnwrappingLevel=4, median=None)

            def setInitialConfig(self, cfg):
                log['tof_cfg'] = vars(cfg)

        class ImageAlignNode:
            input = Input('align.input')
            inputAlignTo = Input('align.inputAlignTo')
            outputAligned = Output(lambda: np.full((400, 640), 640, np.uint16))

            def setRunOnHost(self, value):
                log['align_on_host'] = value

        class Calib:
            def getCameraIntrinsics(self, sock, w, h):
                return [[801.0, 0, 639.5], [0, 801.0, 399.5], [0, 0, 1]]

            def getDistortionCoefficients(self, sock):
                return [0.01] + [0.0] * 13

        class Device:
            def __init__(self, info=None):
                log['device_ip'] = getattr(info, 'ip', None)

            @staticmethod
            def getAllAvailableDevices():
                return [types.SimpleNamespace(name='fake', deviceId='X1', state='UNBOOTED')]

            def readCalibration(self):
                return Calib()

            def getDeviceId(self):
                return 'X1'

            def getConnectedCameraFeatures(self):
                return [types.SimpleNamespace(socket='CAM_A', sensorName='S5K33D', width=640, height=480, supportedTypes=['TOF'])]

            def close(self):
                log['closed'] = True

        class DeviceInfo:
            def __init__(self, ip):
                self.ip = ip

        class Pipeline:
            def __init__(self, device=None):
                self.device = device or Device()

            def create(self, cls):
                return cls()

            def start(self):
                log['started'] = True

            def isRunning(self):
                return True

            def stop(self):
                log['stopped'] = True

            def getDefaultDevice(self):
                return self.device

        dai.CameraBoardSocket, dai.ImgFrame, dai.ToFConfig = CameraBoardSocket, ImgFrame, ToFConfig
        dai.ImageFiltersPresetMode, dai.MedianFilter, dai.CameraControl = ImageFiltersPresetMode, MedianFilter, CameraControl
        dai.Device, dai.DeviceInfo, dai.Pipeline = Device, DeviceInfo, Pipeline
        dai.node = types.SimpleNamespace(Camera=CameraNode, ToF=ToFNode, ImageAlign=ImageAlignNode)
        return dai


@pytest.mark.parametrize('style', ['new', 'old'])
def test_oak_flow_with_fake_depthai_v3(monkeypatch, style):
    dai = _FakeDai.build(style)
    monkeypatch.setitem(sys.modules, 'depthai', dai)
    ccfg = {'type': 'oak', 'warmup_frames': 2, 'grab_frames': 1,
            'oak': {'ip': '192.0.2.50', 'tof_config': {'phaseUnwrappingLevel': 1}}}
    with OakCamera(ccfg) as cam:
        frame = cam.grab()
        assert frame.rgb.shape == (800, 1280, 3)
        assert frame.depth_mm.dtype == np.uint16 and frame.depth_mm[0, 0] == 0 and frame.depth_mm[100, 100] == 650
        assert frame.depth_aligned_mm.shape == (800, 1280) and frame.meta['aligned_resized_from'] == [400, 640]
        assert frame.amplitude is not None and frame.meta['exposure_us'] == pytest.approx(8000)
        intr = cam.intrinsics()
        assert intr['K'][0][0] == 800.0 and intr['K_eeprom'][0][0] == 801.0 and 'warning' not in intr
        assert intr['image_size'] == [1280, 800] and len(intr['dist']) == 14
        info = cam.info()
        assert info['depthai_version'] == '3.0.0' and info['cameras'][0]['sensor'] == 'S5K33D'
    log = dai._log
    assert log['device_ip'] == '192.0.2.50' and log['stopped']
    assert log['tof_build'][0] == style
    # only the configured ToFConfig attribute is changed, everything else keeps the DepthAI value
    assert log['tof_cfg'] == {'enableOpticalCorrection': False, 'phaseUnwrappingLevel': 1, 'median': None}
    assert 'align.input' in log['links'] and 'align.inputAlignTo' in log['links']
    assert ('setAutoExposureLock', (True,)) in log['ctrl'] and ('setAutoWhiteBalanceLock', (True,)) in log['ctrl']
    dai._log['ctrl'].clear()
    manual = {'type': 'oak', 'warmup_frames': 1, 'exposure_us': 8000, 'iso': 200, 'white_balance_k': 5000}
    with OakCamera(manual):
        pass
    assert ('setManualExposure', (8000, 200)) in log['ctrl'] and ('setManualWhiteBalance', (5000,)) in log['ctrl']
    assert not any(name.endswith('Lock') for name, _ in log['ctrl'])


def test_make_camera_types(tmp_path):
    assert isinstance(make_camera({'camera': {'type': 'files', 'files': {'dir': str(tmp_path)}}}), FilesCamera)
    assert isinstance(make_camera({'camera': {'type': 'oak'}}), OakCamera)
    sc = SyntheticCamera(camera_model(), Plane.horizontal(0.0), lambda: [])
    assert make_camera({'camera': {'type': 'synthetic'}}, synthetic=sc) is sc
    with pytest.raises(CameraError):
        make_camera({'camera': {'type': 'synthetic'}})
    with pytest.raises(CameraError):
        make_camera({'camera': {'type': 'kinect'}})


# ----------------------------------------------------------------------------- CLI
def _write_cfg(path: Path, image_dir: Path) -> Path:
    path.write_text(f'camera:\n  type: files\n  files:\n    dir: {image_dir}\n', encoding='utf-8')
    return path


def _run(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / 'capture' / 'capture.py'), *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


def test_capture_cli_saves_good_frame_and_rejects_moved_camera(tmp_path):
    tex = textured(seed=9)
    good_dir, moved_dir = tmp_path / 'good', tmp_path / 'moved'
    good_dir.mkdir()
    moved_dir.mkdir()
    cv2.imwrite(str(good_dir / 'img.png'), noisy(tex, 1))
    cv2.imwrite(str(moved_dir / 'img.png'), noisy(shifted(tex, 3, 0), 2))
    cfg_good = _write_cfg(tmp_path / 'good.yaml', good_dir)
    cfg_moved = _write_cfg(tmp_path / 'moved.yaml', moved_dir)

    r = _run('--config', cfg_good, '--out', tmp_path / 'out1')
    assert r.returncode == 0, r.stdout + r.stderr
    assert (tmp_path / 'out1' / 'rgb.png').exists()
    assert json.loads((tmp_path / 'out1' / 'frame_meta.json').read_text())['quality']['ok'] is True

    r = _run('--config', cfg_moved, '--out', tmp_path / 'out2', '--reference', tmp_path / 'out1' / 'rgb.png')
    assert r.returncode == 2, r.stdout + r.stderr
    assert 'posunulo' in r.stdout
    assert not (tmp_path / 'out2' / 'rgb.png').exists()

    r = _run('--config', cfg_moved, '--out', tmp_path / 'out3', '--reference', tmp_path / 'out1' / 'rgb.png', '--force')
    assert r.returncode == 2
    meta = json.loads((tmp_path / 'out3' / 'frame_meta.json').read_text())
    assert meta['forced'] is True and meta['quality']['camera_moved'] is True

    r = _run('--config', cfg_good, '--out', tmp_path / 'out1')      # never overwrites
    assert r.returncode == 1 and 'nic se nepřepisuje' in r.stdout

    r = _run('--config', cfg_good, '--selftest')
    assert r.returncode == 0, r.stdout + r.stderr
