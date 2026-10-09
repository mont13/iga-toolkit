"""Camera backends: OAK-D (DepthAI v3), any OpenCV camera, a directory of images.

All backends return capture.frames.Frame (rgb in BGR order). intrinsics() returns
{"schema": "iga-toolkit/intrinsics/v1", "K", "dist", "image_size", "source", ...} or None.

The OAK code uses the DepthAI v3 API for an OAK-D SR PoE (ToF on CAM_A, colour cameras
CAM_B/CAM_C) and tries newer/older signatures in turn, because the v3 API changed between
minor versions. ToF settings are DepthAI defaults unless camera.oak.tof_config lists
ToFConfig attributes to set. It has NOT been run on hardware.
"""
from __future__ import annotations

import datetime as _dt
import re
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from capture.frames import Frame, load_frame
from common.util import mono, read_json, utc_now
from geometry.camera import INTRINSICS_SCHEMA

IMAGE_SUFFIXES = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
OAK_DEFAULTS: dict[str, Any] = {
    'ip': None, 'rgb_socket': 'CAM_B', 'rgb_size': [1280, 800], 'fps': 10, 'tof': True,
    'tof_socket': 'CAM_A', 'align_depth': True, 'align_on_host': True, 'undistort': False,
    'tof_preset': 'TOF_MID_RANGE', 'tof_profile': 'MID_RANGE', 'tof_config': {},
    'frame_timeout_s': 5.0,
}


class CameraError(RuntimeError):
    """Camera problem with a Czech message for the operator."""


def intrinsics_record(K, dist, size, source: str, **extra) -> dict:
    return {'schema': INTRINSICS_SCHEMA, 'K': np.asarray(K, dtype=float).reshape(3, 3).tolist(),
            'dist': [float(v) for v in np.asarray(dist if dist is not None else [], dtype=float).ravel()],
            'image_size': [int(size[0]), int(size[1])], 'source': source, **extra}


class Camera:
    kind = 'base'

    def __init__(self, ccfg: dict | None = None):
        self.ccfg = dict(ccfg or {})
        self.opened = False

    def open(self) -> 'Camera':
        self.opened = True
        return self

    def close(self) -> None:
        self.opened = False

    def grab(self) -> Frame:
        raise NotImplementedError

    def intrinsics(self) -> dict | None:
        return None

    def info(self) -> dict:
        return {'kind': self.kind}

    def __enter__(self) -> 'Camera':
        if not self.opened:
            self.open()
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


# --------------------------------------------------------------------------- OpenCV
class OpenCVCamera(Camera):
    """Any camera OpenCV can open (USB/UVC index, file or stream URL).

    Exposure: if camera.exposure_us is set, manual exposure is requested. For V4L2 the value is
    exposure_time_absolute in 100 us units (exposure_us / 100); other backends differ, so
    camera.opencv.exposure_raw can pass a backend-specific value directly. Read-back values
    are stored in every frame's meta - check them, not the request.
    """
    kind = 'opencv'

    def __init__(self, ccfg: dict | None = None):
        super().__init__(ccfg)
        self.o = dict(self.ccfg.get('opencv') or {})
        self.source = self.o.get('url') or self.o.get('index', 0)
        self.cap = None
        self.settings: dict[str, Any] = {}

    def open(self) -> 'OpenCVCamera':
        backend = self.o.get('backend')
        cap = cv2.VideoCapture(self.source, getattr(cv2, 'CAP_' + str(backend).upper())) if backend else cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise CameraError(f'Kameru "{self.source}" se nepodařilo otevřít (OpenCV). Zkontroluj kabel, '
                              'číslo kamery camera.opencv.index nebo adresu camera.opencv.url.')
        requested: dict[str, Any] = {}
        if self.o.get('fourcc'):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(self.o['fourcc'])[:4]))
            requested['fourcc'] = self.o['fourcc']
        if self.o.get('width') and self.o.get('height'):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.o['width']))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.o['height']))
            requested['size'] = [int(self.o['width']), int(self.o['height'])]
        if self.o.get('autofocus') is False:
            requested['autofocus_off'] = bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 0))
        if self.o.get('focus') is not None:
            requested['focus'] = bool(cap.set(cv2.CAP_PROP_FOCUS, float(self.o['focus'])))
        exp_us, raw = self.ccfg.get('exposure_us'), self.o.get('exposure_raw')
        if exp_us is not None or raw is not None:
            manual = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(self.o.get('auto_exposure_manual_value', 1)))
            if not manual:
                manual = cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            value = float(raw) if raw is not None else float(exp_us) / 100.0
            requested['manual_exposure'] = bool(manual)
            requested['exposure_set'] = bool(cap.set(cv2.CAP_PROP_EXPOSURE, value))
            requested['exposure_value'] = value
        if self.ccfg.get('white_balance_k'):
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            requested['wb_set'] = bool(cap.set(cv2.CAP_PROP_WB_TEMPERATURE, float(self.ccfg['white_balance_k'])))
        if self.o.get('gain') is not None:
            requested['gain_set'] = bool(cap.set(cv2.CAP_PROP_GAIN, float(self.o['gain'])))
        if self.ccfg.get('iso'):
            requested['iso_ignored'] = 'ISO nemá u OpenCV kamer obecný význam; použij camera.opencv.gain'
        self.cap = cap
        frame = None
        for _ in range(max(1, int(self.ccfg.get('warmup_frames', 20)))):
            ok, img = cap.read()
            if ok and img is not None:
                frame = img
        if frame is None:
            self.close()
            raise CameraError(f'Kamera "{self.source}" se otevřela, ale nevrací obraz.')
        props = {'width': cv2.CAP_PROP_FRAME_WIDTH, 'height': cv2.CAP_PROP_FRAME_HEIGHT, 'fps': cv2.CAP_PROP_FPS,
                 'auto_exposure': cv2.CAP_PROP_AUTO_EXPOSURE, 'exposure': cv2.CAP_PROP_EXPOSURE,
                 'autofocus': cv2.CAP_PROP_AUTOFOCUS, 'focus': cv2.CAP_PROP_FOCUS, 'gain': cv2.CAP_PROP_GAIN,
                 'wb_temperature': cv2.CAP_PROP_WB_TEMPERATURE}
        readback = {k: float(cap.get(v)) for k, v in props.items()}
        actual = [int(frame.shape[1]), int(frame.shape[0])]
        self.settings = {'requested': requested, 'readback': readback, 'actual_size': actual,
                         'backend': cap.getBackendName() if hasattr(cap, 'getBackendName') else None}
        if requested.get('size') and requested['size'] != actual:
            self.settings['size_mismatch'] = (f'požadováno {requested["size"]}, kamera dává {actual}; '
                                              'parametry kamery musí odpovídat skutečnému rozlišení')
        self.opened = True
        return self

    def grab(self) -> Frame:
        if self.cap is None:
            raise CameraError('Kamera není otevřená.')
        frame = None
        for _ in range(max(1, int(self.ccfg.get('grab_frames', 3)))):
            ok, img = self.cap.read()
            if ok and img is not None:
                frame = img
        if frame is None:
            raise CameraError(f'Kamera "{self.source}" nevrátila snímek.')
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        return Frame(rgb=frame, t_utc=utc_now(), t_mono=mono(),
                     meta={'camera': 'opencv', 'source': str(self.source), **self.settings})

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.opened = False

    def info(self) -> dict:
        return {'kind': self.kind, 'source': str(self.source), **self.settings}


# --------------------------------------------------------------------------- OAK (DepthAI v3)
def import_depthai():
    try:
        import depthai as dai  # noqa: WPS433 (lazy on purpose: optional dependency)
    except ImportError as exc:
        raise CameraError('Chybí Python balíček depthai, OAK kameru bez něj nejde použít. Nainstaluj ho příkazem '
                          'pip install "depthai>=3", nebo pro jinou kameru nastav camera.type: opencv.') from exc
    version = str(getattr(dai, '__version__', '0'))
    match = re.match(r'(\d+)', version)
    if not match or int(match.group(1)) < 3:
        raise CameraError(f'Nainstalovaná DepthAI {version} je stará; nástroj potřebuje DepthAI v3 '
                          '(pip install "depthai>=3").')
    return dai


def _seconds(td) -> float | None:
    if td is None:
        return None
    if isinstance(td, _dt.timedelta):
        return td.total_seconds()
    try:
        return float(td)
    except (TypeError, ValueError):
        return None


def _call(obj, name: str, *args):
    fn = getattr(obj, name, None)
    if fn is None:
        return None
    try:
        return fn(*args)
    except Exception:  # noqa: BLE001 - optional metadata only
        return None


class OakCamera(Camera):
    """OAK-D SR PoE: colour camera (CAM_B) + ToF (CAM_A) depth/amplitude (+ depth aligned to RGB)."""
    kind = 'oak'

    def __init__(self, ccfg: dict | None = None):
        super().__init__(ccfg)
        self.o = {**OAK_DEFAULTS, **(self.ccfg.get('oak') or {})}
        self.dai = None
        self.pipeline = None
        self.device = None
        self.q: dict[str, Any] = {}
        self.variants: dict[str, Any] = {}
        self.exposure_mode: dict[str, Any] = {}
        self._intrinsics: dict | None = None
        self._rgb_socket = None

    # -- helpers ---------------------------------------------------------------
    def _socket(self, name: str):
        sock = getattr(self.dai.CameraBoardSocket, str(name), None)
        if sock is None:
            raise CameraError(f'Neznámý socket kamery "{name}" (očekávám CAM_A, CAM_B, CAM_C).')
        return sock

    def _request_rgb(self, cam, size, fps):
        dai = self.dai
        img_type = getattr(getattr(dai, 'ImgFrame', None), 'Type', None)
        bgr = getattr(img_type, 'BGR888i', None) if img_type is not None else None
        undistort = bool(self.o.get('undistort', False))
        candidates = []
        if bgr is not None:
            candidates.append({'type': bgr, 'fps': fps, 'enableUndistortion': undistort})
        candidates += [{'fps': fps, 'enableUndistortion': undistort}, {'fps': fps}, {}]
        errors = []
        for kwargs in candidates:
            try:
                out = cam.requestOutput(tuple(size), **kwargs)
                self.variants['rgb_request'] = {k: (str(v) if k == 'type' else v) for k, v in kwargs.items()}
                return out
            except TypeError as exc:
                errors.append(str(exc).splitlines()[0])
        raise CameraError('Barevný výstup OAK se nepodařilo vyžádat (Camera.requestOutput): ' + ' | '.join(errors))

    def _build_tof(self, pipeline, fps):
        dai = self.dai
        sock = self._socket(self.o['tof_socket'])
        tof = pipeline.create(dai.node.ToF)
        errors = []
        profile_enum = getattr(getattr(dai, 'ToFConfig', None), 'Profile', None)
        preset_enum = getattr(dai, 'ImageFiltersPresetMode', None)
        attempts = []
        if preset_enum is not None and hasattr(preset_enum, str(self.o['tof_preset'])):
            attempts.append(('build(socket, preset, fps)',
                             lambda: tof.build(sock, getattr(preset_enum, str(self.o['tof_preset'])), float(fps))))
        if profile_enum is not None and hasattr(profile_enum, str(self.o['tof_profile'])):
            attempts.append(('build(boardSocket=, profile=, fps=)',
                             lambda: tof.build(boardSocket=sock, profile=getattr(profile_enum, str(self.o['tof_profile'])),
                                               fps=float(fps))))
        attempts += [('build(socket)', lambda: tof.build(sock)), ('build()', lambda: tof.build())]
        for label, fn in attempts:
            try:
                built = fn()
                self.variants['tof_build'] = label
                return built if built is not None else tof
            except TypeError as exc:
                errors.append(f'{label}: {str(exc).splitlines()[0]}')
        raise CameraError('ToF uzel OAK se nepodařilo sestavit: ' + ' | '.join(errors))

    def _configure_tof(self, tof) -> None:
        """Set the ToFConfig attributes listed in camera.oak.tof_config; nothing else (DepthAI defaults)."""
        wanted = dict(self.o.get('tof_config') or {})
        if not wanted or not hasattr(tof, 'getInitialConfig'):
            return
        try:
            cfg = tof.getInitialConfig()
        except Exception:  # noqa: BLE001
            return
        applied = {}
        for name, value in wanted.items():
            if hasattr(cfg, name):
                setattr(cfg, name, value)
                applied[name] = value
            else:
                self.variants.setdefault('tof_config_unknown', []).append(name)
        try:
            tof.setInitialConfig(cfg)
            self.variants['tof_config'] = applied
        except Exception as exc:  # noqa: BLE001
            self.variants['tof_config_error'] = str(exc)

    def _wait(self, name: str, timeout: float | None = None):
        queue = self.q.get(name)
        if queue is None:
            return None
        deadline = time.monotonic() + (timeout if timeout is not None else float(self.o['frame_timeout_s']))
        while time.monotonic() < deadline:
            if self.pipeline is not None and hasattr(self.pipeline, 'isRunning') and not self.pipeline.isRunning():
                raise CameraError('Pipeline OAK přestala běžet (pád zařízení? zkontroluj PoE napájení a teplotu).')
            msg = queue.tryGet()
            if msg is not None:
                return msg
            time.sleep(0.002)
        return None

    def _drain(self) -> None:
        """Drop queued (older) messages so the next frames are captured after this call."""
        for queue in self.q.values():
            if queue is None or not hasattr(queue, 'tryGet'):
                continue
            for _ in range(64):            # queues hold <= 4 messages; bound the loop anyway
                if queue.tryGet() is None:
                    break

    def _send_control(self, **settings) -> None:
        ctrl = self.dai.CameraControl()
        for name, args in settings.items():
            getattr(ctrl, name)(*args)
        self.q['ctrl'].send(ctrl)

    # -- lifecycle ----------------------------------------------------------------
    def open(self) -> 'OakCamera':
        self.dai = dai = import_depthai()
        ip = self.o.get('ip')
        try:
            if ip:
                device = dai.Device(dai.DeviceInfo(str(ip)))
                pipeline = dai.Pipeline(device)
            else:
                if hasattr(dai.Device, 'getAllAvailableDevices') and not dai.Device.getAllAvailableDevices():
                    raise CameraError('Nenašel jsem žádnou OAK kameru. Zkontroluj PoE napájení a kabel, případně '
                                      'zadej IP kamery do camera.oak.ip.')
                pipeline = dai.Pipeline()
        except CameraError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CameraError(f'OAK se nepodařilo připojit ({ip or "automatické hledání"}): {exc}. '
                              'Zkontroluj PoE napájení, kabel a IP (camera.oak.ip).') from exc
        try:
            fps = float(self.o['fps'])
            size = [int(v) for v in self.o['rgb_size']]
            self._rgb_socket = self._socket(self.o['rgb_socket'])
            cam = pipeline.create(dai.node.Camera).build(self._rgb_socket)
            rgb_out = self._request_rgb(cam, size, fps)
            self.q['rgb'] = rgb_out.createOutputQueue(maxSize=4, blocking=False)
            self.q['ctrl'] = cam.inputControl.createInputQueue()
            if self.o.get('tof'):
                tof = self._build_tof(pipeline, fps)
                self._configure_tof(tof)
                self.q['depth'] = tof.depth.createOutputQueue(maxSize=4, blocking=False)
                if hasattr(tof, 'amplitude'):
                    self.q['amplitude'] = tof.amplitude.createOutputQueue(maxSize=4, blocking=False)
                if self.o.get('align_depth'):
                    align = pipeline.create(dai.node.ImageAlign)
                    if hasattr(align, 'setRunOnHost'):
                        align.setRunOnHost(bool(self.o.get('align_on_host', True)))
                    tof.depth.link(align.input)
                    rgb_out.link(align.inputAlignTo)
                    self.q['aligned'] = align.outputAligned.createOutputQueue(maxSize=4, blocking=False)
            pipeline.start()
        except CameraError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CameraError(f'Pipeline OAK se nepodařilo sestavit/spustit: {exc}') from exc
        self.pipeline = pipeline
        self.device = pipeline.getDefaultDevice() if hasattr(pipeline, 'getDefaultDevice') else None
        # Exposure / white balance: manual values if configured, else auto and lock after warm-up.
        exp_us, iso, wb = self.ccfg.get('exposure_us'), self.ccfg.get('iso'), self.ccfg.get('white_balance_k')
        manual: dict[str, Any] = {}
        if exp_us:
            manual['setManualExposure'] = (int(exp_us), int(iso or 400))
        if wb:
            manual['setManualWhiteBalance'] = (int(wb),)
        if manual:
            self._send_control(**manual)
        warm = 0
        for _ in range(max(1, int(self.ccfg.get('warmup_frames', 20)))):
            if self._wait('rgb') is not None:
                warm += 1
        if warm == 0:
            self.close()
            raise CameraError('OAK nevrací barevné snímky (zahřívání skončilo bez jediného snímku).')
        lock: dict[str, Any] = {}
        if not exp_us:
            lock['setAutoExposureLock'] = (True,)
        if not wb:
            lock['setAutoWhiteBalanceLock'] = (True,)
        if lock:
            self._send_control(**lock)
            for _ in range(3):
                self._wait('rgb', 1.0)
        self.exposure_mode = {'exposure': 'manual' if exp_us else 'auto, zamčeno po zahřátí',
                              'white_balance': 'manual' if wb else 'auto, zamčeno po zahřátí',
                              'requested': {k: list(v) for k, v in manual.items()}, 'warmup_frames': warm}
        self.opened = True
        return self

    def grab(self) -> Frame:
        if self.pipeline is None:
            raise CameraError('OAK není otevřená.')
        self._drain()
        msg = None
        for _ in range(max(1, int(self.ccfg.get('grab_frames', 3)))):
            got = self._wait('rgb')
            if got is not None:
                msg = got
        if msg is None:
            raise CameraError('OAK nevrátila barevný snímek včas.')
        rgb = msg.getCvFrame()
        if rgb.ndim == 2:
            rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2BGR)
        meta: dict[str, Any] = {'camera': 'oak', 'rgb_socket': str(self.o['rgb_socket']),
                                'rgb_sequence': _call(msg, 'getSequenceNum'),
                                'rgb_timestamp_s': _seconds(_call(msg, 'getTimestamp')),
                                'exposure_us': (lambda s: None if s is None else s * 1e6)(_seconds(_call(msg, 'getExposureTime'))),
                                'iso': _call(msg, 'getSensitivity'), 'color_temperature_k': _call(msg, 'getColorTemperature'),
                                'lens_position': _call(msg, 'getLensPosition'), 'exposure_mode': self.exposure_mode,
                                'variants': self.variants}
        if self._intrinsics is None:
            self._intrinsics = self._read_intrinsics(msg, rgb.shape[1], rgb.shape[0])
        depth = amp = aligned = None
        if 'depth' in self.q:
            dmsg = self._wait('depth')
            if dmsg is not None:
                depth = np.asarray(dmsg.getFrame()).astype(np.uint16, copy=True)
                depth[depth == 65535] = 0
                meta['depth_sequence'] = _call(dmsg, 'getSequenceNum')
                meta['depth_timestamp_s'] = _seconds(_call(dmsg, 'getTimestamp'))
            else:
                meta['depth_missing'] = 'ToF hloubka nepřišla včas'
        if 'amplitude' in self.q:
            amsg = self._wait('amplitude', 1.0)
            if amsg is not None:
                amp = np.asarray(amsg.getFrame()).copy()
                meta['amplitude_sequence'] = _call(amsg, 'getSequenceNum')
        if 'aligned' in self.q:
            almsg = self._wait('aligned')
            if almsg is not None:
                aligned = np.asarray(almsg.getFrame()).astype(np.uint16, copy=True)
                aligned[aligned == 65535] = 0
                meta['aligned_timestamp_s'] = _seconds(_call(almsg, 'getTimestamp'))
                if aligned.shape[:2] != rgb.shape[:2]:
                    meta['aligned_resized_from'] = list(aligned.shape[:2])
                    aligned = cv2.resize(aligned, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
            else:
                meta['aligned_missing'] = 'zarovnaná hloubka nepřišla včas'
        return Frame(rgb=rgb, depth_mm=depth, depth_aligned_mm=aligned, amplitude=amp,
                     t_utc=utc_now(), t_mono=mono(), meta=meta)

    def _read_intrinsics(self, msg, width: int, height: int) -> dict | None:
        rec: dict[str, Any] = {}
        tr = _call(msg, 'getTransformation')
        if tr is not None:
            K = _call(tr, 'getIntrinsicMatrix')
            dist = _call(tr, 'getDistortionCoefficients')
            if K is not None:
                rec['K_transformation'] = np.asarray(K, float).tolist()
                rec['dist_transformation'] = [float(v) for v in (dist or [])]
        if self.device is not None:
            calib = _call(self.device, 'readCalibration')
            if calib is not None:
                K = _call(calib, 'getCameraIntrinsics', self._rgb_socket, int(width), int(height))
                dist = _call(calib, 'getDistortionCoefficients', self._rgb_socket)
                if K is not None:
                    rec['K_eeprom'] = np.asarray(K, float).tolist()
                    rec['dist_eeprom'] = [float(v) for v in (dist or [])]
        if 'K_transformation' in rec:
            K, dist, method = rec['K_transformation'], rec['dist_transformation'], 'ImgFrame.getTransformation'
        elif 'K_eeprom' in rec:
            K, dist, method = rec['K_eeprom'], rec['dist_eeprom'], 'readCalibration().getCameraIntrinsics'
        else:
            return None
        if 'K_transformation' in rec and 'K_eeprom' in rec:
            fx_t, fx_e = rec['K_transformation'][0][0], rec['K_eeprom'][0][0]
            if fx_e and abs(fx_t - fx_e) / fx_e > 0.01:
                rec['warning'] = (f'fx z transformace snímku ({fx_t:.2f}) a z EEPROM ({fx_e:.2f}) se liší o více než 1 %; '
                                  'ověř šachovnicí (calib/intrinsics.py)')
        return intrinsics_record(K, dist, (width, height), 'oak_eeprom', socket=str(self.o['rgb_socket']),
                                 method=method, undistorted_output=bool(self.o.get('undistort', False)), **rec)

    def intrinsics(self) -> dict | None:
        if self._intrinsics is None and self.pipeline is not None:
            try:
                self.grab()
            except CameraError:
                return None
        return self._intrinsics

    def info(self) -> dict:
        out: dict[str, Any] = {'kind': self.kind, 'oak': {k: self.o[k] for k in ('ip', 'rgb_socket', 'rgb_size', 'fps', 'tof',
                                                                                   'tof_socket', 'align_depth')}}
        if self.dai is not None:
            out['depthai_version'] = getattr(self.dai, '__version__', None)
        dev = self.device
        if dev is not None:
            out['device_id'] = _call(dev, 'getDeviceId') or _call(dev, 'getMxId')
            out['product_name'] = _call(dev, 'getProductName') or _call(dev, 'getDeviceName')
            feats = _call(dev, 'getConnectedCameraFeatures') or []
            out['cameras'] = [{'socket': str(getattr(f, 'socket', '')), 'sensor': getattr(f, 'sensorName', None),
                               'width': getattr(f, 'width', None), 'height': getattr(f, 'height', None),
                               'types': [str(t) for t in getattr(f, 'supportedTypes', [])]} for f in feats]
        out['variants'] = self.variants
        out['exposure_mode'] = self.exposure_mode
        return out

    def close(self) -> None:
        if self.pipeline is not None:
            _call(self.pipeline, 'stop')
        if self.device is not None:
            _call(self.device, 'close')
        self.pipeline = None
        self.device = None
        self.q = {}
        self.opened = False


# --------------------------------------------------------------------------- directory replay
class FilesCamera(Camera):
    """Frames from a directory: sub-directories with rgb.png (saved frames) or plain image files, in order."""
    kind = 'files'

    def __init__(self, ccfg: dict | None = None, directory: str | Path | None = None, loop: bool | None = None):
        super().__init__(ccfg)
        f = dict(self.ccfg.get('files') or {})
        d = directory or f.get('dir')
        if not d:
            raise CameraError('camera.files.dir (adresář se snímky) není vyplněný.')
        self.dir = Path(d)
        self.loop = bool(f.get('loop', False) if loop is None else loop)
        self.items: list[tuple[str, Path]] = []
        self.index = 0

    def open(self) -> 'FilesCamera':
        if not self.dir.is_dir():
            raise CameraError(f'Adresář se snímky {self.dir} neexistuje.')
        frames = sorted(p for p in self.dir.iterdir() if p.is_dir() and (p / 'rgb.png').exists())
        if frames:
            self.items = [('frame', p) for p in frames]
        else:
            images = sorted(p for p in self.dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                            and not p.name.startswith(('depth', 'amplitude', '.')))
            self.items = [('image', p) for p in images]
        if not self.items:
            raise CameraError(f'V adresáři {self.dir} nejsou žádné snímky.')
        self.index = 0
        self.opened = True
        return self

    def grab(self) -> Frame:
        if not self.items:
            raise CameraError('Kamera ze souborů není otevřená.')
        if self.index >= len(self.items):
            if not self.loop:
                raise CameraError(f'Došly snímky v adresáři {self.dir} ({len(self.items)}).')
            self.index = 0
        kind, path = self.items[self.index]
        self.index += 1
        if kind == 'frame':
            frame = load_frame(path)
            frame.meta = {**frame.meta, 'camera': 'files', 'source': str(path), 'replay_utc': utc_now()}
            if not frame.t_utc:
                frame.t_utc = utc_now()
            frame.t_mono = mono()
            return frame
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise CameraError(f'Snímek {path} nejde přečíst.')
        return Frame(rgb=img, t_utc=utc_now(), t_mono=mono(), meta={'camera': 'files', 'source': str(path)})

    def intrinsics(self) -> dict | None:
        path = self.dir / 'intrinsics.json'
        return read_json(path) if path.exists() else None

    def info(self) -> dict:
        return {'kind': self.kind, 'dir': str(self.dir), 'items': len(self.items), 'loop': self.loop}


def make_camera(cfg: dict, synthetic: Any = None) -> Camera:
    """Camera from the full config (or its 'camera' section). synthetic: SyntheticCamera instance or factory."""
    ccfg = cfg.get('camera', cfg) if isinstance(cfg, dict) else {}
    kind = ccfg.get('type', 'oak')
    if kind == 'synthetic':
        if synthetic is None:
            raise CameraError('camera.type: synthetic je jen pro testy a vyžaduje předanou syntetickou kameru.')
        return synthetic if isinstance(synthetic, Camera) else synthetic(ccfg)
    if kind == 'oak':
        return OakCamera(ccfg)
    if kind == 'opencv':
        return OpenCVCamera(ccfg)
    if kind == 'files':
        return FilesCamera(ccfg)
    raise CameraError(f'Neznámý typ kamery camera.type = {kind!r} (oak, opencv, files, synthetic).')
