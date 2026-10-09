"""One configuration file for the whole lab day (YAML or JSON).

Values from the file are merged onto DEFAULTS. Hard safety caps are enforced
here (a config cannot raise them) and again at every motion command.
Relative paths are resolved against the toolkit root directory.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from common.util import TOOLKIT_ROOT, sha256_file

# Hard caps from the measurement plan (section 4.5) and the A7 task.
HARD_CAPS = {
    'collect_speed_mps': 0.25,     # collection, transfer: at most 0.25 m/s
    'approach_speed_mps': 0.10,    # approach above object: at most 0.1 m/s
    'calibration_speed_mps': 0.10,
    'min_separation_m': 0.10,      # placements at least 100 mm apart (minimum)
    'min_transfer_clearance_m': 0.10,  # transfer at least 100 mm above the tallest object
}

DEFAULTS: dict[str, Any] = {
    'session_root': 'data',
    'robot': {
        'transport': 'socket',          # socket (lab) | docker_exec (URSim container over ssh) | mock (offline tests)
        'host': None,                   # UR controller IP - fill in on site
        'rtde_port': 30004,
        'script_port': 30002,
        'dashboard_port': 29999,
        'rtde_frequency_hz': 125.0,
        'registers': {'token': 44, 'gripper': 45, 'aux': 46},  # RTDE output int registers (24-47) used by our programs
        'allowed_safety_modes': [1, 2],  # 1 NORMAL, 2 REDUCED
        'require_remote_control': True,
        'model': None,                  # e.g. UR5e (written to logs; confirm on site)
        'serial': None,
        'home_q_rad': None,             # joint configuration of HOME (out of camera view), 6 values
        'ready_q_rad': None,            # joint configuration of READY: above the workspace, tool down, safe height
        'kinematics': None,             # UR5e | UR3e | UR10e | UR16e | UR3 | UR5 | UR10 (nominal DH for movej checks)
        'tool_down_rotvec': [math.pi, 0.0, 0.0],
        'yaw_limits_deg': [-90.0, 90.0],
        'max_tilt_deg': 5.0,
        'position_tolerance_m': 0.002,  # actual vs commanded TCP after a motion
        'motion_timeout_margin_s': 10.0,
        'docker': {                     # only for transport docker_exec (isolated URSim container)
            'ssh': None,
            'container_id': None,
            'container_name': None,
            'image': None,
            'owner_label': None,
            'robot_model_env': None,
            'controller_sha256': None,
        },
    },
    'tcp': {
        'pointer_expected_m': None,     # [x,y,z] TCP offset of the calibration pointer (from pendant) or null
        'gripper_expected_m': None,     # [x,y,z] TCP offset of the gripper (from pendant) or null
        'tolerance_m': 0.001,           # xyz of the active TCP vs the expected tool (rotation: 1 deg)
        'allow_zero_tcp': False,        # URSim only: identity TCP (flange)
    },
    'table': {'z_m': None},             # fallback table height if the calibration has no measured table plane
    'workspace': {'x_m': None, 'y_m': None, 'edge_margin_m': 0.06},
    'safety': {
        'motion_box_m': {'x': None, 'y': None, 'z': None},  # every Cartesian target must be inside
        'min_tcp_above_table_m': 0.015,
        'max_observed_speed_factor': 1.10,  # abort if RTDE shows TCP speed above cap * factor
    },
    'motion': {
        'speed_mps': 0.20,
        'speed_near_mps': 0.05,
        'accel_mps2': 0.5,
        'joint_speed_rad_s': 0.20,
        'joint_accel_rad_s2': 0.5,
        'max_reach_m': 1.10,            # robot reach + tool, bounds TCP speed of joint moves
        'transfer_clearance_m': 0.10,
        'near_height_m': 0.03,          # last part of descent at speed_near
        'place_release_above_m': 0.002,
        'settle_s': 0.5,
        'first_layouts_speed_factor': 0.5,
        'confirm_first_layouts': 2,
        'place_order': 'far_from_base_first',
    },
    'gripper': {
        'type': 'robotiq_2f140_xmlrpc',  # robotiq_2f140_xmlrpc | mock
        'xmlrpc_url': 'http://127.0.0.1:63353',
        'slave_id': 9,
        'limits': [100, 0, 0, 50, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # as in the gripper driver template
        'speed_pct': 50,
        'force_pct': 30,
        'open_pct': 0,
        'close_pct': 100,
        'timeout_s': 15.0,
        'activation_wait_s': 3.0,
        'closing_axis_deg': 0.0,        # angle of the finger closing axis to the TCP x axis
        'finger_thickness_m': 0.02,
        'finger_width_m': 0.04,
        'finger_length_m': 0.06,
        'body_radius_m': 0.09,
        'opening_margin_m': 0.015,
        'max_opening_m': 0.14,
        'collision_margin_m': 0.008,
        'object_detected_flags': [2],     # Robotiq gOBJ after a CLOSE: 2 = stopped on an object, 3 = closed empty
    },
    'objects': [],
    'parking': {'slots_xy_m': []},
    'centering': {'every_n_layouts': 10, 'insert_xy_m': None},
    'sampling': {
        'seed': 20261023,
        'min_separation_m': 0.10,
        'max_tries': 4000,
        'occlusion_share': 0.33,
        'occlusion_min': 0.15,
        'occlusion_max': 0.60,
        'min_visible_px': 300,
        'image_margin_px': 10,
    },
    'sessions': {
        'S1': {'layouts': 50, 'absent': 10},
        'S2': {'layouts': 10, 'absent': 2},   # 9 Oct 2026: absent objects in S2 so the zero-shot threshold can be chosen there
        'S3': {'layouts': 40, 'absent': 10},
    },
    'camera': {
        'type': 'oak',                  # oak | opencv | synthetic | files
        'oak': {
            'ip': None,
            'rgb_socket': 'CAM_B',
            'rgb_size': [1280, 800],
            'fps': 10,
            'tof': True,
            'tof_socket': 'CAM_A',
            'align_depth': True,
        },
        'opencv': {'index': 0, 'width': 1920, 'height': 1080, 'fourcc': None, 'autofocus': False},
        'files': {'dir': None},
        'synthetic': {},
        'exposure_us': None,
        'iso': None,
        'white_balance_k': None,
        'warmup_frames': 20,
        'grab_frames': 3,
    },
    'intrinsics_file': None,
    'calibration_file': None,
    'quality': {
        'min_laplacian_var': 20.0,
        'min_sharpness_ratio': 0.6,
        'max_saturated_fraction': 0.01,
        'max_dark_fraction': 0.30,
        'mean_range': [30.0, 225.0],
        'max_background_shift_px': 1.0,
        'min_shift_ncc_gain': 0.0005,   # a shift counts only if undoing it makes the background more similar
        'definite_shift_px': 3.0,       # ... or if it is this large
        'min_background_ncc': 0.85,
        'retries': 3,
    },
    'blob_check': {
        'min_fraction': 0.30,
        'max_chroma_dist': 18.0,
        'max_lightness_dist': 70.0,
        'min_visible_px': 40,
        'erode_px': 2,
    },
    'calibration': {
        'speed_mps': 0.05,
        'accel_mps2': 0.2,
        'points_xyz_m': None,           # 8 pointer-tip positions; null = generated from the workspace
        'check_points_xyz_m': None,     # 2 check positions; null = generated
        'low_above_table_m': 0.02,     # pointer tip 2 cm above the table (>= safety minimum)
        'high_above_table_m': 0.10,
        'approach_above_m': 0.05,
        'gate_rms_px': 1.5,
        'gate_check_mm': 2.0,
        'table_points_min': 3,
    },
    'approach': {
        'speed_mps': 0.10,
        'accel_mps2': 0.3,
        'hover_above_top_m': 0.10,
        'tracking_tolerance_mm': 2.0,
        'success_threshold_mm': 10.0,
    },
    'prompt': {
        'template': ('Where is the $name (object_id "$object_id") in this $width x $height image? '
                     'Reply with JSON only: {"object_id": "$object_id", "present": true, "point_px": [u, v]} '
                     'with the pixel at the centre of the object, or {"object_id": "$object_id", "present": false} '
                     'if it is not in the image.'),
    },
}

PATH_KEYS = [('session_root',), ('intrinsics_file',), ('calibration_file',), ('camera', 'files', 'dir')]


class ConfigError(ValueError):
    pass


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve(value: Any) -> Any:
    if value in (None, ''):
        return None
    path = Path(str(value)).expanduser()
    return str(path if path.is_absolute() else (TOOLKIT_ROOT / path).resolve())


def _get(cfg: dict, keys: tuple[str, ...]) -> Any:
    node = cfg
    for key in keys:
        node = node.get(key) if isinstance(node, dict) else None
    return node


def _set(cfg: dict, keys: tuple[str, ...], value: Any) -> None:
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def parse_text(text: str, suffix: str) -> dict:
    if suffix.lower() == '.json':
        data = json.loads(text)
    else:
        import yaml
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigError('konfigurace musí být slovník (mapping)')
    return data


def load_config(path: str | Path, overrides: dict | None = None, validate_for: str = 'any') -> dict:
    """Load + merge + resolve + validate. validate_for: any | collect | calibrate | approach."""
    path = Path(path).expanduser().resolve()
    raw = parse_text(path.read_text(encoding='utf-8'), path.suffix)
    cfg = _merge(DEFAULTS, raw)
    if overrides:
        cfg = _merge(cfg, overrides)
    for keys in PATH_KEYS:
        _set(cfg, keys, _resolve(_get(cfg, keys)))
    cfg['_path'] = str(path)
    cfg['_sha256'] = sha256_file(path)
    errors = validate(cfg, validate_for)
    if errors:
        raise ConfigError('Chyby v konfiguraci ' + str(path) + ':\n  - ' + '\n  - '.join(errors))
    return cfg


def config_from_dict(data: dict, validate_for: str = 'any') -> dict:
    cfg = _merge(DEFAULTS, data)
    for keys in PATH_KEYS:
        _set(cfg, keys, _resolve(_get(cfg, keys)))
    cfg['_path'] = None
    cfg['_sha256'] = None
    errors = validate(cfg, validate_for)
    if errors:
        raise ConfigError('Chyby v konfiguraci:\n  - ' + '\n  - '.join(errors))
    return cfg


def _range(value: Any) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value) and value[0] < value[1])


def _vec(value: Any, n: int) -> bool:
    return (isinstance(value, (list, tuple)) and len(value) == n
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value))


def validate(cfg: dict, purpose: str = 'any') -> list[str]:
    e: list[str] = []
    r = cfg['robot']
    if r['transport'] not in ('socket', 'docker_exec', 'mock'):
        e.append('robot.transport musí být socket, docker_exec nebo mock')
    if r['transport'] == 'socket' and purpose != 'any' and not r.get('host'):
        e.append('robot.host (IP řadiče) není vyplněná')
    if r['transport'] == 'docker_exec':
        d = r.get('docker') or {}
        for key in ('ssh', 'container_id', 'image', 'owner_label'):
            if not d.get(key):
                e.append(f'robot.docker.{key} chybí (transport docker_exec je jen pro vlastní URSim)')
    regs = r.get('registers') or {}
    values = [regs.get(k) for k in ('token', 'gripper', 'aux')]
    if not all(isinstance(v, int) and 24 <= v <= 47 for v in values) or len(set(values)) != 3:
        e.append('robot.registers: token/gripper/aux musí být tři různé registry 24-47')
    if r.get('home_q_rad') is not None and not _vec(r['home_q_rad'], 6):
        e.append('robot.home_q_rad musí mít 6 čísel (radiány)')
    if purpose in ('collect', 'calibrate', 'approach') and r.get('home_q_rad') is None:
        e.append('robot.home_q_rad (domácí poloha mimo záběr) není vyplněná')
    if r.get('ready_q_rad') is not None and not _vec(r['ready_q_rad'], 6):
        e.append('robot.ready_q_rad musí mít 6 čísel (radiány)')
    if purpose in ('collect', 'calibrate', 'approach') and r.get('ready_q_rad') is None:
        e.append('robot.ready_q_rad (poloha nad pracovním prostorem, nástroj dolů) není vyplněná')
    from robot.kinematics import DH
    if r.get('kinematics') is not None and r['kinematics'] not in DH:
        e.append(f'robot.kinematics musí být jedno z {sorted(DH)}')
    if purpose in ('collect', 'calibrate', 'approach') and r.get('kinematics') is None:
        e.append('robot.kinematics (např. UR5e) není vyplněné')
    if not _vec(r.get('tool_down_rotvec'), 3):
        e.append('robot.tool_down_rotvec musí mít 3 čísla')
    if not _range(r.get('yaw_limits_deg')):
        e.append('robot.yaw_limits_deg musí být [min, max]')

    m = cfg['motion']
    if not (0 < m['speed_mps'] <= HARD_CAPS['collect_speed_mps']):
        e.append(f'motion.speed_mps musí být v (0, {HARD_CAPS["collect_speed_mps"]}] m/s')
    if not (0 < m['speed_near_mps'] <= m['speed_mps']):
        e.append('motion.speed_near_mps musí být kladná a ne větší než motion.speed_mps')
    if m['joint_speed_rad_s'] * m['max_reach_m'] > HARD_CAPS['collect_speed_mps'] + 1e-9:
        e.append('motion.joint_speed_rad_s * motion.max_reach_m překračuje 0,25 m/s (rychlost nástroje při movej)')
    if m['transfer_clearance_m'] < HARD_CAPS['min_transfer_clearance_m']:
        e.append('motion.transfer_clearance_m musí být alespoň 0,10 m')
    if not (0 < m['first_layouts_speed_factor'] <= 1):
        e.append('motion.first_layouts_speed_factor musí být v (0, 1]')
    a = cfg['approach']
    if not (0 < a['speed_mps'] <= HARD_CAPS['approach_speed_mps']):
        e.append('approach.speed_mps musí být v (0, 0,10] m/s')
    if a['hover_above_top_m'] < 0.05:
        e.append('approach.hover_above_top_m musí být alespoň 0,05 m')
    c = cfg['calibration']
    if not (0 < c['speed_mps'] <= HARD_CAPS['calibration_speed_mps']):
        e.append('calibration.speed_mps musí být v (0, 0,10] m/s')
    s = cfg['sampling']
    if s['min_separation_m'] < HARD_CAPS['min_separation_m']:
        e.append('sampling.min_separation_m musí být alespoň 0,10 m')
    if not (0 <= s['occlusion_share'] <= 1 and 0 < s['occlusion_min'] < s['occlusion_max'] < 1):
        e.append('sampling.occlusion_* mimo rozsah')

    w = cfg['workspace']
    box = cfg['safety']['motion_box_m']
    need_geometry = purpose in ('collect', 'calibrate', 'approach')
    if need_geometry or w.get('x_m') is not None:
        if not (_range(w.get('x_m')) and _range(w.get('y_m'))):
            e.append('workspace.x_m a workspace.y_m musí být [min, max] v metrech')
        elif not (w['x_m'][1] - w['x_m'][0] > 2 * w['edge_margin_m'] and w['y_m'][1] - w['y_m'][0] > 2 * w['edge_margin_m']):
            e.append('workspace je po odečtení okraje edge_margin_m prázdný')
    if need_geometry or box.get('x') is not None:
        if not all(_range(box.get(k)) for k in ('x', 'y', 'z')):
            e.append('safety.motion_box_m.x/y/z musí být [min, max] v metrech')
        elif _range(w.get('x_m')) and _range(w.get('y_m')):
            if not (box['x'][0] <= w['x_m'][0] and w['x_m'][1] <= box['x'][1]
                    and box['y'][0] <= w['y_m'][0] and w['y_m'][1] <= box['y'][1]):
                e.append('workspace musí ležet uvnitř safety.motion_box_m')
            for slot in cfg['parking'].get('slots_xy_m') or []:
                if not (_vec(slot, 2) and box['x'][0] <= slot[0] <= box['x'][1] and box['y'][0] <= slot[1] <= box['y'][1]):
                    e.append(f'parking slot {slot} musí být [x, y] uvnitř safety.motion_box_m')
    if cfg['table'].get('z_m') is not None and not isinstance(cfg['table']['z_m'], (int, float)):
        e.append('table.z_m musí být číslo')

    objs = cfg.get('objects') or []
    if purpose == 'collect' and not (1 <= len(objs) <= 6):
        e.append('objects: zadej 1 až 6 předmětů')
    ids = [o.get('id') for o in objs]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        e.append('objects: každý předmět potřebuje jedinečné id')
    g = cfg['gripper']
    for o in (objs if purpose in ('collect', 'approach') else []):
        name = o.get('id')
        if o.get('shape') not in ('box', 'cylinder'):
            e.append(f'objects[{name}].shape musí být box nebo cylinder')
            continue
        size = o.get('size_m')
        if o['shape'] == 'box' and not (_vec(size, 2) and min(size) > 0):
            e.append(f'objects[{name}].size_m musí být [šířka, hloubka] > 0')
        elif o['shape'] == 'box' and size[0] < size[1]:
            e.append(f'objects[{name}].size_m: první rozměr musí být ten delší (krabička se vkládá delší stranou podél osy x)')
        if o['shape'] == 'cylinder' and not (_vec(size, 1) and size[0] > 0):
            e.append(f'objects[{name}].size_m musí být [průměr] > 0')
        h = o.get('height_m')
        if not (isinstance(h, (int, float)) and 0 < h < 0.5):
            e.append(f'objects[{name}].height_m musí být výška v metrech')
            continue
        gh = o.get('grasp_height_m', h / 2)
        if not (isinstance(gh, (int, float)) and 0 < gh <= h):
            e.append(f'objects[{name}].grasp_height_m musí být v (0, height_m]')
        elif gh < cfg['safety']['min_tcp_above_table_m']:
            e.append(f'objects[{name}].grasp_height_m je pod safety.min_tcp_above_table_m')
        elif h - gh > float(g['finger_length_m']) - float(g['collision_margin_m']):
            e.append(f'objects[{name}]: tělo chapadla by dosedlo na předmět (výška - výška úchopu > délka prstu); '
                     'zvyš grasp_height_m')
        if purpose == 'collect' and _vec(size, 2 if o['shape'] == 'box' else 1):
            need = max(size) + 2 * g['opening_margin_m']
            if need > g['max_opening_m']:
                e.append(f'objects[{name}] je pro chapadlo příliš široký (potřeba {need:.3f} m)')
        if not isinstance(o.get('name'), str) or not o.get('name'):
            e.append(f'objects[{name}].name (popis do dotazu, např. "red box") chybí')
    if purpose == 'collect':
        if len(cfg['parking'].get('slots_xy_m') or []) < 1:
            e.append('parking.slots_xy_m: zadej aspoň jedno odkládací místo mimo záběr')
        ins = cfg['centering'].get('insert_xy_m')
        if not _vec(ins, 2):
            e.append('centering.insert_xy_m (místo vložení předmětu) chybí')
    if r['transport'] == 'socket':      # physical robot: these safety parameters cannot be weakened
        s = cfg['safety']
        if float(s['min_tcp_above_table_m']) < 0.010:
            e.append('safety.min_tcp_above_table_m musí být u fyzického robota alespoň 0,010 m')
        if float(s['max_observed_speed_factor']) > 1.2:
            e.append('safety.max_observed_speed_factor smí být nejvýš 1,2')
        if not set(int(v) for v in r['allowed_safety_modes']) <= {1, 2}:
            e.append('robot.allowed_safety_modes smí obsahovat jen 1 (NORMAL) a 2 (REDUCED)')
        if float(r['position_tolerance_m']) > 0.005:
            e.append('robot.position_tolerance_m smí být nejvýš 0,005 m')
        if float(r['max_tilt_deg']) > 10:
            e.append('robot.max_tilt_deg smí být nejvýš 10°')
        if float(cfg['tcp']['tolerance_m']) > 0.002:
            e.append('tcp.tolerance_m smí být nejvýš 0,002 m')
        if cfg['tcp'].get('allow_zero_tcp'):
            e.append('tcp.allow_zero_tcp je jen pro URSim')
        if purpose == 'calibrate' and cfg['tcp'].get('pointer_expected_m') is None:
            e.append('tcp.pointer_expected_m (TCP hrotu z pendantu) je pro kalibraci povinné')
        if purpose in ('collect', 'approach') and cfg['tcp'].get('gripper_expected_m') is None:
            e.append('tcp.gripper_expected_m (TCP chapadla z pendantu) je povinné')
    if g['type'] not in ('robotiq_2f140_xmlrpc', 'mock'):
        e.append('gripper.type musí být robotiq_2f140_xmlrpc nebo mock')
    cam = cfg['camera']
    if cam['type'] not in ('oak', 'opencv', 'synthetic', 'files'):
        e.append('camera.type musí být oak, opencv, synthetic nebo files')
    return e


def snapshot(cfg: dict) -> dict:
    """Config copy suitable for writing into session metadata."""
    return json.loads(json.dumps(cfg, default=str))
