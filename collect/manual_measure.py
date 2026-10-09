#!/usr/bin/env python3
"""Fallback mode of plan section 4.8: the gripper cannot be commanded from the PC.

The operator places the objects by hand, the robot only measures them with the calibration
pointer held in the gripper (no gripper command is ever sent, freedrive is not used):

  per layout: plan of the places (same pre-registered schedule S1/S2/S3, same sampling and view
  rules as collect/scene_maker.py: >= 100 mm apart, occlusion, absent object on the parking place)
  -> photo with the planned outlines -> the operator puts the objects on the outlines (robot at
  HOME) and confirms; an absent object is not put into the view and that is confirmed
  -> IK check -> READY -> for every present object, after a confirmation: above the place at the
  transfer height -> down to 3 mm above the expected top -> the operator steps the pointer by 1 mm
  (every key = one confirmed linear move) until the tip touches the centre of the top face
  -> 't' records the TCP from the robot (RTDE); centre = touched xy on the plane table + height/2
  (height from the config, calliper; the rule of the main mode and of the pixel -> metre conversion);
  the touch height is checked against the table plane + height (+-3 mm)
  -> pointer up -> READY -> HOME (out of view) -> photo with the quality checks and the colour-blob
  check of the main mode -> layouts/Lxxxx/meta.json with the fields of the main mode, so that
  collect/make_labels.py writes an identical dataset.jsonl.

All motions go through robot.robot.Robot (SafetyGuard: motion box, minimum height, tilt, 0.25 m/s
cap, joint moves only to HOME/READY, stop keys). Every error stops the robot; the layout is kept on
disk as 'discarded' and a replacement with the same condition is added (as in the main mode).

Usage (lab):  python collect/manual_measure.py --config config/lab.yaml --session S1
Resume:       python collect/manual_measure.py --config config/lab.yaml --resume data/S1_<UTC>
Labels:       python collect/make_labels.py --session-dir data/S1_<UTC>
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import copy
import math
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from collect import blob_check
from collect.planner import LayoutPlan, Placement, PlanningError, _sample_targets, _view_ok, predict_view, schedule
from collect.scene_maker import (LAYOUT_SCHEMA, AutoKeys, BlobMismatch, CameraMoved, CaptureFailed, Collector)
from common.config import _vec, load_config
from common.keys import ENTER, KeyListener, StopRequested
from common.session import write_session_json
from common.util import read_json, say, utc_now, write_json
from robot.robot import Robot, make_backend, operator_ack_real_robot
from robot.safety import SafetyError, SafetyGuard, tool_down_pose
from robot.ur_backend import RobotError

MODE = 'manual_4_8'
TOOL = 'collect/manual_measure.py'

# Procedure of plan 4.8 (not configurable on purpose):
STEP_M = 0.001               # one key = one linear move of 1 mm
STOP_ABOVE_TOP_M = 0.003     # automatic descent stops 3 mm above the expected top (plan: 2-3 mm)
MAX_BELOW_TOP_M = 0.003      # the pointer is never sent lower than 3 mm below the expected top (no pushing)
TOUCH_HEIGHT_TOL_M = 0.003   # touched top vs table plane + configured height (step 1 mm + calliper + table plane)
MAX_XY_OFFSET_M = 0.015      # pointer at most 15 mm (per axis) from the planned place; more = place the object again

TOUCH_CHOICES = {
    'd': '1 mm dolů', 'n': '1 mm nahoru',
    '6': '+x 1 mm', '4': '-x 1 mm', '8': '+y 1 mm', '2': '-y 1 mm',
    't': 'hrot se dotýká středu horní plochy - zapsat',
    'p': 'předmět je daleko od obrysu - odjet a položit znovu',
    'z': 'zahodit rozmístění',
}
STEP_KEYS = {'d': (0, 0, -1), 'n': (0, 0, 1), '6': (1, 0, 0), '4': (-1, 0, 0), '8': (0, 1, 0), '2': (0, -1, 0)}
SIDE_KEYS = ('6', '4', '8', '2')


class ReplaceObjects(Exception):
    """Operator: an object is too far from its outline -> back HOME and place the objects again."""


def plan_manual_layout(ctx, entry: dict, rng, max_tries: int | None = None) -> LayoutPlan:
    """Final places only (nobody carries anything): the sampling and view rules of planner.plan_layout.

    Present objects: random places >= sampling.min_separation_m apart and edge_margin_m inside the
    workspace, fully in the image, no unintended occlusion; in occlusion layouts one object hides
    15-60 % of another. Boxes with random_yaw get a random yaw. The absent object goes to the parking
    slot outside the view (the operator puts it there)."""
    max_tries = int(max_tries or ctx.cfg['sampling']['max_tries'])
    absent_id = entry.get('absent_id')
    if absent_id and not ctx.parking:
        raise PlanningError('parking.slots_xy_m: chybí odkládací místo mimo záběr pro nepřítomný předmět')
    present = [oid for oid in ctx.order_ids if oid != absent_id]
    reasons: dict[str, int] = {}
    best_occl = None
    for attempt in range(1, max_tries + 1):
        sampled = _sample_targets(ctx, entry, present, rng)
        if sampled is None:
            reasons['sampling'] = reasons.get('sampling', 0) + 1
            continue
        pos, info = sampled
        final = {}
        for oid in ctx.order_ids:
            obj = ctx.objects[oid]
            if oid == absent_id:
                slot = ctx.order_ids.index(oid) % len(ctx.parking)
                final[oid] = Placement(oid, *ctx.parking[slot], yaw=0.0, where='parking', slot=slot)
            else:
                yaw = float(rng.uniform(0.0, math.pi)) if obj['shape'] == 'box' and obj.get('random_yaw', False) else 0.0
                final[oid] = Placement(oid, *pos[oid], yaw=yaw, where='table')
        view = predict_view(ctx, final)
        ok, why = _view_ok(ctx, entry, final, view, info)
        if not ok:
            key = 'occlusion' if 'occlusion' in why else 'view'
            reasons[key] = reasons.get(key, 0) + 1
            if info.get('occluded_id') and 'occlusion' in why:
                occ = view.get(info['occluded_id'], {}).get('occluded_fraction', 0)
                best_occl = occ if best_occl is None else max(best_occl, occ)
            continue
        return LayoutPlan(entry['index'], entry['layout_id'], entry['condition'], absent_id,
                          info.get('occluder_id'), info.get('occluded_id'),
                          {k: asdict(v) for k, v in final.items()}, [], view, [], attempt)
    if entry['condition'] == 'occlusion':
        # same pre-registered fallback as the main mode: occlusion not achievable -> normal layout, noted
        plan = plan_manual_layout(ctx, dict(entry, condition='normal'), rng, max_tries)
        plan.notes.append(f'occlusion infeasible with this camera/object geometry (best {best_occl:.2f})'
                          if best_occl is not None else 'occlusion infeasible with this camera/object geometry')
        plan.condition = 'normal'
        return plan
    raise PlanningError(f'layout {entry["layout_id"]}: no feasible plan in {max_tries} tries ({reasons}). '
                        'Zvětši pracovní prostor nebo zmenši předměty v konfiguraci, zkontroluj kameru.')


def config_problems(cfg: dict, n_absent: int) -> list[str]:
    """Checks of the fallback mode on top of load_config(validate_for='calibrate') (Czech, for the operator)."""
    e = []
    objs = cfg.get('objects') or []
    if not 1 <= len(objs) <= 6:
        e.append('objects: zadej 1 až 6 předmětů')
    for o in objs:
        name = o.get('id')
        if o.get('shape') not in ('box', 'cylinder'):
            e.append(f'objects[{name}].shape musí být box nebo cylinder')
            continue
        size = o.get('size_m')
        if o['shape'] == 'box' and not (_vec(size, 2) and min(size) > 0):
            e.append(f'objects[{name}].size_m musí být [šířka, hloubka] > 0')
        elif o['shape'] == 'box' and size[0] < size[1]:
            e.append(f'objects[{name}].size_m: první rozměr musí být ten delší')
        if o['shape'] == 'cylinder' and not (_vec(size, 1) and size[0] > 0):
            e.append(f'objects[{name}].size_m musí být [průměr] > 0')
        h = o.get('height_m')
        if not (isinstance(h, (int, float)) and 0 < h < 0.5):
            e.append(f'objects[{name}].height_m musí být výška v metrech (posuvné měřítko)')
            continue
        if h - MAX_BELOW_TOP_M < float(cfg['safety']['min_tcp_above_table_m']):
            e.append(f'objects[{name}] je na měření hrotem příliš nízký (hrot smí až {MAX_BELOW_TOP_M * 1000:.0f} mm pod '
                     'horní plochu a nikdy pod safety.min_tcp_above_table_m)')
        gh = o.get('grasp_height_m')
        if gh is not None and not (isinstance(gh, (int, float)) and 0 < gh <= h):
            e.append(f'objects[{name}].grasp_height_m musí být v (0, height_m] nebo prázdné')
        if not isinstance(o.get('name'), str) or not o.get('name'):
            e.append(f'objects[{name}].name (popis do dotazu, např. "red box") chybí')
    if n_absent and not (cfg['parking'].get('slots_xy_m') or []):
        e.append('parking.slots_xy_m: zadej odkládací místo mimo záběr (sem obsluha dává nepřítomný předmět)')
    if cfg['robot']['transport'] == 'socket' and cfg['tcp'].get('pointer_expected_m') is None:
        e.append('tcp.pointer_expected_m (TCP hrotu z pendantu) je povinné')
    return e


class SimOperator(AutoKeys):
    """TESTS ONLY (--world-sim --auto): simulated operator and objects.

    Puts the virtual objects on the planned places with a hand error, steps the pointer by 1 mm
    towards the true centre of the top face (sideways only at the stop height, like the real
    procedure) and presses 't' when the tip is less than 1 mm above it. Everything else: Enter."""

    def __init__(self, world, table, seed: int = 0, place_sigma_m: float = 0.003, yaw_sigma_deg: float = 3.0,
                 early_touch: bool = False, bumps: dict | None = None):
        super().__init__(failure_key='r')
        self.world = world
        self.table = table
        self.rng = np.random.default_rng(seed)
        self.place_sigma = float(place_sigma_m)
        self.yaw_sigma = math.radians(yaw_sigma_deg)
        self.early_touch = early_touch          # once: press 't' 5 mm above the top (must be refused)
        self._early_state = 0
        self.bumps = dict(bumps or {})          # layout_id -> object_id moved after the touches
        self.collector = None

    def place(self, layout_id: str, final: dict) -> dict:
        self.world.pos.clear()
        self.world.held = None
        for oid, p in final.items():
            if p['where'] == 'table':
                d = np.clip(self.rng.normal(0.0, self.place_sigma, 2), -3 * self.place_sigma, 3 * self.place_sigma)
                yaw = p['yaw'] + (float(self.rng.normal(0.0, self.yaw_sigma)) if self.world.objects[oid]['shape'] == 'box' else 0.0)
                self.world.pos[oid] = {'x': p['x'] + float(d[0]), 'y': p['y'] + float(d[1]), 'yaw': yaw, 'where': 'table'}
            else:
                self.world.pos[oid] = {'x': p['x'], 'y': p['y'], 'yaw': 0.0, 'where': 'parking'}
        return self.truth()

    def truth(self) -> dict:
        out = {}
        for oid, p in self.world.pos.items():
            h = self.world.objects[oid]['height_m']
            out[oid] = dict(p, center_xyz_m=[p['x'], p['y'], float(self.table.z_at(p['x'], p['y'])) + h / 2])
        return out

    def bump(self, layout_id: str) -> str | None:
        oid = self.bumps.pop(layout_id, None)
        if oid is not None and oid in self.world.pos:
            self.world.pos[oid]['x'] += 0.06
            self.world.pos[oid]['y'] += 0.02
            return oid
        return None

    def ask(self, prompt, choices, timeout=None):
        if set(choices) != set(TOUCH_CHOICES):
            return super().ask(prompt, choices, timeout)
        self._echo(prompt + '  [simulace]')
        self.asked.append(prompt)
        if self.stop_event.is_set():
            raise StopRequested(self.stop_reason)
        c = self.collector
        oid = c.touch_state['object_id']
        tcp = c.robot.tcp_pose()
        p = self.world.pos[oid]
        top = float(self.table.z_at(p['x'], p['y'])) + self.world.objects[oid]['height_m']
        gap = tcp[2] - top
        if self.early_touch and self._early_state < 3:      # up twice (5 mm), then a premature 't'
            self._early_state += 1
            return 'n' if self._early_state < 3 else 't'
        dx, dy = p['x'] - tcp[0], p['y'] - tcp[1]
        if max(abs(dx), abs(dy)) > STEP_M / 2 + 1e-9:
            if gap < STOP_ABOVE_TOP_M - 1e-6:
                return 'n'
            if abs(dx) > STEP_M / 2 + 1e-9:
                return '6' if dx > 0 else '4'
            return '8' if dy > 0 else '2'
        if gap >= STEP_M - 1e-9:
            return 'd'
        return 't'


class ManualCollector(Collector):
    """Fallback 4.8 on top of the main-mode Collector (session, calibration, capture, blob check, discard)."""

    def __init__(self, cfg: dict, args, keys: KeyListener, world=None, synthetic_camera=None):
        super().__init__(cfg, args, keys, world, synthetic_camera)
        self.sim = keys if isinstance(keys, SimOperator) else None
        self.touch_state: dict | None = None
        self.pointer_tcp = None

    # --- setup ------------------------------------------------------------------------------
    def setup(self, session_dir: Path | None, session_name: str) -> None:
        if session_dir is not None:
            mode = read_json(Path(session_dir) / 'session.json').get('mode')
            if mode != MODE:
                raise SystemExit(f'{session_dir} není relace záložního režimu 4.8 (mode={mode}) - navazuj programem, '
                                 'který ji založil')
        super().setup(session_dir, session_name)
        if session_dir is None:
            data = read_json(self.dir / 'session.json')
            data.update({'tool': TOOL, 'mode': MODE,
                         'manual_procedure': {'step_m': STEP_M, 'stop_above_top_m': STOP_ABOVE_TOP_M,
                                              'max_below_top_m': MAX_BELOW_TOP_M,
                                              'touch_height_tolerance_m': TOUCH_HEIGHT_TOL_M,
                                              'max_xy_offset_m': MAX_XY_OFFSET_M,
                                              'center_rule': 'xy = TCP of the pointer at the confirmed touch; '
                                                             'z = table plane + height_m / 2 (as the main mode); '
                                                             'touch z checks the height (tolerance above)',
                                              'release_tcp_pose_field': 'TCP pose of the confirmed touch'}})
            write_session_json(self.dir, data)

    def connect(self) -> None:
        backend = make_backend(self.cfg, self.keys.stop_event, self.log)
        guard = SafetyGuard(self.cfg, self.table)
        guard.camera_center = self.cam_model.center_base
        self.robot = Robot(self.cfg, backend, guard, self.keys, self.log)
        self.keys.on_stop = lambda reason: self.robot.stop(reason)
        info = self.robot.check_ready()
        tcp = self.robot.check_tcp('pointer')
        cal = self.calib.get('pointer_tcp_offset')
        if not cal:
            raise SystemExit('kalibrace neobsahuje TCP hrotu (pointer_tcp_offset) - záložní režim měří hrotem '
                             'z kalibrace; zopakuj kalibraci (calib/pointer_calibration.py run)')
        d = float(np.linalg.norm(np.asarray(tcp[:3]) - np.asarray(cal[:3])))
        if d > float(self.cfg['tcp']['tolerance_m']) + 1e-9:
            raise SystemExit(f'aktivní TCP {np.round(tcp[:3], 4).tolist()} se liší od TCP hrotu z kalibrace '
                             f'{np.round(cal[:3], 4).tolist()} o {d * 1000:.1f} mm - vyber na pendantu TCP hrotu '
                             '(a ověř, že hrot drží v chapadle stejně jako při kalibraci)')
        self.pointer_tcp = tcp
        self.log({'event': 'connected', 'mode': MODE, 'tcp_offset': tcp, 'calibration_pointer_tcp': cal,
                  'tcp_vs_calibration_mm': d * 1000,
                  'readiness': {k: v for k, v in info.items() if k != 'rtde'}})
        from capture.cameras import make_camera
        self.camera = make_camera(self.cfg, synthetic=self.synthetic_camera)
        self.camera.open()
        self.static_mask = self._static_mask()
        if self.reference_rgb is not None:
            from capture.quality import sharpness
            self.reference_sharpness = sharpness(self.reference_rgb, self.static_mask)

    # --- state ------------------------------------------------------------------------------
    def load_state(self) -> dict:
        if self.state_path.exists():
            data = read_json(self.state_path)
            self.signatures = data.get('signatures')
            data['needs_centering'] = []
            return data
        return {'mode': MODE, 'next_index': 1, 'held': None, 'needs_centering': [], 'signatures': None,
                'objects': {oid: asdict(Placement(oid, None, None, 0.0, 'operator')) for oid in self.ctx.order_ids},
                'layouts_ok': 0, 'layouts_discarded': 0}

    def center(self, st: dict, oid: str) -> np.ndarray:
        p = st['objects'][oid]
        if p.get('center_xyz_m') is not None:          # measured by the pointer touch
            return np.asarray(p['center_xyz_m'], float)
        return super().center(st, oid)

    # --- geometry ---------------------------------------------------------------------------
    def pose(self, x: float, y: float, z: float) -> list[float]:
        return tool_down_pose(self.cfg, x, y, z)

    def expected_top(self, oid: str, x: float, y: float) -> float:
        return float(self.table.z_at(x, y)) + float(self.objects[oid]['height_m'])

    def touch_poses(self, oid: str, target: dict) -> list[list[float]]:
        """Poses of one measurement incl. the extreme 1 mm steps allowed (for the IK check before any motion)."""
        tx, ty = float(target['x']), float(target['y'])
        top = self.expected_top(oid, tx, ty)
        near = float(self.cfg['motion']['near_height_m'])
        poses = [self.pose(tx, ty, self.ctx.transfer_z), self.pose(tx, ty, top + near),
                 self.pose(tx, ty, top + STOP_ABOVE_TOP_M), self.pose(tx, ty, top - MAX_BELOW_TOP_M)]
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            poses.append(self.pose(tx + dx * MAX_XY_OFFSET_M, ty + dy * MAX_XY_OFFSET_M, top + STOP_ABOVE_TOP_M))
        return poses

    def plan_with_ik(self, st, entry, rng, *_unused) -> LayoutPlan:
        for _ in range(5):
            plan = plan_manual_layout(self.ctx, entry, rng)
            poses = []
            for oid, p in plan.final.items():
                if p['where'] == 'table':
                    poses += self.touch_poses(oid, p)
            ok = self.robot.reachable(poses)
            if all(ok):
                plan.notes.append(f'IK ok for {len(poses)} poses')
                return plan
            self.log({'event': 'ik_unreachable', 'layout_id': entry['layout_id'],
                      'poses': [p for p, r in zip(poses, ok) if not r][:5]})
        raise PlanningError(f'{entry["layout_id"]}: robot nedosáhne na naplánované polohy (IK) ani po 5 pokusech')

    # --- robot actions ----------------------------------------------------------------------
    def retreat_up(self) -> None:
        """Pointer straight up: slowly for the first near_height_m, then to the transfer height."""
        pose = self.robot.tcp_pose()
        zt = self.ctx.transfer_z
        if pose[2] >= zt - 0.002:
            return
        m = self.cfg['motion']
        z1 = min(zt, pose[2] + float(m['near_height_m']))
        self.robot.movel(self.pose(pose[0], pose[1], z1), v=float(m['speed_near_mps']), purpose='hrot nahoru')
        if z1 < zt - 1e-6:
            self.robot.movel(self.pose(pose[0], pose[1], zt), v=float(m['speed_mps']), purpose='hrot do přenosové výšky')

    def back_home(self, purpose: str) -> None:
        """Pointer up -> READY (linear) -> HOME (joint, out of the camera view)."""
        self.retreat_up()
        self.robot.movel(self.ready_tcp, purpose=f'ready ({purpose})')
        self.robot.movej_home()

    def _step_problem(self, key: str, cmd: list, new: list, oid: str, tx: float, ty: float) -> str | None:
        if key in SIDE_KEYS:
            if cmd[2] - self.expected_top(oid, cmd[0], cmd[1]) < STOP_ABOVE_TOP_M - 1e-6:
                return (f'Do strany jen ve výšce {STOP_ABOVE_TOP_M * 1000:.0f} mm nad horní plochou '
                        '(jinak by hrot mohl narazit do boku předmětu) - nejdřív zvedni hrot (n).')
            if max(abs(new[0] - tx), abs(new[1] - ty)) > MAX_XY_OFFSET_M + 1e-9:
                return (f'Hrot by byl víc než {MAX_XY_OFFSET_M * 1000:.0f} mm od plánovaného místa - předmět leží '
                        'mimo obrys: polož ho znovu (p) nebo rozmístění zahoď (z).')
        if key == 'd' and new[2] < self.expected_top(oid, new[0], new[1]) - MAX_BELOW_TOP_M - 1e-9:
            return (f'Níž ne: hrot by byl víc než {MAX_BELOW_TOP_M * 1000:.0f} mm pod očekávanou horní plochou '
                    '(tlačil by do předmětu). Zkontroluj, že je hrot nad předmětem a výšku předmětu v konfiguraci.')
        return None

    def touch_object(self, oid: str, target: dict, previous: str | None) -> dict:
        """Approach, 1 mm steps by the operator, recorded touch. Raises ReplaceObjects on 'p'."""
        obj = self.objects[oid]
        h = float(obj['height_m'])
        m = self.cfg['motion']
        tx, ty = float(target['x']), float(target['y'])
        top = self.expected_top(oid, tx, ty)
        near = float(m['near_height_m'])
        src = 'z READY' if previous is None else f'od {previous} nahoru a'
        if not self.keys.confirm(f'Měření {oid} ({obj["name"]}): hrot pojede {src} nad plánované místo '
                                 f'({tx * 1000:.0f}, {ty * 1000:.0f}) mm a sjede na {STOP_ABOVE_TOP_M * 1000:.0f} mm '
                                 'nad horní plochu. Ruce jsou pryč?'):
            raise StopRequested('obsluha nepotvrdila najetí k předmětu')
        t0 = time.monotonic()
        self.retreat_up()
        self.robot.movel(self.pose(tx, ty, self.ctx.transfer_z), v=float(m['speed_mps']), purpose=f'{oid}:nad místem')
        self.robot.movel(self.pose(tx, ty, top + near), v=float(m['speed_mps']), purpose=f'{oid}:blízko')
        cmd = [tx, ty, top + STOP_ABOVE_TOP_M]
        self.robot.movel(self.pose(*cmd), v=float(m['speed_near_mps']), purpose=f'{oid}:zastavení nad horní plochou')
        steps: list[str] = []
        refused: list[dict] = []
        rejected: list[dict] = []
        while True:
            gap = cmd[2] - self.expected_top(oid, cmd[0], cmd[1])
            self.touch_state = {'object_id': oid, 'target_xy_m': [tx, ty], 'command_xyz_m': list(cmd),
                                'gap_to_expected_top_m': gap}
            key = self.keys.ask(f'{oid}: hrot {gap * 1000:+.0f} mm nad očekávanou horní plochou, od plánu '
                                f'x {(cmd[0] - tx) * 1000:+.0f} mm, y {(cmd[1] - ty) * 1000:+.0f} mm.', TOUCH_CHOICES)
            if key in STEP_KEYS:
                d = STEP_KEYS[key]
                new = [cmd[0] + d[0] * STEP_M, cmd[1] + d[1] * STEP_M, cmd[2] + d[2] * STEP_M]
                problem = self._step_problem(key, cmd, new, oid, tx, ty)
                if problem:
                    refused.append({'key': key, 'command_xyz_m': new, 'reason': problem})
                    self.log({'event': 'touch_step_refused', 'object_id': oid, 'key': key, 'command_xyz_m': new,
                              'reason': problem})
                    say('  ' + problem)
                    continue
                self.robot.movel(self.pose(*new), v=float(m['speed_near_mps']), purpose=f'{oid}:krok {key}')
                cmd = new
                steps.append(key)
                continue
            if key == 'p':
                self.log({'event': 'replace_requested', 'object_id': oid, 'command_xyz_m': cmd})
                raise ReplaceObjects(oid)
            if key == 'z':
                raise StopRequested(f'obsluha zahodila rozmístění při měření {oid}')
            # 't': the tip touches the centre of the top face -> TCP read from the robot (not the command)
            state = self.robot.state()
            pose = [float(v) for v in state['actual_TCP_pose']]
            tcp_now = [float(v) for v in state['tcp_offset']]
            if np.linalg.norm(np.asarray(tcp_now[:3]) - np.asarray(self.pointer_tcp[:3])) > \
                    float(self.cfg['tcp']['tolerance_m']) + 1e-9:
                raise RobotError(f'aktivní TCP se během měření změnilo ({np.round(tcp_now[:3], 4).tolist()} místo TCP '
                                 f'hrotu {np.round(self.pointer_tcp[:3], 4).tolist()}) - dotyk nelze zapsat')
            z_exp = self.expected_top(oid, pose[0], pose[1])
            dev = pose[2] - z_exp
            if abs(dev) > TOUCH_HEIGHT_TOL_M + 1e-9:
                rejected.append({'tcp_pose': pose, 'height_deviation_mm': dev * 1000})
                self.log({'event': 'touch_rejected', 'object_id': oid, 'tcp_pose': pose,
                          'expected_top_z_m': z_exp, 'height_deviation_mm': dev * 1000})
                hint = ('Hrot se ještě nedotýká - sjeď níž (d).' if dev > 0 else
                        'Zkontroluj výšku předmětu v konfiguraci a že předmět stojí rovně.')
                say(f'  !!! Dotyk nezapsán: hrot je {dev * 1000:+.1f} mm od očekávané horní plochy (výška '
                    f'{h * 1000:.1f} mm z konfigurace, tolerance ±{TOUCH_HEIGHT_TOL_M * 1000:.0f} mm). {hint}')
                continue
            # centre: xy of the touch; z on the plane of the object's centre (table + height/2), the same rule as
            # the main mode and as the pixel -> metre conversion of the protocol. The touch z (quantised by the
            # 1 mm steps) only checks the height; taken as the centre it would shift labels off that plane.
            center = [pose[0], pose[1], z_exp - h / 2]
            offset = [1000 * (pose[0] - tx), 1000 * (pose[1] - ty)]
            rec = {'object_id': oid, 'planned_xy_m': [tx, ty], 'touch_tcp_pose': pose, 'center_xyz_m': center,
                   'touch_top_z_m': pose[2], 'expected_top_z_m': z_exp, 'height_deviation_mm': dev * 1000,
                   'offset_from_plan_mm': offset, 'offset_from_plan_norm_mm': math.hypot(*offset),
                   'steps': steps, 'n_steps': len(steps), 'refused_steps': refused, 'rejected_touches': rejected,
                   'duration_s': time.monotonic() - t0, 't_utc': utc_now()}
            self.log({'event': 'touch', **rec})
            say(f'  zapsáno: střed {oid} ({center[0] * 1000:.1f}, {center[1] * 1000:.1f}, {center[2] * 1000:.1f}) mm, '
                f'od plánu {math.hypot(*offset):.1f} mm, výška {dev * 1000:+.1f} mm, kroků {len(steps)}')
            return rec

    # --- operator ---------------------------------------------------------------------------
    def place_objects(self, plan: LayoutPlan, layout_dir: Path, meta: dict) -> None:
        """Robot at HOME: outlines of the planned places on a live photo, the operator places and confirms."""
        final = plan.final
        present = [oid for oid in self.ctx.order_ids if final[oid]['where'] == 'table']
        placed = [{'obj': self.objects[oid], 'x': final[oid]['x'], 'y': final[oid]['y'], 'yaw': final[oid]['yaw']}
                  for oid in present]
        points = {oid: self.cam_model.project([[final[oid]['x'], final[oid]['y'],
                                                 self.expected_top(oid, final[oid]['x'], final[oid]['y'])
                                                 - self.objects[oid]['height_m'] / 2]])[0].tolist() for oid in present}
        layout_dir.mkdir(parents=True, exist_ok=True)
        overlay_path = layout_dir / 'placement_overlay.png'
        live_path = self.dir / 'aktualni_obrysy.png'
        say(f'Polož předměty na zelené obrysy ({overlay_path}; stále stejný soubor {live_path}):')
        for oid in present:
            p = final[oid]
            obj = self.objects[oid]
            turn = f', natočení {math.degrees(p["yaw"]):.0f}° (delší strana od osy x)' if obj['shape'] == 'box' else ''
            say(f'  {oid} ({obj["name"]}): x {p["x"] * 1000:.0f} mm, y {p["y"] * 1000:.0f} mm{turn}')
        if plan.absent_id:
            p = final[plan.absent_id]
            say(f'  {plan.absent_id} ({self.objects[plan.absent_id]["name"]}): NEPOKLÁDAT - dej ho na odkládací místo '
                f'mimo záběr (x {p["x"] * 1000:.0f} mm, y {p["y"] * 1000:.0f} mm)')
        if plan.occluded_id:
            say(f'  záměrný zákryt: {plan.occluder_id} částečně zakrývá {plan.occluded_id} - drž se obrysů přesně')
        refreshes = 0
        while True:
            frame = self.camera.grab()
            img = blob_check.draw_overlay(frame.rgb, self.cam_model, self.table, placed, None, points)
            cv2.imwrite(str(overlay_path), img)
            cv2.imwrite(str(live_path), img)
            if self.sim is not None and refreshes == 0:
                truth = self.sim.place(plan.layout_id, final)
                self.log({'event': 'test_world_truth', 'layout_id': plan.layout_id, 'objects': truth})
            key = self.keys.ask('Předměty stojí na obrysech?', {ENTER: 'ano, stojí na obrysech a ruce jsou pryč od stolu',
                                                                 'o': 'nový snímek s obrysy (kontrola)',
                                                                 'z': 'zahodit rozmístění'})
            if key == 'o':
                refreshes += 1
                continue
            if key == 'z':
                raise StopRequested('obsluha zahodila rozmístění při pokládání')
            break
        if plan.absent_id and not self.keys.confirm(
                f'Předmět {plan.absent_id} ({self.objects[plan.absent_id]["name"]}) NENÍ v záběru '
                '(leží na odkládacím místě)?'):
            raise StopRequested('obsluha nepotvrdila nepřítomný předmět')
        pre = self.camera.grab()          # scene before the touches (audit: did a touch move an object?)
        cv2.imwrite(str(layout_dir / 'placement_rgb.png'), pre.rgb)
        meta['placement'] = {'overlay': overlay_path.name, 'pre_touch_rgb': 'placement_rgb.png',
                             'refreshes': refreshes, 'confirmed_utc': utc_now(),
                             'absent_confirmed': plan.absent_id}
        self.log({'event': 'placement_confirmed', 'layout_id': plan.layout_id, 'refreshes': refreshes,
                  'absent_id': plan.absent_id})

    # --- one layout ---------------------------------------------------------------------------
    def one_layout(self, st: dict, entry: dict, rng, confirm: bool) -> str:
        layout_dir = self.dir / 'layouts' / entry['layout_id']
        t0 = time.monotonic()
        meta = {'schema': LAYOUT_SCHEMA, 'mode': MODE, 'session': self.session, 'layout_id': entry['layout_id'],
                'layout_index': entry['index'], 'scheduled_condition': entry['condition'], 'status': 'running',
                't_start_utc': utc_now()}
        outcome = 'abort'
        try:
            try:
                outcome = self._manual_body(st, entry, rng, layout_dir, meta)
            except PlanningError as exc:
                self.log.error(entry['layout_id'], exc)
                meta['status'] = 'not_executed'
                meta['failure'] = {'type': 'PlanningError', 'message': str(exc)}
                say(f'\n!!! {entry["layout_id"]} nelze naplánovat: {exc}\nSběr končí - uprav konfiguraci a navaž (--resume).')
                outcome = 'abort'
            except (BlobMismatch, CaptureFailed, CameraMoved, RobotError, SafetyError, StopRequested) as exc:
                meta['status'] = 'discarded'
                meta['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
                st['layouts_discarded'] += 1
                st['next_index'] = entry['index'] + 1      # the discarded layout keeps its number (no reuse)
                if 'signatures_learned' in meta:            # colours from a rejected layout are not reused
                    self.signatures = None
                self._write_layout(st, meta, layout_dir, t0)
                self._add_replacement(entry, meta)
                outcome = self.handle_failure(st, entry, exc, layout_dir)
        finally:
            self._write_layout(st, meta, layout_dir, t0)
        return outcome

    def _manual_body(self, st: dict, entry: dict, rng, layout_dir: Path, meta: dict) -> str:
        plan = self.plan_with_ik(st, entry, rng)
        meta.update({'condition': plan.condition, 'absent_id': plan.absent_id, 'occluder_id': plan.occluder_id,
                     'occluded_id': plan.occluded_id, 'plan_notes': plan.notes, 'plan_attempts': plan.attempts,
                     'predicted_view': plan.predicted, 'planned_places': plan.final})
        self.log({'event': 'layout_plan', 'layout_id': entry['layout_id'], 'mode': MODE, 'plan': plan.to_dict()})
        say(f'\n=== {entry["layout_id"]} ({plan.condition}) - záložní režim 4.8, předměty pokládá obsluha ===')
        present = [oid for oid in self.ctx.order_ids if plan.final[oid]['where'] == 'table']
        attempts = 0
        while True:
            attempts += 1
            self.place_objects(plan, layout_dir, meta)
            if not self.keys.confirm(f'{entry["layout_id"]}: robot pojede do polohy READY nad stolem a začne měřit hrotem. '
                                     'Ruce jsou pryč od stolu a robotu?'):
                raise StopRequested('obsluha nepotvrdila začátek měření')
            self.go_ready()
            touches, previous = {}, None
            try:
                for oid in present:
                    touches[oid] = self.touch_object(oid, plan.final[oid], previous)
                    previous = oid
                break
            except ReplaceObjects as exc:
                say(f'Předmět {exc} je daleko od obrysu: hrot odjede nahoru a domů, pak polož předměty znovu.')
                if not self.keys.confirm('Hrot pojede nahoru, do READY a domů. Ruce jsou pryč?'):
                    raise StopRequested('obsluha nepotvrdila návrat domů')
                self.back_home('znovu položit')
        meta['placement']['attempts'] = attempts
        meta['touches'] = touches
        meta['touch_order'] = present
        if not self.keys.confirm('Měření hotovo: hrot pojede nahoru, do READY a domů (mimo záběr), pak snímek. Ruce pryč?'):
            raise StopRequested('obsluha nepotvrdila návrat domů')
        self.back_home('po měření')
        if self.sim is not None:
            bumped = self.sim.bump(entry['layout_id'])
            if bumped:
                self.log({'event': 'test_injection_bump', 'layout_id': entry['layout_id'], 'object_id': bumped,
                          'objects': self.sim.truth()})
        time.sleep(float(self.cfg['motion']['settle_s']))
        for attempt in range(3):
            try:
                frame, quality, tries = self.capture()
                break
            except CameraMoved as exc:
                self.log({'event': 'background_changed', 'layout_id': entry['layout_id'], 'reason': str(exc)})
                say(f'\n!!! Pozadí snímku se změnilo: {exc}')
                sys.stdout.write('\a')
                choice = self.keys.ask('Co se stalo?', {'o': 'v záběru něco překáželo (ruka, předmět), už je pryč',
                                                        'k': 'kamera se pohnula - ukončit, nutná nová kalibrace'})
                if choice == 'k' or attempt == 2:
                    raise
        self.log({'event': 'capture', 'layout_id': entry['layout_id'], 't_utc': frame.t_utc})
        meta['capture'] = {'t_utc': frame.t_utc, 'quality': quality['metrics'], 'attempts': tries,
                           'frame_meta': frame.meta}
        if self.reference_rgb is None:
            self.reference_rgb = frame.rgb.copy()
            from capture.quality import sharpness
            self.reference_sharpness = sharpness(frame.rgb, self.static_mask)
            if not (self.dir / 'reference_rgb.png').exists():
                cv2.imwrite(str(self.dir / 'reference_rgb.png'), frame.rgb)
        # positions where the pointer measured the objects (yaw: as planned; absent: parking slot)
        for oid in self.ctx.order_ids:
            p = plan.final[oid]
            if oid in touches:
                t = touches[oid]
                st['objects'][oid] = dict(asdict(Placement(oid, t['center_xyz_m'][0], t['center_xyz_m'][1],
                                                           p['yaw'], 'table')),
                                          center_xyz_m=t['center_xyz_m'], release_tcp_pose=t['touch_tcp_pose'],
                                          position_source='pointer_touch')
            else:
                st['objects'][oid] = asdict(Placement(oid, p['x'], p['y'], 0.0, 'parking', p['slot']))
        xy = [st['objects'][oid] for oid in present]
        seps = [1000 * math.hypot(a['x'] - b['x'], a['y'] - b['y']) for i, a in enumerate(xy) for b in xy[i + 1:]]
        meta['min_separation_measured_mm'] = min(seps) if seps else None
        if seps and min(seps) < 1000 * self.ctx.sep - 1e-6:
            say(f'POZOR: změřené středy jsou jen {min(seps):.0f} mm od sebe (plán >= {self.ctx.sep * 1000:.0f} mm); '
                'zapsáno do meta.json.')
        placed = self.expected_placed(st)
        masks = blob_check.full_masks(self.cam_model, placed, self.table)
        if self.signatures is None:
            self.signatures = blob_check.learn_signatures(frame.rgb, masks, self.cfg)
            warn = blob_check.signature_warnings(frame.rgb, masks, self.signatures, self.cfg)
            meta['signatures_learned'] = self.signatures
            meta['signature_warnings'] = warn
            for w in warn:
                say('VAROVÁNÍ: ' + w)
        blobs = blob_check.check_layout(frame.rgb, masks, self.signatures, self.cfg, present)
        meta['blob_check'] = blobs
        points = {oid: self.cam_model.project([self.center(st, oid)])[0].tolist() for oid in present}
        overlay = blob_check.draw_overlay(frame.rgb, self.cam_model, self.table, placed, blobs, points)
        from capture.frames import save_frame
        meta['files'] = save_frame(frame, layout_dir)
        cv2.imwrite(str(layout_dir / 'overlay.png'), overlay)
        meta['files']['overlay'] = 'overlay.png'
        meta['objects'] = self.object_records(st)
        for rec in meta['objects']:
            rec['position_source'] = 'pointer_touch' if rec['id'] in touches else 'parking_slot'
        meta['robot'] = {'tcp_offset': self.robot.state()['tcp_offset'], 'speed_factor': self.robot.speed_factor,
                         'tool': 'pointer'}
        if 'signatures_learned' in meta:
            if not self.keys.confirm(f'Zkontroluj {layout_dir / "overlay.png"}: sedí obrysy a křížky na předmětech?'):
                raise BlobMismatch('obsluha nepotvrdila první snímek')
        bad = {k: v for k, v in blobs.items() if not v['ok']}
        if bad:
            raise BlobMismatch('; '.join(f'{k}: {v["reason"]}' for k, v in bad.items()))
        meta['status'] = 'ok'
        st['layouts_ok'] += 1
        st['next_index'] = entry['index'] + 1
        return 'ok'

    def handle_failure(self, st: dict, entry: dict, exc: BaseException, layout_dir: Path) -> str:
        self.log.error(entry['layout_id'], exc)
        say(f'\n!!! {entry["layout_id"]} ZAHOZENO: {exc}')
        sys.stdout.write('\a')
        try:
            self.robot.stop('failure ' + type(exc).__name__)
        except Exception:
            pass
        if isinstance(exc, CameraMoved):
            say('Kamera se pohnula: je nutná nová kalibrace (calib/pointer_calibration.py) a nová relace. Sběr končí.')
            return 'abort'
        self.keys.clear_stop()
        while True:              # robot up and HOME first (hands away), only then the operator touches the table
            if not self.keys.confirm('Robot se svisle zvedne a pojede do domácí polohy. Ruce jsou pryč od stolu a robotu?'):
                return 'abort'
            self.keys.clear_stop()
            try:
                self.robot.check_ready()
                self.lift_then_home()
                break
            except StopRequested:
                return 'abort'
            except Exception as e2:
                self.log.error('home_after_failure', e2)
                say(f'!!! Domů nelze: {e2}. Oprav stav na pendantu (stop, brzdy, Remote Control) a zkus znovu.')
        for oid in st['objects']:
            st['objects'][oid] = asdict(Placement(oid, None, None, 0.0, 'operator'))
        self.save_state(st)
        choice = self.keys.ask('Co dál?', {'r': 'pokračovat dalším rozmístěním (předměty položím znovu na obrysy)',
                                          'a': 'ukončit sběr'})
        return 'retry' if choice == 'r' else 'abort'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--session', help='name from config sessions (S1, S2, S3, ...)')
    ap.add_argument('--layouts', type=int, help='override number of layouts')
    ap.add_argument('--max-layouts', type=int, help='stop after this many layouts in this run')
    ap.add_argument('--resume', help='existing session directory of this mode')
    ap.add_argument('--allow-failed-calibration', action='store_true')
    ap.add_argument('--world-sim', action='store_true', help='TESTS: virtual objects + synthetic camera')
    ap.add_argument('--auto', action='store_true', help='TESTS (with --world-sim): simulated operator')
    ap.add_argument('--sim-early-touch', action='store_true', help='TESTS: one premature touch 5 mm above the top')
    ap.add_argument('--sim-bump', action='append', default=[], help='TESTS: LAYOUT:OBJECT moved after the touches')
    args = ap.parse_args(argv)
    cfg = load_config(args.config, validate_for='calibrate')
    if args.resume:
        session_name = read_json(Path(args.resume) / 'session.json')['session']
    else:
        if not args.session or args.session not in cfg['sessions']:
            raise SystemExit(f'--session musí být jedno z {list(cfg["sessions"])}')
        session_name = args.session
    sess_cfg = cfg['sessions'][session_name]
    n = int(args.layouts or sess_cfg['layouts'])
    n_abs = int(sess_cfg['absent']) if not args.layouts else min(int(sess_cfg['absent']), max(0, n - 2))
    problems = config_problems(cfg, n_abs)
    if problems:
        raise SystemExit('Konfigurace neprojde kontrolou záložního režimu:\n  - ' + '\n  - '.join(problems))
    for o in cfg['objects']:      # Context needs it for the transfer height; nothing is gripped in this mode
        if o.get('grasp_height_m') is None:
            o['grasp_height_m'] = o['height_m'] / 2
    ids = [o['id'] for o in cfg['objects']]
    seed = int(cfg['sampling']['seed']) + zlib.crc32(session_name.encode())
    if args.resume and (Path(args.resume) / 'plan.json').exists():
        entries = read_json(Path(args.resume) / 'plan.json')['layouts']
    else:
        entries = schedule(cfg, n, n_abs, seed, ids)
    if (args.world_sim or args.auto) and cfg['robot']['transport'] == 'socket':
        raise SystemExit('--world-sim/--auto nejsou povolené pro fyzického robota')
    if args.auto != args.world_sim:
        raise SystemExit('--auto a --world-sim jdou jen spolu (simulovaná obsluha a virtuální předměty)')
    world = synth = None
    if args.world_sim:
        from capture.synthetic import SyntheticCamera
        from collect.world_sim import WorldSim, synthetic_camera_from_cfg
        from geometry.planes import Plane
        table = Plane.horizontal(cfg['table']['z_m'])
        world = WorldSim(cfg, table, seed=seed)
        synth = SyntheticCamera(synthetic_camera_from_cfg(cfg), table, world.placed, seed=seed)
        bumps = {s.split(':')[0]: s.split(':')[1] for s in args.sim_bump}
        keys = SimOperator(world, table, seed=seed, early_touch=args.sim_early_touch, bumps=bumps)
    else:
        keys = KeyListener()
    keys.start()
    col = ManualCollector(cfg, args, keys, world, synth)
    if isinstance(keys, SimOperator):
        keys.collector = col
    try:
        col.setup(Path(args.resume) if args.resume else None, session_name)
        if not (Path(col.dir) / 'plan.json').exists():
            write_json(col.dir / 'plan.json', {'session': session_name, 'seed': seed, 'created_utc': utc_now(),
                                               'layouts': copy.deepcopy(entries), 'mode': MODE,
                                               'note': 'pre-registered schedule (same rule as collect/scene_maker.py)'})
        operator_ack_real_robot(cfg, keys)
        col.connect()
        summary = col.run(entries, args.max_layouts)
        say(f'Hotovo: {summary}. Další krok: python collect/make_labels.py --session-dir {col.dir}')
        return 0
    finally:
        keys.close()
        if col.camera is not None:
            col.camera.close()
        if col.robot is not None:
            col.robot.close()


if __name__ == '__main__':
    sys.exit(main())
