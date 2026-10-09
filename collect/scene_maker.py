#!/usr/bin/env python3
"""Autonomous data collection (plan section 4): the robot builds every layout itself.

Per layout: plan (random places >= 100 mm apart, occlusion / absent conditions, finger clearance)
-> IK check of every pose -> pick/carry/place each object (transfer >= 100 mm above the tallest
object, <= 0.25 m/s) -> HOME (out of view) -> photo with quality checks -> colour-blob check at
the projected positions -> save. Any doubt = stop and wait for the operator; the layout is kept
on disk as 'discarded' (never silently dropped).

Usage (lab):   python collect/scene_maker.py --config config/lab.yaml --session S1
Dry run:       python collect/scene_maker.py --config config/lab.yaml --session S1 --plan-only
Restore:       python collect/scene_maker.py --config config/lab.yaml --resume data/S3_... --restore-layout L0007
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import math
import sys
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from collect import blob_check
from collect.planner import (Context, LayoutPlan, Placement, PlanningError, move_waypoints, plan_layout,
                             ready_pose, schedule)
from common.config import load_config, snapshot
from common.keys import ENTER, KeyListener, StopRequested
from common.session import EventLog, copy_with_hash, new_session_dir, write_session_json
from common.util import read_json, say, utc_now, write_json
from geometry.camera import CameraModel, load_calibration, table_plane_from_record
from geometry.shapes import object_center
from robot.robot import Robot, make_backend, operator_ack_real_robot
from robot.safety import SafetyError, SafetyGuard
from robot.ur_backend import RobotError

LAYOUT_SCHEMA = 'iga-toolkit/layout/v1'


class AutoKeys(KeyListener):
    """Unattended answers for tests: Enter where offered, otherwise the given default key."""

    def __init__(self, failure_key: str = 'r', **kw):
        super().__init__(scripted=[], **kw)
        self.failure_key = failure_key
        self.asked: list[str] = []

    def ask(self, prompt, choices, timeout=None):
        self._echo(prompt + '  [auto]')
        self.asked.append(prompt)
        if self.stop_event.is_set():
            raise StopRequested(self.stop_reason)
        if ENTER in choices:
            return ENTER
        return self.failure_key if self.failure_key in choices else next(iter(choices))


class Collector:
    def __init__(self, cfg: dict, args, keys: KeyListener, world=None, synthetic_camera=None):
        self.cfg = cfg
        self.args = args
        self.keys = keys
        self.world = world
        self.synthetic_camera = synthetic_camera
        self.objects = {o['id']: o for o in cfg['objects']}
        self.robot: Robot | None = None
        self.camera = None
        self.reference_rgb = None
        self.reference_sharpness = None
        self.signatures: dict | None = None
        self.static_mask = None
        self.cautious = 0               # layouts left with confirmations + reduced speed (per run / after recovery)
        self.entries: list[dict] = []
        self._logged: set = set()

    # --- setup ---------------------------------------------------------------------------
    def setup(self, session_dir: Path | None, session_name: str) -> None:
        cfg = self.cfg
        fresh = session_dir is None
        if fresh:
            if not cfg.get('calibration_file'):
                raise SystemExit('calibration_file není v konfiguraci - nejdřív spusť calib/pointer_calibration.py')
            calib_path = Path(cfg['calibration_file'])
        else:
            # resume: ALWAYS the calibration of the session (labels must stay consistent)
            calib_path = Path(session_dir) / 'calibration.json'
            recorded = read_json(Path(session_dir) / 'session.json')['calibration']['sha256']
            from common.util import sha256_file
            if sha256_file(calib_path) != recorded:
                raise SystemExit(f'{calib_path} se změnil od začátku relace - relaci nelze navázat')
            if cfg.get('calibration_file') and sha256_file(cfg['calibration_file']) != recorded:
                raise SystemExit('calibration_file v konfiguraci je jiná kalibrace než v relaci; pro novou kalibraci '
                                 'založ novou relaci (kamera se pohnula?)')
        self.cam_model, self.calib = load_calibration(calib_path)
        if self.calib.get('status') != 'PASS' and not self.args.allow_failed_calibration:
            raise SystemExit(f'kalibrace {calib_path} má stav {self.calib.get("status")} - opakuj ji')
        self.table = table_plane_from_record(self.calib, cfg['table'].get('z_m'))
        if self.table is None:
            raise SystemExit('chybí rovina stolu (calib/pointer_calibration.py table) i table.z_m')
        self.ctx = Context(cfg, self.table, self.cam_model)
        problems = self.ctx.static_check()
        if problems:
            raise SystemExit('Konfigurace neprojde kontrolou:\n  - ' + '\n  - '.join(problems))
        if fresh:
            session_dir = new_session_dir(cfg['session_root'], session_name)
        self.dir = Path(session_dir)
        (self.dir / 'layouts').mkdir(exist_ok=True)
        self.log = EventLog(self.dir / 'events.jsonl')
        if fresh:
            calib_copy = copy_with_hash(calib_path, self.dir, 'calibration.json')
            write_session_json(self.dir, {'schema': 'iga-toolkit/session/v1', 'session': session_name,
                                          'created_utc': utc_now(), 'config_path': cfg['_path'],
                                          'config_sha256': cfg['_sha256'], 'config': snapshot(cfg),
                                          'calibration': calib_copy, 'table_plane': self.table.to_dict(),
                                          'transfer_z_m': self.ctx.transfer_z, 'tool': 'collect/scene_maker.py'})
        else:
            ref = self.dir / 'reference_rgb.png'
            if ref.exists():            # keep the session's first image as the background reference
                self.reference_rgb = cv2.imread(str(ref))
        self.session = read_json(self.dir / 'session.json')['session']
        self.state_path = self.dir / 'state.json'

    def connect(self) -> None:
        backend = make_backend(self.cfg, self.keys.stop_event, self.log)
        guard = SafetyGuard(self.cfg, self.table)
        guard.camera_center = self.cam_model.center_base
        self.robot = Robot(self.cfg, backend, guard, self.keys, self.log,
                           on_mock_gripper=self.world.on_gripper if self.world else None)
        self.keys.on_stop = lambda reason: self.robot.stop(reason)
        info = self.robot.check_ready()
        tcp = self.robot.check_tcp('gripper')
        pointer = self.calib.get('pointer_tcp_offset')
        if pointer and self.cfg['robot']['transport'] == 'socket':
            dxy = 1000 * math.hypot(tcp[0] - pointer[0], tcp[1] - pointer[1])
            self.log({'event': 'tcp_pointer_vs_gripper_xy_mm', 'value': dxy})
            if dxy > 2.0:
                say(f'POZOR: TCP chapadla a TCP hrotu se v xy liší o {dxy:.1f} mm. Polohy předmětů se berou z TCP '
                    'chapadla - ověř, že leží přesně uprostřed mezi prsty.')
                if not self.keys.confirm('TCP chapadla je ověřené, pokračovat?'):
                    raise StopRequested('neověřené TCP chapadla')
        self.log({'event': 'connected', 'tcp_offset': tcp, 'readiness': {k: v for k, v in info.items() if k != 'rtde'}})
        if self.cfg['gripper']['type'] != 'mock':
            if not self.keys.confirm('Aktivace chapadla (prsty se mohou pohnout). Ruce jsou pryč od chapadla?'):
                raise StopRequested('obsluha nepotvrdila aktivaci chapadla')
            res = self.robot.gripper.activate()
            if not res['ok']:
                raise RobotError(f'aktivace chapadla selhala (stav {res["flag"]})')
        from capture.cameras import make_camera
        self.camera = make_camera(self.cfg, synthetic=self.synthetic_camera)
        self.camera.open()
        self.static_mask = self._static_mask()
        if self.reference_rgb is not None:
            from capture.quality import sharpness
            self.reference_sharpness = sharpness(self.reference_rgb, self.static_mask)

    def _static_mask(self) -> np.ndarray:
        """Background region for the camera-moved check: image minus the workspace volume (+5 cm)."""
        ws = self.cfg['workspace']
        pts = []
        for x in (ws['x_m'][0] - 0.05, ws['x_m'][1] + 0.05):
            for y in (ws['y_m'][0] - 0.05, ws['y_m'][1] + 0.05):
                z0 = float(self.table.z_at(x, y))
                pts += [[x, y, z0 - 0.01], [x, y, self.ctx.transfer_z + 0.05]]
        uv = self.cam_model.project(pts)
        mask = np.ones((self.cam_model.height, self.cam_model.width), np.uint8)
        if not np.isnan(uv).any():
            cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv).astype(np.int32)), 0)
        return mask

    # --- state -----------------------------------------------------------------------------
    def load_state(self) -> dict:
        if self.state_path.exists():
            data = read_json(self.state_path)
            self.signatures = data.get('signatures')
            if data.get('needs_centering') is True:
                data['needs_centering'] = list(self.ctx.order_ids)
            elif not data.get('needs_centering'):
                data['needs_centering'] = []
            return data
        return {'next_index': 1, 'objects': {oid: asdict(Placement(oid, *self.ctx.insert_xy, 0.0, 'operator'))
                                             for oid in self.ctx.order_ids},
                'held': None, 'needs_centering': list(self.ctx.order_ids), 'signatures': None,
                'layouts_ok': 0, 'layouts_discarded': 0}

    def save_state(self, st: dict) -> None:
        st['signatures'] = self.signatures
        st['updated_utc'] = utc_now()
        write_json(self.state_path, st)

    @staticmethod
    def placements(st: dict) -> dict:
        fields = Placement.__dataclass_fields__
        return {k: Placement(**{f: v[f] for f in fields if f in v}) for k, v in st['objects'].items()}

    # --- robot actions ----------------------------------------------------------------------
    def go_home(self) -> None:
        self.robot.movej_home()

    def go_ready(self) -> None:
        res = self.robot.movej_ready()
        self.ready_tcp = list(res['final']['actual_TCP_pose'])     # linear moves return here before HOME

    def lift_then_home(self) -> None:
        """After a stop: first straight up to transfer height (fingers leave the objects vertically), then HOME."""
        pose = self.robot.tcp_pose()
        try:
            self.robot.guard.check_pose(pose, 'zdvih po chybě')
            inside = True
        except SafetyError:
            inside = False
        if inside and pose[2] < self.ctx.transfer_z - 0.002:
            up = list(pose[:2]) + [self.ctx.transfer_z] + list(pose[3:])
            self.robot.movel(up, v=float(self.cfg['motion']['speed_near_mps']), purpose='svislý zdvih po chybě')
        self.robot.movej_home()

    def execute_move(self, st: dict, mv: dict, confirm: bool) -> dict:
        obj = self.objects[mv['object_id']]
        oid = mv['object_id']
        m = self.cfg['motion']
        record = {'object_id': oid, 'steps': []}
        if confirm and not self.keys.confirm(f'Přesunout {obj["id"]} z ({mv["pick_x"]:.3f}, {mv["pick_y"]:.3f}) '
                                             f'na ({mv["place_x"]:.3f}, {mv["place_y"]:.3f})?'):
            raise StopRequested('obsluha odmítla pohyb')
        placed = False
        for label, pose, kind in move_waypoints(self.ctx, mv):
            if pose is None:
                res = self.robot.gripper.open() if label == 'open' else self.robot.gripper.close()
                record['steps'].append({'label': label, 'flag': res['flag'], 'object_detected': res['object_detected']})
                if not res['ok']:
                    raise RobotError(f'chapadlo nedokončilo příkaz {label} (příznak {res["flag"]}: {res.get("error", "")})')
                if label == 'close' and not res['object_detected']:
                    raise RobotError(f'chapadlo nezachytilo předmět {obj["id"]} (příznak {res["flag"]}) - '
                                     'předmět chybí nebo je posunutý')
                if label == 'close':
                    st['held'] = oid
                elif placed and st.get('held') == oid:
                    # released at the target: belief updated NOW from the robot's own release pose
                    rel = record['release_tcp_pose']
                    if mv['place_where'] == 'parking':
                        st['objects'][oid] = asdict(Placement(oid, mv['place_x'], mv['place_y'], 0.0, 'parking',
                                                              mv['place_slot']))
                    else:
                        st['objects'][oid] = asdict(Placement(oid, float(rel[0]), float(rel[1]), mv['new_yaw'], 'table'))
                    st['objects'][oid]['release_tcp_pose'] = rel
                    st['held'] = None
                else:
                    st['held'] = None       # centering release at the pick place: object stays where it was
                self.save_state(st)
                continue
            if mv.get('insert') and label == 'above_pick':
                res = self.robot.movel(pose, v=m['speed_mps'], purpose=label)
                record['steps'].append({'label': label, 'final_tcp': res['final']['actual_TCP_pose']})
                g = self.robot.gripper.open()
                if not g['ok']:
                    raise RobotError(f'chapadlo se neotevřelo (příznak {g["flag"]}: {g.get("error", "")})')
                side = ', první rozměr (delší strana) podél osy x robota' if obj['shape'] == 'box' else ''
                say(f'\n>>> Postav předmět "{obj["id"]}" ({obj["name"]}) na stůl pod otevřené chapadlo '
                    f'(značka vložení{side}), odstup a potvrď.')
                if self.world is not None:
                    self.world.operator_insert(obj['id'], *self.ctx.insert_xy)
                if not self.keys.confirm(f'Předmět {obj["id"]} stojí pod chapadlem a ruce jsou pryč?'):
                    raise StopRequested('obsluha nepotvrdila vložení')
                continue
            v = m['speed_mps'] if kind == 'fast' else m['speed_near_mps']
            res = self.robot.movel(pose, v=v, purpose=f'{obj["id"]}:{label}')
            record['steps'].append({'label': label, 'duration_s': res['duration_s'],
                                    'final_tcp': res['final']['actual_TCP_pose'],
                                    'max_tcp_speed_mps': res['max_tcp_speed_mps']})
            if label == 'place':
                record['release_tcp_pose'] = res['final']['actual_TCP_pose']
                placed = True
        if st.get('held') is not None:
            raise RobotError(f'{oid}: přesun skončil, ale chapadlo stále drží předmět')
        return record

    # --- camera ------------------------------------------------------------------------------
    def capture(self):
        from capture.quality import check_frame
        q = self.cfg['quality']
        tries = []
        for attempt in range(1, int(q['retries']) + 1):
            frame = self.camera.grab()
            res = check_frame(frame.rgb, self.reference_rgb, q, static_mask=self.static_mask,
                              reference_sharpness=self.reference_sharpness)
            tries.append({'attempt': attempt, 'ok': res['ok'], 'reasons': res['reasons'], 'metrics': res['metrics']})
            if res['ok']:
                return frame, res, tries
            if res.get('camera_moved'):
                raise CameraMoved('; '.join(res['reasons']))
            time.sleep(0.5)
        raise CaptureFailed('; '.join(tries[-1]['reasons']))

    # --- main loop -----------------------------------------------------------------------------
    def run(self, entries: list[dict], max_layouts: int | None) -> dict:
        self.entries = entries
        st = self.load_state()
        if st.get('held'):
            raise SystemExit(f'Podle stavu relace drží chapadlo předmět {st["held"]}: vyndej ho rukou (otevři chapadlo '
                             'na pendantu), polož ho mimo stůl a v state.json nastav "held": null a jeho "where": "operator".')
        rng = np.random.default_rng(int(self.cfg['sampling']['seed']) + zlib.crc32(self.session.encode()) + st['next_index'])
        say(f'Relace {self.session}: {self.dir}')
        self.cautious = int(self.cfg['motion']['confirm_first_layouts'])     # every run starts carefully
        self.robot.speed_factor = float(self.cfg['motion']['first_layouts_speed_factor'])
        if not self.keys.confirm('První pohyb: robot pojede do domácí polohy (mimo záběr). Prostor je volný?'):
            raise StopRequested('obsluha nepotvrdila první pohyb')
        self.go_home()
        done = 0
        k = st['next_index']
        outcome = 'ok'
        while k <= len(entries):
            if max_layouts is not None and done >= max_layouts:
                break
            entry = entries[k - 1]
            careful = self.cautious > 0
            self.robot.speed_factor = float(self.cfg['motion']['first_layouts_speed_factor']) if careful else 1.0
            try:
                outcome = self.one_layout(st, entry, rng, confirm=careful)
            except StopRequested as exc:
                say(f'Sběr ukončen obsluhou ({exc}).')
                outcome = 'abort'
            done += 1
            if outcome == 'ok':
                self.cautious = max(0, self.cautious - 1)
            elif outcome == 'retry':
                self.cautious = int(self.cfg['motion']['confirm_first_layouts'])   # after recovery: carefully again
            if outcome == 'abort':
                break
            k = st['next_index']
        self.robot.speed_factor = 1.0
        if outcome != 'abort':          # after an abort the robot is not moved without the operator
            try:
                self.go_home()
            except Exception as exc:
                self.log.error('final_home', exc)
                say(f'!!! Závěrečný návrat domů selhal: {exc}')
                sys.stdout.write('\a')
        summary = {'session': self.session, 'layouts_ok': st['layouts_ok'], 'layouts_discarded': st['layouts_discarded'],
                   'next_index': st['next_index'], 'finished_utc': utc_now(), 'last_outcome': outcome}
        write_json(self.dir / 'summary.json', summary)
        return summary

    def one_layout(self, st: dict, entry: dict, rng, confirm: bool) -> str:
        insertion = any(p['where'] == 'operator' for p in st['objects'].values())
        every = int(self.cfg['centering']['every_n_layouts'])
        center_ids = set(st.get('needs_centering') or [])
        if every > 0 and (entry['index'] - 1) % every == 0:
            center_ids |= set(self.ctx.order_ids)
        layout_dir = self.dir / 'layouts' / entry['layout_id']
        t0 = time.monotonic()
        meta = {'schema': LAYOUT_SCHEMA, 'session': self.session, 'layout_id': entry['layout_id'],
                'layout_index': entry['index'], 'scheduled_condition': entry['condition'], 'status': 'running',
                't_start_utc': utc_now(), 'insertion': insertion, 'centering_requested': sorted(center_ids)}
        outcome = 'abort'
        try:
            try:
                outcome = self._layout_body(st, entry, rng, confirm, insertion, center_ids, layout_dir, meta)
            except PlanningError as exc:
                # configuration/geometry problem: not a failed layout of the schedule -> stop, no replacement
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
                st['needs_centering'] = list(self.ctx.order_ids)
                self._write_layout(st, meta, layout_dir, t0)      # evidence first, then talk to the operator
                self._add_replacement(entry, meta)
                outcome = self.handle_failure(st, entry, exc, layout_dir)
        finally:
            self._write_layout(st, meta, layout_dir, t0)
        return outcome

    def _write_layout(self, st, meta, layout_dir, t0) -> None:
        meta['t_end_utc'] = utc_now()
        meta['duration_s'] = time.monotonic() - t0
        layout_dir.mkdir(parents=True, exist_ok=True)
        write_json(layout_dir / 'meta.json', meta)
        self.save_state(st)
        key = (meta['layout_id'], meta['status'])
        if key not in self._logged:
            self._logged.add(key)
            self.log({'event': 'layout_done', 'layout_id': meta['layout_id'], 'status': meta['status'],
                      'duration_s': meta['duration_s']})
            say(f'{meta["layout_id"]}: {meta["status"]} ({meta["duration_s"]:.0f} s)')

    def _add_replacement(self, entry: dict, meta: dict) -> None:
        """Replacement with the same pre-registered condition at the end of the schedule."""
        repl = {'index': len(self.entries) + 1, 'layout_id': f'L{len(self.entries) + 1:04d}',
                'condition': entry['condition'], 'absent_id': entry.get('absent_id'), 'replaces': entry['layout_id']}
        self.entries.append(repl)
        write_json(self.dir / 'plan.json', {**read_json(self.dir / 'plan.json'), 'layouts': self.entries})
        meta['replaced_by'] = repl['layout_id']

    def _layout_body(self, st, entry, rng, confirm, insertion, center_ids, layout_dir, meta) -> str:
        plan = self.plan_with_ik(st, entry, rng, center_ids, insertion)
        meta.update({'condition': plan.condition, 'absent_id': plan.absent_id, 'occluder_id': plan.occluder_id,
                     'occluded_id': plan.occluded_id, 'plan_notes': plan.notes, 'plan_attempts': plan.attempts,
                     'predicted_view': plan.predicted,
                     'centered': [mv['object_id'] for mv in plan.moves if mv['center']]})
        self.log({'event': 'layout_plan', 'layout_id': entry['layout_id'], 'plan': plan.to_dict()})
        say(f'\n=== {entry["layout_id"]} ({plan.condition}{", vložení" if insertion else ""}'
            f'{", centrování " + ",".join(meta["centered"]) if meta["centered"] else ""}) ===')
        if confirm and not self.keys.confirm('Rozmístění začíná: ruce jsou pryč od stolu a robotu?'):
            raise StopRequested('obsluha nepotvrdila začátek rozmístění')
        self.go_ready()
        moves = []
        for mv in plan.moves:
            moves.append(self.execute_move(st, mv, confirm))
        meta['moves'] = moves
        meta['placement_order'] = [mv['object_id'] for mv in plan.moves]
        self.robot.movel(self.ready_tcp, purpose='ready')
        self.robot.movej_home()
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
        meta['capture'] = {'t_utc': frame.t_utc, 'quality': quality['metrics'], 'attempts': tries,
                           'frame_meta': frame.meta}
        if self.reference_rgb is None:
            self.reference_rgb = frame.rgb.copy()
            from capture.quality import sharpness
            self.reference_sharpness = sharpness(frame.rgb, self.static_mask)
            if not (self.dir / 'reference_rgb.png').exists():
                cv2.imwrite(str(self.dir / 'reference_rgb.png'), frame.rgb)
        placed = self.expected_placed(st)
        masks = blob_check.full_masks(self.cam_model, placed, self.table)
        present = [p['obj']['id'] for p in placed if st['objects'][p['obj']['id']]['where'] == 'table']
        if self.signatures is None or insertion:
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
        layout_dir.mkdir(parents=True, exist_ok=True)
        from capture.frames import save_frame
        meta['files'] = save_frame(frame, layout_dir)
        cv2.imwrite(str(layout_dir / 'overlay.png'), overlay)
        meta['files']['overlay'] = 'overlay.png'
        meta['objects'] = self.object_records(st)
        meta['robot'] = {'tcp_offset': self.robot.state()['tcp_offset'], 'speed_factor': self.robot.speed_factor}
        if insertion or 'signatures_learned' in meta:
            if not self.keys.confirm(f'Zkontroluj {layout_dir / "overlay.png"}: sedí obrysy na předmětech?'):
                raise BlobMismatch('obsluha nepotvrdila první snímek')
        bad = {k: v for k, v in blobs.items() if not v['ok']}
        if bad:
            raise BlobMismatch('; '.join(f'{k}: {v["reason"]}' for k, v in bad.items()))
        meta['status'] = 'ok'
        st['layouts_ok'] += 1
        st['needs_centering'] = [mv['object_id'] for mv in plan.moves if mv.get('center_postponed')]
        st['next_index'] = entry['index'] + 1
        st.pop('restored_layout', None)
        return 'ok'

    def plan_with_ik(self, st, entry, rng, centering, insertion) -> LayoutPlan:
        for attempt in range(5):
            plan = plan_layout(self.ctx, self.placements(st), entry, centering, rng, insertion)
            poses = []
            for mv in plan.moves:
                poses += [p for _, p, _ in move_waypoints(self.ctx, mv) if p is not None]
            ok = self.robot.reachable(poses)
            if all(ok):
                plan.notes.append(f'IK ok for {len(poses)} poses')
                return plan
            self.log({'event': 'ik_unreachable', 'layout_id': entry['layout_id'],
                      'poses': [p for p, r in zip(poses, ok) if not r][:5]})
        raise PlanningError(f'{entry["layout_id"]}: robot nedosáhne na naplánované polohy (IK) ani po 5 pokusech')

    def center(self, st: dict, oid: str) -> np.ndarray:
        p = st['objects'][oid]
        return object_center(self.objects[oid], p['x'], p['y'], self.table)

    def expected_placed(self, st: dict) -> list[dict]:
        return [{'obj': self.objects[oid], 'x': p['x'], 'y': p['y'], 'yaw': p['yaw']}
                for oid, p in st['objects'].items() if p['where'] in ('table', 'parking')]

    def object_records(self, st: dict) -> list[dict]:
        out = []
        for oid, p in st['objects'].items():
            obj = self.objects[oid]
            rec = {'id': oid, 'name': obj['name'], 'shape': obj['shape'], 'size_m': obj['size_m'],
                   'height_m': obj['height_m'], 'present': p['where'] == 'table', 'where': p['where'],
                   'x': p['x'], 'y': p['y'], 'yaw_rad': p['yaw'], 'release_tcp_pose': p.get('release_tcp_pose')}
            if p['where'] in ('table', 'parking'):
                c = self.center(st, oid)
                rec['center_xyz_m'] = c.tolist()
                rec['top_z_m'] = float(c[2] + obj['height_m'] / 2)
            out.append(rec)
        return out

    def recovery_overlay(self, st: dict, layout_dir: Path) -> Path | None:
        """Fresh photo with the outlines where the program believes the objects are (for choice 'c')."""
        try:
            frame = self.camera.grab()
            img = blob_check.draw_overlay(frame.rgb, self.cam_model, self.table, self.expected_placed(st))
            path = layout_dir / 'recovery_overlay.png'
            layout_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), img)
            return path
        except Exception as exc:
            self.log.error('recovery_overlay', exc)
            return None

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
        if st.get('held'):
            say(f'V chapadle je asi předmět {st["held"]}. Chyť ho rukou.')
            if self.keys.ask('Otevřít chapadlo?', {'o': 'otevřít chapadlo (držím předmět)', 'a': 'konec'}) != 'o':
                self.save_state(st)          # 'held' stays recorded: a resume will refuse until it is resolved
                return 'abort'
            g = self.robot.gripper.open()
            if not g['ok']:
                say(f'!!! Chapadlo se neotevřelo ({g.get("error", g["flag"])}). Vyřeš na pendantu.')
                self.save_state(st)
                return 'abort'
            held = st['held']
            st['objects'][held] = asdict(Placement(held, *self.ctx.insert_xy, 0.0, 'operator'))
            st['held'] = None
            self.save_state(st)
        # robot goes up and HOME first (operator's hands away), only then the operator touches the table
        while True:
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
        overlay = self.recovery_overlay(st, layout_dir)
        choices = {'r': 'všechny předměty sundám ze stolu i z odkládacího místa a znovu vložím', 'a': 'ukončit sběr'}
        if overlay is not None:
            choices['c'] = f'předměty jsem postavil přesně na obrysy v {overlay}'
        choice = self.keys.ask('Co dál?', choices)
        if choice == 'a':
            return 'abort'
        if choice == 'r':
            if not self.keys.confirm('Všechny předměty jsou sundané ze stolu i z odkládacího místa?'):
                return 'abort'
            if self.world is not None:
                self.world.operator_remove_all()
            for oid in st['objects']:
                st['objects'][oid] = asdict(Placement(oid, *self.ctx.insert_xy, 0.0, 'operator'))
            self.signatures = None
        st['needs_centering'] = list(self.ctx.order_ids)
        self.save_state(st)
        return 'retry'

    def restore_layout(self, layout_id: str) -> dict:
        """Move objects to the positions stored in an earlier layout (before the approach on that layout)."""
        st = self.load_state()
        if st.get('held'):
            raise SystemExit(f'chapadlo podle stavu drží {st["held"]} - nejdřív vyřeš (viz návod)')
        meta = read_json(self.dir / 'layouts' / layout_id / 'meta.json')
        if meta.get('status') != 'ok':
            raise SystemExit(f'{layout_id} nemá stav ok')
        target = {o['id']: o for o in meta['objects']}
        from itertools import permutations
        from collect.planner import _plan_move
        rng = np.random.default_rng(0)
        moves = None
        for order in permutations(sorted(target, key=lambda o: target[o]['where'] != 'parking')):
            state = self.placements(st)
            trial = []
            for oid in order:
                t = target[oid]
                cur = state[oid]
                if cur.where == t['where'] and math.hypot(cur.x - t['x'], cur.y - t['y']) < 0.0005:
                    continue
                tp = Placement(oid, t['x'], t['y'], t['yaw_rad'], t['where'], None)
                mv = _plan_move(self.ctx, state, oid, tp, False, False, rng)
                if mv is None:
                    trial = None
                    break
                trial.append(asdict(mv))
                state[oid] = Placement(oid, t['x'], t['y'], mv.new_yaw, t['where'], None)
            if trial is not None:
                moves = trial
                break
        if moves is None:
            raise SystemExit('nelze bezpečně přesunout předměty do uloženého rozmístění (kolize) - obnov ho ručně')
        self.robot.speed_factor = float(self.cfg['motion']['first_layouts_speed_factor'])
        if not self.keys.confirm(f'Obnova {layout_id}: robot pojede do domácí polohy a pak přestaví {len(moves)} '
                                 'předmět(y). Ruce jsou pryč?'):
            raise StopRequested('obsluha nepotvrdila obnovu')
        self.go_home()
        self.go_ready()
        for mv in moves:
            self.execute_move(st, mv, confirm=True)
        self.robot.movel(self.ready_tcp, purpose='ready')
        self.robot.movej_home()
        diffs = {oid: 1000 * math.hypot(st['objects'][oid]['x'] - target[oid]['x'], st['objects'][oid]['y'] - target[oid]['y'])
                 for oid in target}
        st['restored_layout'] = layout_id
        self.save_state(st)
        self.log({'event': 'restore_layout', 'layout_id': layout_id, 'moves': len(moves), 'diff_mm': diffs})
        say(f'Rozmístění {layout_id} obnoveno; odchylky od uložených poloh (mm): '
            + ', '.join(f'{k} {v:.2f}' for k, v in diffs.items()))
        return {'layout_id': layout_id, 'diff_mm': diffs}


class BlobMismatch(RuntimeError):
    pass


class CaptureFailed(RuntimeError):
    pass


class CameraMoved(RuntimeError):
    pass


def plan_only(cfg: dict, args, session_name: str, entries: list[dict]) -> None:
    """Dry run without robot: are layouts feasible with this camera/objects/gripper?"""
    if cfg.get('calibration_file'):
        cam, rec = load_calibration(cfg['calibration_file'])
        table = table_plane_from_record(rec, cfg['table'].get('z_m'))
    elif cfg['camera']['type'] == 'synthetic':
        from collect.world_sim import synthetic_camera_from_cfg
        from geometry.planes import Plane
        cam, table = synthetic_camera_from_cfg(cfg), Plane.horizontal(cfg['table']['z_m'])
    else:
        cam, table = None, None
        from geometry.planes import Plane
        if cfg['table'].get('z_m') is None:
            raise SystemExit('pro --plan-only bez kalibrace zadej table.z_m')
        table = Plane.horizontal(cfg['table']['z_m'])
        say('POZOR: bez kalibrace se nekontroluje záběr kamery ani zákryt.')
    ctx = Context(cfg, table, cam)
    for p in ctx.static_check():
        say('PROBLÉM: ' + p)
    rng = np.random.default_rng(int(cfg['sampling']['seed']))
    state = {oid: Placement(oid, *ctx.insert_xy, 0.0, 'operator') for oid in ctx.order_ids}
    rows = []
    for e in entries:
        plan = plan_layout(ctx, state, e, centering=(e['index'] - 1) % 10 == 0, rng=rng, insertion=e['index'] == 1)
        state = {k: Placement(**v) for k, v in plan.final.items()}
        rows.append({'layout_id': e['layout_id'], 'scheduled': e['condition'], 'planned': plan.condition,
                     'attempts': plan.attempts, 'notes': plan.notes,
                     'occluded_fraction': {k: round(v['occluded_fraction'], 3) for k, v in plan.predicted.items()}})
    n_occ_s = sum(e['condition'] == 'occlusion' for e in entries)
    n_occ_p = sum(r['planned'] == 'occlusion' for r in rows)
    say(f'Plán {session_name}: {len(rows)} rozmístění, zákryt naplánován {n_occ_p}/{n_occ_s}, '
        f'max. pokusů {max(r["attempts"] for r in rows)}, transfer z = {ctx.transfer_z:.3f} m')
    out = Path(args.plan_out or f'plan_preview_{session_name}.json')
    write_json(out, {'session': session_name, 'transfer_z_m': ctx.transfer_z, 'layouts': rows})
    say(f'Podrobnosti: {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--session', help='name from config sessions (S1, S2, S3, ...)')
    ap.add_argument('--layouts', type=int, help='override number of layouts')
    ap.add_argument('--max-layouts', type=int, help='stop after this many layouts in this run')
    ap.add_argument('--resume', help='existing session directory')
    ap.add_argument('--restore-layout', help='with --resume: rebuild this layout (e.g. L0007)')
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--plan-out')
    ap.add_argument('--allow-failed-calibration', action='store_true')
    ap.add_argument('--world-sim', action='store_true', help='TESTS: virtual objects + synthetic camera + mock gripper')
    ap.add_argument('--auto', action='store_true', help='TESTS: unattended answers')
    ap.add_argument('--inject-drop', action='append', default=[], help='TESTS: LAYOUT:OBJECT falls at placement')
    ap.add_argument('--inject-camera-shift', action='append', default=[], help='TESTS: LAYOUT:PIXELS camera bumped')
    args = ap.parse_args(argv)
    cfg = load_config(args.config, validate_for='collect')
    if args.resume:
        session_name = read_json(Path(args.resume) / 'session.json')['session']
    else:
        if not args.session or args.session not in cfg['sessions']:
            raise SystemExit(f'--session musí být jedno z {list(cfg["sessions"])}')
        session_name = args.session
    sess_cfg = cfg['sessions'][session_name]
    n = int(args.layouts or sess_cfg['layouts'])
    n_abs = int(sess_cfg['absent']) if not args.layouts else min(int(sess_cfg['absent']), max(0, n - 2))
    ids = [o['id'] for o in cfg['objects']]
    seed = int(cfg['sampling']['seed']) + zlib.crc32(session_name.encode())
    if args.resume and (Path(args.resume) / 'plan.json').exists():
        entries = read_json(Path(args.resume) / 'plan.json')['layouts']
    else:
        entries = schedule(cfg, n, n_abs, seed, ids)
    if args.plan_only:
        plan_only(cfg, args, session_name, entries)
        return 0
    if (args.world_sim or args.auto) and cfg['robot']['transport'] == 'socket':
        raise SystemExit('--world-sim/--auto nejsou povolené pro fyzického robota')
    world = synth = None
    if args.world_sim:
        from capture.synthetic import SyntheticCamera
        from collect.world_sim import WorldSim, synthetic_camera_from_cfg
        from geometry.planes import Plane
        true_cam = synthetic_camera_from_cfg(cfg)
        world = WorldSim(cfg, Plane.horizontal(cfg['table']['z_m']), seed=seed)
        synth = SyntheticCamera(true_cam, Plane.horizontal(cfg['table']['z_m']), world.placed, seed=seed)
    keys = AutoKeys() if args.auto else KeyListener()
    keys.start()
    col = Collector(cfg, args, keys, world, synth)
    try:
        col.setup(Path(args.resume) if args.resume else None, session_name)
        if not (Path(col.dir) / 'plan.json').exists():
            write_json(col.dir / 'plan.json', {'session': session_name, 'seed': seed, 'created_utc': utc_now(),
                                               'layouts': entries, 'note': 'pre-registered schedule'})
        operator_ack_real_robot(cfg, keys)
        col.connect()
        if world is not None and col.state_path.exists():      # TESTS: virtual objects where the session left them
            for oid, p in read_json(col.state_path)['objects'].items():
                if p['where'] in ('table', 'parking'):
                    world.pos[oid] = {'x': p['x'], 'y': p['y'], 'yaw': p['yaw'], 'where': p['where']}
        if args.restore_layout:
            col.restore_layout(args.restore_layout)
            return 0
        if world is not None:
            for spec in args.inject_drop:
                lid, oid = spec.split(':')
                col.log({'event': 'test_injection_planned', 'layout_id': lid, 'object_id': oid})
            col.inject = {s.split(':')[0]: s.split(':')[1] for s in args.inject_drop}
            shifts = {s.split(':')[0]: float(s.split(':')[1]) for s in args.inject_camera_shift}
            original = col.one_layout

            def one_layout_with_injection(st, entry, rng, confirm):
                if entry['layout_id'] in col.inject:
                    world.inject['drop_on_place'] = col.inject[entry['layout_id']]
                if entry['layout_id'] in shifts:
                    synth.shift_px = (shifts[entry['layout_id']], 0.0)
                    col.log({'event': 'test_injection_camera_shift', 'layout_id': entry['layout_id']})
                return original(st, entry, rng, confirm)
            col.one_layout = one_layout_with_injection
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
