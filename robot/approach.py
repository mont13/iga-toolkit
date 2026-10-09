#!/usr/bin/env python3
"""A7 - approach above the object from a model answer (point in the image).

  plan : freeze the cohort BEFORE running: chosen test cases -> protocol.json + reference.json
         (format of eval/evaluate_iga_inspection_trials.py), cases.json.
  run  : for every case: strict parse of the saved model answer -> pixel -> robot coordinates through
         the session calibration (ray to the plane at the object's centre height) -> hover target
         10 cm above the object's top -> workspace / minimum-height check -> operator confirms with
         Enter -> joint move HOME -> READY, linear move <= 0.1 m/s to the target with RTDE recording
         -> back READY -> HOME. Invalid / 'present: false' / out-of-workspace / vetoed answers are
         NOT executed (decision_status invalid / rejected) and stay in the denominator.
         One trials.jsonl row per case + approach_<case>.json with the RTDE trace.

The reference target is the robot's own placement (dataset gt), never the model output.
observation_to_decision_ms = model latency stored with the answer + our conversion time (saved
answers: it is NOT the wall-clock time since the image was taken).
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np

from common.config import HARD_CAPS, load_config
from common.keys import ENTER, KeyListener, StopRequested
from common.session import EventLog
from common.util import read_json, read_jsonl, say, sha256_file, utc_now, write_json
from eval.parse import parse_point_answer
from geometry.camera import load_calibration
from geometry.planes import Plane
from robot.robot import Robot, make_backend, operator_ack_real_robot
from robot.safety import SafetyError, SafetyGuard, tool_down_pose
from robot.ur_backend import ProgramFailed, ProgramStopped, RobotError

MODES = ('physical', 'ursim', 'software_fixture')
SOURCE = {'physical': 'independent_measurement', 'ursim': 'simulator_truth', 'software_fixture': 'test_fixture'}


def _resolve(dataset: Path, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (dataset.parent / p).resolve()


def cmd_plan(args) -> int:
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} už existuje a není prázdný - kohorta se nepřepisuje')
    out.mkdir(parents=True, exist_ok=True)
    dataset = Path(args.dataset).resolve()
    rows = [r for r in read_jsonl(dataset) if r['present'] and (not args.session or r['session'] == args.session)]
    rng = np.random.default_rng(args.seed)
    by_layout: dict[tuple, list] = {}
    for r in rows:
        by_layout.setdefault((r['session'], r['layout_id']), []).append(r)
    layouts = sorted(by_layout)
    if args.all_objects:
        chosen = [r for key in layouts for r in sorted(by_layout[key], key=lambda x: x['object_id'])]
    else:   # pre-registered rule: one random present object per layout, layouts in random order
        order = rng.permutation(len(layouts))
        chosen = [by_layout[layouts[i]][rng.integers(len(by_layout[layouts[i]]))] for i in order]
    if args.cases:
        chosen = chosen[:args.cases]
    if not chosen:
        raise SystemExit('žádné přítomné předměty pro přiblížení')
    mode = args.mode
    cases = []
    for r in chosen:
        img = _resolve(dataset, r['image'])
        cases.append({'case_id': r['sample_id'], 'expected_object_id': r['object_id'], 'scene_id': r['session'],
                      'capture_id': sha256_file(img)[:16], 'layout_id': r['layout_id'],
                      'target_xyz_m': [float(v) for v in r['hover_target_xyz_m']]})
    reference = {'schema_version': 1, 'mode': mode, 'coordinate_frame': 'robot_base', 'units': 'metres',
                 'reference_source': SOURCE[mode], 'cases': cases,
                 'note': 'target = robot placement position (object centre xy) at object top + hover height'}
    if mode == 'physical':
        for key in ('robot_model', 'robot_serial', 'tool_id', 'calibration_record_id', 'reference_measurement_record_id'):
            value = getattr(args, key)
            if not value:
                raise SystemExit(f'--{key.replace("_", "-")} je pro fyzický režim povinné (zapiš ručně z robota)')
            reference[key] = value
        if not (args.tcp_translation_m and args.tcp_rotation_vector_rad):
            raise SystemExit('--tcp-translation-m a --tcp-rotation-vector-rad jsou povinné (hodnoty z pendantu)')
        reference['tcp_translation_m'] = [float(v) for v in args.tcp_translation_m]
        reference['tcp_rotation_vector_rad'] = [float(v) for v in args.tcp_rotation_vector_rad]
    write_json(out / 'reference.json', reference)
    ref_sha = sha256_file(out / 'reference.json')
    protocol = {'schema_version': 1, 'mode': mode, 'reference_sha256': ref_sha,
                'position_tolerance_mm': float(args.tolerance_mm), 'tracking_tolerance_mm': float(args.tracking_mm),
                'decision_budget_ms': args.budget_ms, 'case_ids': [c['case_id'] for c in cases],
                'methods': [args.method]}
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'cases.json', {'created_utc': utc_now(), 'dataset': str(dataset),
                                    'dataset_sha256': sha256_file(dataset), 'seed': args.seed,
                                    'rule': 'all present objects' if args.all_objects else 'one random present object per layout',
                                    'rows': {r['sample_id']: r for r in chosen}})
    say(f'Kohorta zmrazena: {len(cases)} případů, metoda {args.method}, režim {mode} -> {out}')
    say('Rozmístění v pořadí: ' + ', '.join(dict.fromkeys(c['layout_id'] for c in cases)))
    return 0


def decide(row: dict, pred: dict | None, dataset: Path, cfg: dict, table: Plane | None) -> dict:
    """Model answer -> decision (no robot). Returns status accepted|rejected|invalid and the target."""
    t0 = time.monotonic()
    out = {'raw_text': None if pred is None else pred.get('raw_text'), 'model_latency_s': None}
    if pred is None:
        out.update(status='invalid', reason='chybí odpověď modelu')
        return out
    lat = pred.get('latency_s')
    out['model_latency_s'] = lat if isinstance(lat, (int, float)) and math.isfinite(lat) else None
    parsed = parse_point_answer(pred.get('raw_text') or '', 'strict')
    if not parsed.ok:
        out.update(status='invalid', reason=f'neplatná odpověď: {parsed.reason}')
        return out
    obj = parsed.obj
    out['answer'] = obj
    if not obj['present']:
        out.update(status='rejected', reason='model: předmět není přítomen', selected=obj['object_id'])
        return out
    camera, record = load_calibration(_resolve(dataset, row['calibration_file']))
    plane = Plane.from_dict(row['center_plane'])
    uv = np.asarray(obj['point_px'], float)[None, :]
    center = camera.pixel_to_plane(uv, plane)[0]
    if not np.isfinite(center).all():
        out.update(status='rejected', reason='paprsek neprotíná rovinu předmětu')
        return out
    table = table or Plane.from_dict(row['table_plane'])
    top = float(table.z_at(center[0], center[1])) + float(row['object_height_m'])
    hover = float(cfg['approach']['hover_above_top_m'])
    target = [float(center[0]), float(center[1]), top + hover]
    ws = cfg['workspace']
    inside = ws['x_m'][0] <= target[0] <= ws['x_m'][1] and ws['y_m'][0] <= target[1] <= ws['y_m'][1]
    out.update(selected=obj['object_id'], point_px=obj['point_px'], center_xyz_m=center.tolist(), target_xyz_m=target)
    if not inside:
        out.update(status='rejected', reason=f'cíl {np.round(target[:2], 3).tolist()} je mimo pracovní prostor')
        return out
    out.update(status='accepted', reason='', conversion_ms=(time.monotonic() - t0) * 1000)
    return out


def trial_row(case_id: str, method: str, d: dict, motion: dict | None) -> dict:
    latency = (d.get('model_latency_s') or 0.0) * 1000 + float(d.get('conversion_ms') or 0.0)
    row = {'case_id': case_id, 'method': method, 'decision_status': d['status'],
           'selected_object_id': None, 'predicted_target_xyz_m': None, 'commanded_target_xyz_m': None,
           'robot_reported_tcp_xyz_m': None, 'independent_observed_tcp_xyz_m': None,
           'controller_completed': False, 'observation_to_decision_ms': latency, 'motion_duration_ms': None}
    if d['status'] == 'accepted':
        row['selected_object_id'] = d['selected']
        row['predicted_target_xyz_m'] = d['target_xyz_m']
        if motion is not None:
            row['commanded_target_xyz_m'] = d['target_xyz_m']
            row['motion_duration_ms'] = motion.get('duration_ms', 0.0)
            row['robot_reported_tcp_xyz_m'] = motion.get('final_tcp_xyz_m')
            row['controller_completed'] = bool(motion.get('completed'))
    return row


def cmd_run(args, keys: KeyListener | None = None) -> int:
    cfg = load_config(args.config, validate_for='approach')
    plan_dir = Path(args.plan_dir)
    protocol = read_json(plan_dir / 'protocol.json')
    reference = read_json(plan_dir / 'reference.json')
    cases = read_json(plan_dir / 'cases.json')
    if sha256_file(plan_dir / 'reference.json') != protocol['reference_sha256']:
        raise SystemExit('reference.json neodpovídá protocol.json (změněno po zmrazení)')
    if protocol['mode'] == 'physical' and cfg['robot']['transport'] != 'socket':
        raise SystemExit('fyzický protokol vyžaduje robot.transport: socket')
    if protocol['mode'] == 'ursim' and cfg['robot']['transport'] != 'docker_exec':
        raise SystemExit('protokol ursim vyžaduje vlastní URSim (robot.transport: docker_exec)')
    dataset = Path(cases['dataset'])
    method = protocol['methods'][0]
    preds = {}
    for p in read_jsonl(args.predictions):
        if p.get('method', method) == method:
            preds[p['sample_id']] = p
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    trials_path = out / 'trials.jsonl'
    done_before = {r['case_id'] for r in read_jsonl(trials_path)} if trials_path.exists() else set()
    todo = [c for c in protocol['case_ids'] if c not in done_before
            and (not args.layout or cases['rows'][c]['layout_id'] == args.layout)]
    if not todo:
        raise SystemExit('nic k provedení: všechny vybrané případy už v trials.jsonl jsou (nic se nepřepisuje)')
    log = EventLog(out / 'approach_events.jsonl')
    own_keys = keys is None
    keys = keys or KeyListener()
    keys.start()
    refs = {c['case_id']: c for c in reference['cases']}
    robot = None
    rows = []
    try:
        first_row = cases['rows'][protocol['case_ids'][0]]
        table = Plane.from_dict(first_row['table_plane'])
        operator_ack_real_robot(cfg, keys)
        backend = make_backend(cfg, keys.stop_event, log)
        robot = Robot(cfg, backend, SafetyGuard(cfg, table), keys, log)
        keys.on_stop = lambda reason: robot.stop(reason)
        robot.check_ready()
        tcp = robot.check_tcp('gripper')
        v = min(float(cfg['approach']['speed_mps']), HARD_CAPS['approach_speed_mps'])
        from robot.kinematics import tcp_pose
        ready = tcp_pose(cfg['robot']['ready_q_rad'], cfg['robot']['kinematics'], tcp)   # READY TCP (nominal FK)
        cam0, _ = load_calibration(_resolve(dataset, first_row['calibration_file']))
        robot.guard.camera_center = cam0.center_base
        robot.guard.check_pose(ready, 'ready nad pracovním prostorem')     # before any motion
        if protocol['mode'] == 'physical':
            state_path = dataset.parent / 'state.json'
            restored = read_json(state_path).get('restored_layout') if state_path.exists() else None
            if not args.layout or restored != args.layout:
                raise SystemExit(f'Fyzické přiblížení jde jen po obnově rozmístění: spusť scene_maker --restore-layout '
                                 f'a pak approach run --layout (obnoveno: {restored}, požadováno: {args.layout})')
        if not keys.confirm('První pohyb: robot pojede do domácí polohy. Prostor je volný?'):
            raise StopRequested('obsluha nepotvrdila první pohyb')
        robot.movej_home()
        say(f'Přiblížení: {len(todo)} případů{" rozmístění " + args.layout if args.layout else ""}, metoda {method}, '
            f'rychlost {v} m/s, TCP {np.round(tcp[:3], 4).tolist()}')
        for case_id in todo:
            row = cases['rows'][case_id]
            d = decide(row, preds.get(case_id), dataset, cfg, table)
            motion = None
            record = {'case_id': case_id, 'method': method, 'utc': utc_now(), 'decision': d,
                      'reference_target_xyz_m': refs[case_id]['target_xyz_m'], 'image': row['image'],
                      'tcp_offset': tcp}
            if d['status'] == 'accepted':
                try:
                    robot.guard.check_pose(tool_down_pose(cfg, *d['target_xyz_m']), 'cíl přiblížení')
                except SafetyError as exc:
                    d.update(status='rejected', reason=f'bezpečnostní kontrola: {exc}')
            if d['status'] == 'accepted':
                say(f'\n{case_id}: model ukázal {d["point_px"]} -> cíl {np.round(d["target_xyz_m"], 4).tolist()} m')
                key = keys.ask('Provést přiblížení?', {ENTER: 'ano', 'n': 'ne (zapíše se jako odmítnuto obsluhou)'})
                if key != ENTER:
                    d.update(status='rejected', reason='odmítnuto obsluhou')
            if d['status'] == 'accepted':
                motion = execute(robot, cfg, ready, d['target_xyz_m'], v, log)
                record['motion'] = motion
            else:
                say(f'{case_id}: {d["status"]} - {d.get("reason")}')
            tr = trial_row(case_id, method, d, motion)
            rows.append(tr)
            with trials_path.open('a', encoding='utf-8') as stream:
                import json
                stream.write(json.dumps(tr, ensure_ascii=False) + '\n')
            write_json(out / f'approach_{case_id}.json', record)
            if motion is not None and not motion.get('completed'):
                say('!!! Pohyb se nedokončil (pokus je zapsán jako nedokončený). Zkontroluj robota na pendantu.')
                if keys.ask('Pokračovat dalším případem?', {ENTER: 'ano (robot je zkontrolovaný)', 'a': 'ukončit'}) != ENTER:
                    raise StopRequested('obsluha ukončila po nedokončeném pohybu')
                lift_then_home(robot, ready, keys)
        robot.movej_home()
    except (StopRequested, ProgramStopped) as exc:
        say(f'Zastaveno ({exc}). Rozpracovaný případ se nezapisuje a zůstává otevřený; robot stojí, kde zastavil. '
            'Po kontrole navaž stejným příkazem.')
        log({'event': 'stopped', 'reason': str(exc)})
    finally:
        if robot is not None:
            robot.close()
        if own_keys:
            keys.close()
    all_rows = read_jsonl(trials_path) if trials_path.exists() else []
    done = {r['case_id'] for r in all_rows}
    missing = [c for c in protocol['case_ids'] if c not in done]
    missing_layouts = sorted({cases['rows'][c]['layout_id'] for c in missing})
    write_json(out / 'run_summary.json', {'finished_utc': utc_now(), 'trials': len(all_rows), 'missing_cases': missing,
                                          'missing_layouts': missing_layouts,
                                          'accepted': sum(r['decision_status'] == 'accepted' for r in all_rows),
                                          'completed': sum(r['controller_completed'] for r in all_rows),
                                          'predictions': str(Path(args.predictions).resolve()),
                                          'predictions_sha256': sha256_file(args.predictions)})
    if missing:
        say(f'Zbývá {len(missing)} případů v rozmístěních {missing_layouts}: obnov rozmístění (scene_maker --restore-layout) '
            'a spusť approach.py run znovu s --layout.')
    say(f'Tento běh: {len(rows)} pokusů ({sum(r["controller_completed"] for r in rows)} dokončených pohybů); '
        f'celkem {len(all_rows)}/{len(protocol["case_ids"])}. Vyhodnocení (až budou všechny):\n  python3 '
        f'{Path(__file__).resolve().parents[1] / "eval" / "evaluate_iga_inspection_trials.py"} '
        f'--protocol {plan_dir / "protocol.json"} --reference {plan_dir / "reference.json"} --trials {trials_path} '
        f'--out {out / "evaluation.json"}')
    return 0 if not missing else 4


def execute(robot: Robot, cfg: dict, ready: list, target_xyz: list, v: float, log) -> dict:
    """HOME -> READY (joint) -> TARGET (linear, recorded) -> READY -> HOME.

    ProgramFailed / SafetyError (the controller could not execute the method's command) are recorded as a
    not-completed trial. ProgramStopped / StopRequested (operator stop, protective stop, lost robot state)
    propagate: the run ends and the case stays open (no row is written for it).
    """
    pose = tool_down_pose(cfg, *target_xyz)
    res = {'completed': False}
    try:
        ready = list(robot.movej_ready()['final']['actual_TCP_pose'])
        t_cmd = time.monotonic()
        m = robot.movel(pose, v=v, cap=HARD_CAPS['approach_speed_mps'], purpose='přiblížení', record=True)
        samples = m.pop('samples', [])
        final = m['final']['actual_TCP_pose']
        moving = [s for s in samples if math.sqrt(sum(x * x for x in s['actual_TCP_speed'][:3])) > 0.002]
        res.update({'completed': True, 'duration_ms': m['duration_s'] * 1000, 'final_tcp_pose': final,
                    'final_tcp_xyz_m': final[:3], 'tracking_error_mm': m['tcp_command_error_m'] * 1000,
                    'max_tcp_speed_mps': m['max_tcp_speed_mps'], 't_command_mono': t_cmd,
                    't_motion_start_mono': moving[0]['t_host'] if moving else None,
                    't_arrival_mono': m['t_done_mono'], 'rtde_samples': samples,
                    'rtde_sample_count': len(samples)})
        robot.movel(ready, v=v, cap=HARD_CAPS['approach_speed_mps'], purpose='zpět ready')
        robot.movej_home()
    except ProgramStopped:
        raise
    except (ProgramFailed, SafetyError) as exc:
        log({'event': 'approach_failed', 'error': str(exc)})
        res.update({'completed': False, 'error': str(exc), 'duration_ms': res.get('duration_ms', 0.0)})
        say(f'!!! pohyb nedokončen: {exc}')
    return res


def lift_then_home(robot: Robot, ready: list, keys: KeyListener) -> None:
    """After a failure: confirmed, straight up to the READY height (if inside the safe box), then HOME."""
    if not keys.confirm('Robot se svisle zvedne a pojede domů. Prostor je volný?'):
        raise StopRequested('obsluha nepotvrdila návrat domů')
    keys.clear_stop()
    robot.check_ready()
    pose = robot.tcp_pose()
    try:
        robot.guard.check_pose(pose, 'zdvih')
        if pose[2] < ready[2] - 0.002:
            robot.movel(list(pose[:2]) + [ready[2]] + list(pose[3:]), v=0.05, cap=HARD_CAPS['approach_speed_mps'],
                        purpose='svislý zdvih')
    except SafetyError:
        pass
    robot.movej_home()


def main(argv=None, keys=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('--dataset', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--method', required=True)
    p.add_argument('--mode', choices=MODES, required=True)
    p.add_argument('--session')
    p.add_argument('--cases', type=int)
    p.add_argument('--all-objects', action='store_true')
    p.add_argument('--seed', type=int, default=20261021)
    p.add_argument('--tolerance-mm', type=float, default=10.0)
    p.add_argument('--tracking-mm', type=float, default=2.0)
    p.add_argument('--budget-ms', type=float, default=None)
    for key in ('robot-model', 'robot-serial', 'tool-id', 'calibration-record-id', 'reference-measurement-record-id'):
        p.add_argument('--' + key)
    p.add_argument('--tcp-translation-m', nargs=3)
    p.add_argument('--tcp-rotation-vector-rad', nargs=3)
    r = sub.add_parser('run')
    r.add_argument('--config', required=True)
    r.add_argument('--plan-dir', required=True)
    r.add_argument('--predictions', required=True)
    r.add_argument('--out-dir', required=True)
    r.add_argument('--layout', help='only the cases of this layout (restore it first); rows are appended')
    args = ap.parse_args(argv)
    if args.command == 'plan':
        return cmd_plan(args)
    return cmd_run(args, keys)


if __name__ == '__main__':
    sys.exit(main())
