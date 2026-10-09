#!/usr/bin/env python3
"""Layout metadata -> dataset.jsonl (plan 4.4: no manual labels).

One row per (layout, object): the training label point_px is the projection of the object's
centre (known from the robot's release pose + configured height + table plane) through the
session's calibration; the test reference gt_robot_xyz_m is the robot position itself.
Only layouts with status "ok" are used; discarded layouts are counted in the summary.

Usage: python collect/make_labels.py --session-dir data/S1_20261023T080000Z [--out data/S1.../dataset.jsonl]
"""
from __future__ import annotations

if __package__ in (None, ''):
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import argparse
import json
import os
import sys
from pathlib import Path
from string import Template

import numpy as np

from common.util import read_json, say, sha256_file, utc_now, write_json, write_jsonl
from geometry.camera import load_calibration, object_center_plane, table_plane_from_record
from geometry.shapes import visibility_masks


def answer_json(object_id: str, present: bool, point) -> str:
    obj = {'object_id': object_id, 'present': bool(present)}
    if present:
        obj['point_px'] = [int(point[0]), int(point[1])]
    return json.dumps(obj, separators=(',', ':'))


def rows_for_session(session_dir: Path, out_dir: Path) -> tuple[list[dict], dict]:
    session = read_json(session_dir / 'session.json')
    cfg = session['config']
    calib_path = session_dir / 'calibration.json'
    camera, record = load_calibration(calib_path)
    calib_sha = sha256_file(calib_path)
    table = table_plane_from_record(record, cfg['table'].get('z_m'))
    template = Template(cfg['prompt']['template'])
    objects = {o['id']: o for o in cfg['objects']}
    rows, counts = [], {'ok': 0, 'discarded': 0, 'other': 0}
    rel = lambda p: os.path.relpath(p, out_dir)
    for meta_path in sorted((session_dir / 'layouts').glob('*/meta.json')):
        meta = read_json(meta_path)
        status = meta.get('status')
        counts[status if status in counts else 'other'] += 1
        if status != 'ok':
            continue
        ldir = meta_path.parent
        image = ldir / meta['files']['rgb']
        w, h = camera.width, camera.height
        recs = {o['id']: o for o in meta['objects']}
        placed = [{'obj': objects[i], 'x': o['x'], 'y': o['y'], 'yaw': o['yaw_rad']} for i, o in recs.items()
                  if o['where'] in ('table', 'parking')]
        vis = visibility_masks(camera, placed, table, scale=0.5)
        for oid in sorted(recs):
            o = recs[oid]
            obj = objects[oid]
            present = o['where'] == 'table'
            plane = object_center_plane(table, obj['height_m'])
            row = {'sample_id': f'{session["session"]}_{meta["layout_id"]}_{oid}', 'session': session['session'],
                   'layout_id': meta['layout_id'], 'layout_index': meta['layout_index'],
                   'condition': meta.get('condition', meta.get('scheduled_condition')),
                   'object_id': oid, 'object_name': obj['name'],
                   'query': template.substitute(name=obj['name'], object_id=oid, width=w, height=h),
                   'present': present, 'object_height_m': obj['height_m'],
                   'center_plane': plane.to_dict(), 'table_plane': table.to_dict(),
                   'occluded': oid == meta.get('occluded_id'),
                   'occluded_fraction_est': float(vis[oid]['occluded_fraction']) if oid in vis else None,
                   'image': rel(image), 'image_size': [w, h],
                   'depth_image': rel(ldir / meta['files']['depth_aligned_mm']) if 'depth_aligned_mm' in meta['files'] else None,
                   'calibration_file': rel(calib_path), 'calibration_sha256': calib_sha,
                   'robot_frame': 'base', 'pixel_convention': 'OpenCV (pixel centres at integers)'}
            if present:
                c = np.array(o['center_xyz_m'], float)
                uv = camera.project(c[None, :])[0]
                inside = bool(camera.in_image(uv[None, :])[0])
                row.update({'point_px': [int(round(uv[0])), int(round(uv[1]))], 'point_px_float': uv.tolist(),
                            'point_in_image': inside, 'gt_robot_xyz_m': c.tolist(), 'gt_top_z_m': o['top_z_m'],
                            'hover_target_xyz_m': [c[0], c[1], o['top_z_m'] + float(cfg['approach']['hover_above_top_m'])],
                            'release_tcp_pose': o.get('release_tcp_pose')})
                row['answer'] = answer_json(oid, True, row['point_px'])
            else:
                row.update({'point_px': None, 'point_px_float': None, 'gt_robot_xyz_m': None, 'gt_top_z_m': None,
                            'hover_target_xyz_m': None, 'parking_xy_m': [o['x'], o['y']]})
                row['answer'] = answer_json(oid, False, None)
            rows.append(row)
    return rows, counts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--session-dir', required=True, action='append', help='may be repeated')
    ap.add_argument('--out', help='dataset.jsonl (default: <first session>/dataset.jsonl)')
    args = ap.parse_args(argv)
    dirs = [Path(d).resolve() for d in args.session_dir]
    out = Path(args.out).resolve() if args.out else dirs[0] / 'dataset.jsonl'
    if out.exists():
        raise SystemExit(f'{out} už existuje - zvol nový název (nic se nepřepisuje)')
    out.parent.mkdir(parents=True, exist_ok=True)
    all_rows, summary = [], {'created_utc': utc_now(), 'sessions': {}}
    for d in dirs:
        rows, counts = rows_for_session(d, out.parent)
        all_rows += rows
        summary['sessions'][str(d)] = {'layouts': counts, 'rows': len(rows),
                                       'present': sum(r['present'] for r in rows),
                                       'absent': sum(not r['present'] for r in rows),
                                       'occluded': sum(bool(r['occluded']) for r in rows),
                                       'point_outside_image': sum(r.get('point_in_image') is False for r in rows)}
    write_jsonl(out, all_rows)
    summary['dataset'] = str(out)
    summary['dataset_sha256'] = sha256_file(out)
    write_json(out.with_name(out.stem + '_summary.json'), summary)
    for d, s in summary['sessions'].items():
        say(f'{d}: rozmístění {s["layouts"]}, řádků {s["rows"]} (přítomné {s["present"]}, nepřítomné {s["absent"]}, '
            f'zakryté {s["occluded"]}, bod mimo obraz {s["point_outside_image"]})')
    say(f'-> {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
