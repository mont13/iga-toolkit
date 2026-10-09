#!/usr/bin/env python3
"""Synthetic session from the project renderer (known camera), in the toolkit's dataset format.

Renderer: data_gen/renderer.py next to this file (override with the environment variable IGA_RENDERER).
Its pixel convention has pixel centres at (u+0.5, v+0.5); the OpenCV convention used by the toolkit
has them at integers, so cx_cv = W/2 - 0.5, cy_cv = H/2 - 0.5.

Writes <out>/calibration.json, <out>/images/*.png, <out>/dataset.jsonl (+ object maps and depth for checks).
Every layout contains all three objects (no absent objects, no occlusion), flat background.
Usage (toolkit root): python data_gen/render_dataset.py --out runs/render_S3 --layouts 5 --prefix demo --session S3
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from collect.make_labels import answer_json                 # noqa: E402
from common.util import sha256_file, write_json, write_jsonl  # noqa: E402
from geometry.camera import CALIBRATION_SCHEMA, CameraModel  # noqa: E402
from geometry.planes import Plane                           # noqa: E402

RENDERER = os.environ.get('IGA_RENDERER', str(Path(__file__).resolve().with_name('renderer.py')))
NAMES = {'red_sphere': 'red sphere', 'blue_cube': 'blue cube', 'green_cylinder': 'green cylinder'}
HOVER = 0.10


def load_renderer():
    spec = importlib.util.spec_from_file_location('iga_renderer', RENDERER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def renderer_camera(R) -> CameraModel:
    K = np.array([[R.F, 0, R.W / 2 - 0.5], [0, R.F, R.H / 2 - 0.5], [0, 0, 1.0]])
    rvec, tvec = CameraModel.pose_from_T_base_to_cam(R.CAMERA['T_virtual_base_to_optical'])
    return CameraModel(K, np.zeros(5), R.W, R.H, rvec, tvec, {'source': 'renderer'})


def render_with_map(R, objects):
    """Like renderer.render(None, objects) but also returns the object index map."""
    rgb = np.full((R.H, R.W, 3), [164, 171, 181], np.uint8)
    depth = np.full((R.H, R.W), np.inf)
    omap = np.full((R.H, R.W), -1, np.int16)
    table = np.array([[.225, -.15, R.PLANE_Z], [.475, -.15, R.PLANE_Z], [.475, .15, R.PLANE_Z], [.225, .15, R.PLANE_Z]])
    R.draw_mesh(rgb, depth, omap, table, [(0, 1, 2), (0, 2, 3)], (204, 204, 195), -1)
    for i, obj in enumerate(objects):
        v, f = R.mesh(obj['object_id'], obj['height_m'], obj['center_xyz_m'], obj['yaw_rad'])
        R.draw_mesh(rgb, depth, omap, v, f, R.COLORS[i], i)
    return rgb, depth, omap


def build(out: Path, n_layouts: int, prefix: str, session: str = 'S3') -> dict:
    R = load_renderer()
    cam = renderer_camera(R)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'images').mkdir(exist_ok=True)
    table = Plane.horizontal(R.PLANE_Z)
    calib = {'schema': CALIBRATION_SCHEMA, 'status': 'PASS', 'intrinsics_source': 'synthetic renderer (exact)',
             **cam.to_dict(), 'table_plane': table.to_dict(), 'renderer': RENDERER,
             'renderer_sha256': sha256_file(RENDERER)}
    write_json(out / 'calibration.json', calib)
    calib_sha = sha256_file(out / 'calibration.json')
    rows = []
    for i in range(n_layouts):
        layout_id = f'{prefix}_{i:04d}'
        objects = R.object_poses(layout_id)
        rgb, depth, omap = render_with_map(R, objects)
        img_path = out / 'images' / f'{layout_id}.png'
        cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(out / 'images' / f'{layout_id}_objmap.npy', omap)
        depth_mm = np.where(np.isfinite(depth), np.round(depth * 1000), 0).astype(np.uint16)
        cv2.imwrite(str(out / 'images' / f'{layout_id}_depth.png'), depth_mm)
        for k, obj in enumerate(objects):
            c = np.asarray(obj['center_xyz_m'], float)
            uv = cam.project(c[None, :])[0]
            h = float(obj['height_m'])
            row = {'sample_id': f'{session}_{layout_id}_{obj["object_id"]}', 'session': session, 'layout_id': layout_id,
                   'layout_index': i + 1, 'condition': 'normal', 'object_id': obj['object_id'],
                   'object_name': NAMES[obj['object_id']],
                   'query': f'Where is the {NAMES[obj["object_id"]]}?', 'present': True, 'object_height_m': h,
                   'center_plane': table.shifted_up(h / 2).to_dict(), 'table_plane': table.to_dict(),
                   'occluded': False, 'occluded_fraction_est': 0.0,
                   'image': f'images/{layout_id}.png', 'image_size': [R.W, R.H],
                   'depth_image': f'images/{layout_id}_depth.png', 'calibration_file': 'calibration.json',
                   'calibration_sha256': calib_sha, 'robot_frame': 'base (virtual_base of the renderer)',
                   'pixel_convention': 'OpenCV (pixel centres at integers)',
                   'point_px': [int(round(uv[0])), int(round(uv[1]))], 'point_px_float': uv.tolist(),
                   'point_in_image': True, 'gt_robot_xyz_m': c.tolist(), 'gt_top_z_m': R.PLANE_Z + h,
                   'hover_target_xyz_m': [c[0], c[1], R.PLANE_Z + h + HOVER],
                   'renderer_target_xyz_m': obj['target_xyz_m'], 'renderer_object_index': k,
                   'renderer_projection_px': (R.project(c[None, :])[0][0] - 0.5).tolist()}
            row['answer'] = answer_json(obj['object_id'], True, row['point_px'])
            rows.append(row)
    write_jsonl(out / 'dataset.jsonl', rows)
    return {'rows': len(rows), 'layouts': n_layouts, 'dir': str(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--layouts', type=int, default=5)
    ap.add_argument('--prefix', default='a7')
    ap.add_argument('--session', default='S3')
    args = ap.parse_args()
    print(json.dumps(build(Path(args.out), args.layouts, args.prefix, args.session)))


if __name__ == '__main__':
    main()
