# data_gen: synthetic data with a known camera

* `renderer.py` - deterministic triangle rasterizer of the authors' synthetic experiments: three objects
  (red sphere, blue cube, green cylinder) on a virtual table plane at z = 0.10 m, an exact pinhole camera
  640 x 480 px (f = 790 px), z-buffer, simple shading, a layout sampler with a fixed seed
  (`object_poses(layout_id)`) and the original prompt that asks for metres (`prompt()`).
  The original experiments composited the objects onto private room photographs; that part is not
  included, this version renders on a flat background.
* `camera.json` - the same camera as JSON (renderer convention: pixel centres at u + 0.5, v + 0.5).
* `render_dataset.py` - builds a session in the toolkit format from the renders: `calibration.json`
  (OpenCV convention, pixel centres at integers, so cx = W/2 - 0.5), `images/*.png`, depth in mm,
  object index maps and `dataset.jsonl` with `point_px`, `gt_robot_xyz_m` and the target answer.

```bash
python data_gen/render_dataset.py --out runs/render_S3 --layouts 5 --prefix demo --session S3
```

Every layout contains all three objects without occlusion (the sampler rejects overlapping projections),
so absent objects and occlusion are not covered by these data. They are used by
`tests/test_render_geometry.py` (point -> metres within 2 mm) and by `examples/synthetic_demo.py`.
