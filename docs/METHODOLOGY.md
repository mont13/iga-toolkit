# Methodology: a small workplace dataset and a before/after comparison

This is the repeatable procedure implemented by the toolkit. It follows the measurement protocol of
project IGA26-PEF-DP-009, written before any real data were collected (Czech original:
[cs/PROTOKOL.md](cs/PROTOKOL.md)). The step-by-step guide for the person at the robot is
[cs/NAVOD_LABORATOR.md](cs/NAVOD_LABORATOR.md) (Czech).

**Question.** How many real images from the workplace are needed for a model to improve in three numbers:
validity of its answer (%), response time (s) and position error (mm)?

**Status.** The procedure has been run in the UR controller simulator (URSim) and on synthetic images. It
has not yet been run as a whole on a physical robot; only the arm interface has been used there, by a
separate laboratory application (see Verification in the [README](../README.md)).

## 1. Principle

```text
robot places the objects itself -> camera image -> model answer (point in the image) -> three numbers -> robot approach
```

* The robot knows the pose of its gripper to a fraction of a millimetre. When it places an object itself,
  it knows where the object is. The point for training is the projection of that position into the image
  through the camera calibration; the reference for the test is the position itself. Nothing is annotated
  by hand.
* The model shows a point in the image and says whether the object is present:
  `{"object_id": ..., "present": true, "point_px": [u, v]}` or `{"object_id": ..., "present": false}`.
  Metres are computed by geometry: the ray from the camera through the point is intersected with the
  horizontal plane at the height of the object's centre, in robot coordinates. The model does not have to
  learn the conversion to metres.

## 2. Equipment

* A camera with fixed focus on a tripod (designed for an OAK-D SR PoE with RGB and ToF; intrinsics from
  the camera's factory calibration or from 20 chessboard images, `calib/intrinsics.py`).
* A UR robot with a gripper that can be commanded from the PC (designed for a UR5e with a Robotiq 2F-140).
* Three objects: at most 80 mm wide, light, matte, standing by themselves, colours distinct from each other
  and from the table; no ball. Heights measured with a calliper.
* A pointer (pencil or pin) that the gripper holds firmly, for the calibration.
* A person at the robot with a hand on the emergency stop during every run.

## 3. Calibration with the pointer (about 15 minutes per camera set-up)

1. Measure the pointer TCP on the pendant (4-point method) and make it the active TCP.
2. Table plane: the operator jogs the pointer onto the table with the pendant, ideally in the 4 corners
   of the workspace, and confirms each touch; the program itself does not move the robot
   (`calib/pointer_calibration.py table`).
3. The robot moves the pointer slowly (at most 0.1 m/s, every move confirmed) to 8 points in the camera
   view, 4 at 2 cm and 4 at 10 cm above the table. At each point the operator clicks the pointer tip in
   the image (zoom window). `solvePnP` gives the camera pose in robot coordinates
   (`calib/pointer_calibration.py run`).
4. Two more points check the result. **Gates:** RMS reprojection error on the 8 points at most 1.5 px and
   both check points within 2 mm; otherwise the calibration is repeated. With a click accuracy of about
   0.5 px the 2 mm gate rejects about 5 % of good calibrations, so a narrow failure is repeated.
5. The camera is not moved afterwards. If it moves, the background check stops the collection; a new
   calibration and a new session follow.

## 4. Autonomous collection

For every layout the robot, for each object in turn, picks it up from its current place, carries it at
least 100 mm above the tallest standing object, puts it down at a new random place, opens and leaves;
then it moves out of the camera view (HOME) and the camera takes the image. Rules:

* places are random, at least 100 mm apart (also at every intermediate step, against objects not moved
  yet) and at least 60 mm from the edge of the workspace; boxes get a random rotation;
* **absent object**: put on a parking place on the table outside the camera view;
* **occlusion**: about one third of the layouts without an absent object place one object so that it
  covers 15-60 % of another one from the camera's point of view (estimated from silhouettes); when the
  camera geometry does not allow it, the layout is recorded as normal with a note;
* the schedule of conditions is drawn before the collection (`plan.json`, seed in the configuration);
* speed at most 0.25 m/s, also for joint moves; the first 2 layouts of every run at half speed with
  every transfer confirmed by the operator;
* every 10 layouts and after every recovery the objects are centred in the gripper by two grasps rotated
  by 90°.

**Checks during the collection.**

* After every layout the program checks that the colour of each object is present inside its projected
  silhouette. On a mismatch (object fell or moved) the layout is discarded: it stays on disk with status
  `discarded` and a replacement with the same condition is appended to the schedule.
* An image is not saved if it is blurred, over-exposed, or if the background moved against the first
  image of the session (camera moved).

**Sessions.**

| Session | Layouts | Of them with an absent object | Purpose |
|---|---:|---:|---|
| S1 | 50 | 10 | training (subsets of 10, 20 and 40 layouts) |
| S2 | 10 | 2 | choice of epochs, learning rate and detector threshold |
| S3 | 40 | 10 | test: another day or other light, camera removed, mounted again and recalibrated |

*Change of 9 October 2026 (before any data were collected):* S2 has 2 layouts with an absent object
instead of 0. Without them the detector threshold cannot be chosen on S2: the presence accuracy on S2 is
the same for every threshold, the lowest threshold always wins and the detector then accepts every absent
object on S3. This was found in a test run of the whole path on synthetic data.

Commands: `collect/scene_maker.py --session S1|S2|S3` (`--plan-only` checks the plan without the robot).

**A session in several folders.** If the camera moves during a session, the collection stops and continues
after a new calibration in a new session folder (for example `S1_<UTC 1>` and `S1_<UTC 2>`), each with its
own `calibration.json` and `dataset.jsonl`. For fine-tuning and evaluation the folders of one session are
listed explicitly, one option per folder (`train/pipeline.py --s1 <folder 1> --s1 <folder 2>`, the same for
`--s2` and `--s3`); several folders of one session found automatically are an error, so a person decides
what belongs to the session. The rows are merged; `sample_id` and `layout_id` get the folder name as a
prefix (`<folder>/<id>`) and the original values stay in `source_sample_id`, `source_layout_id` and
`source_dir`. The `dataset.jsonl` files themselves are not changed.

**Fallback when the gripper cannot be commanded from the PC.** The operator places the objects on outlines
that the program shows in the camera image, and the robot measures each object by touching the centre of
its top face with the pointer (1 mm steps, every step a key press). Same schedule, same checks, same
`dataset.jsonl` (`collect/manual_measure.py`, Czech guide [cs/ZALOZNI_REZIM_4_8.md](cs/ZALOZNI_REZIM_4_8.md)).
The reference is then the operator-centred touch, which is a deviation to be recorded in the protocol, and
the robot approach (section 8) is not possible.

## 5. Labels

* Object centre: x and y from the robot TCP at release; z = table plane (from the pointer touches) + half of
  the object height from the configuration.
* `point_px`: projection of the centre through the calibration of the session (OpenCV convention, pixel
  centres at integers).
* Reference for the test: the centre position from the robot.
* `collect/make_labels.py` writes `dataset.jsonl`, one row per layout and object, including the target
  answer used for training.

## 6. Fine-tuning

* Model Qwen2.5-VL-3B-Instruct at a fixed revision; LoRA rank 16, alpha 32, dropout 0.05 on the q/k/v/o
  projections of the language model (the same setting as the authors' earlier synthetic experiment). The
  training target is the answer JSON with the point in the image.
* Training sets: 10, 20 and 40 layouts of S1, each with 3 seeds. For one seed the subsets are nested
  (10 within 20 within 40); they differ between seeds.
* Number of epochs and learning rate are chosen **once on S2** and then not changed.
* S3 is opened **once**, after the detector threshold, the epochs, the learning rate and all adapters
  have been fixed on S1/S2. `train/pipeline.py` runs the steps in this fixed order and records the
  opening of S3.
* Images are not downscaled, so the model's pixel frame equals the camera's pixel frame.

## 7. Comparison before and after

All methods on the same S3 images:

1. zero-shot detector without training (OWLv2): centre of the box -> metres; threshold chosen on S2;
2. base Qwen2.5-VL-3B with the point-in-the-image answer;
3. base Qwen with the original prompt asking for metres, read strictly and leniently;
4. LoRA fine-tuned on 10, 20 and 40 layouts of S1, three seeds each.

**Three numbers.**

| Number | Definition |
|---|---|
| validity of the answer | strict JSON according to the schema; next to it the reading after removing code-block fences |
| response time | separate process, warm-up, 100 queries; median and 95th percentile |
| position error | horizontal error in mm; median and 90th percentile |

**Primary outcome:** success within 10 mm, i.e. horizontal error at most 10 mm with the correct object and
`present: true`, divided by the number of queries with the object present. The threshold was fixed before
any data. Secondary: success within 5 and 20 mm, correct object, presence (false accept, false reject).
The denominator is always all queries; a missing or invalid answer is a failure.

**Intervals:** 95 % bootstrap over layouts (all queries of one layout are resampled together), B = 2000,
seed 0 (`eval/evaluate.py`).

**Curve:** the three numbers and the success within 10 mm as a function of the number of real training
layouts: 0 (base model), 10, 20 and 40, three seeds each. This answers the project question. If
fine-tuning on 10 layouts does not help, that is a result and stays in the curve.

## 8. Robot approach

* The cohort is frozen before the first motion (`robot/approach.py plan`): one random present object per
  S3 layout, 20-30 cases. The approach works with the original ids of the session dataset; all answers
  produced by `train/pipeline.py` carry them in `source_sample_id`.
* The target lies 10 cm above the top face of the object. Speed at most 0.1 m/s; every motion is
  confirmed by the operator. The trajectory is recorded over RTDE.
* An invalid answer or `present: false` is not executed and stays in the denominator.
* Evaluation with a target tolerance of 10 mm and a tracking tolerance of 2 mm
  (`eval/evaluate_iga_inspection_trials.py`).

## 9. What must not be tuned on the test set

Thresholds, epochs, learning rate, prompt, object heights, calibration and the selection of layouts are
fixed on S1/S2. S3 is opened once. Failures and null results stay in the results. Any change after S3 has
been opened is not allowed; every deviation from the protocol is written into the protocol with the date
and the reason.

## 10. Limitations

* The reference comes from the robot's encoders, not from an independent measurement.
* Object heights come from the configuration; ToF depth is optional.
* The 2 mm calibration check gate rejects about 5 % of good calibrations at 0.5 px click accuracy.
* The procedure has been executed only in URSim (UR3 model) and on synthetic images so far.

## References in the code

Comments in the code refer to the sections of the project plan and to its work packages: plan 4.5 =
fixed decisions (answer format, success threshold, counts, speeds; sections 1, 4 and 7 here), 4.6 =
compared methods (section 7), 4.7 = checks (sections 3 and 4), 4.8 = fallback without the gripper
(section 4); A5 = calibration, collection and labels, A6 = fine-tuning and evaluation, A7 = robot
approach (section 8).

## Commands at a glance

| Step | Command |
|---|---|
| checks before the lab day | `robot/check_robot.py status / gripper / move-test`, `capture/capture.py --selftest` |
| table plane, calibration | `calib/pointer_calibration.py table`, `calib/pointer_calibration.py run` |
| collection | `collect/scene_maker.py --session S1` (fallback: `collect/manual_measure.py`) |
| labels | `collect/make_labels.py --session-dir data/S1_<UTC>` |
| fine-tuning and all methods on S3 | `train/pipeline.py --data <S1, S2, S3 folders> --run <new folder>` |
| evaluation of saved answers | `eval/evaluate.py --dataset ... --predictions ... --session S3` |
| robot approach | `robot/approach.py plan`, `collect/scene_maker.py --restore-layout`, `robot/approach.py run`, `eval/evaluate_iga_inspection_trials.py` |
