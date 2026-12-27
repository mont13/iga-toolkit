# iga-toolkit

Version 1.0.1 · License: MIT · Project IGA26-PEF-DP-009, Faculty of Business and Economics,
Mendel University in Brno

Tools for a small, repeatable "before and after" study of robot targeting from a single camera image:

* a UR robot builds every scene itself (it places three objects at random positions), so every object
  position is known from the robot and the labels need no manual annotation;
* a camera-to-robot calibration with a pointer held by the gripper (8 points + 2 check points);
* a model answers with a point in the image (`{"object_id", "present", "point_px"}`); geometry converts the
  point to robot coordinates;
* evaluation with three numbers: validity of the answer, response time, position error in millimetres,
  with bootstrap intervals over layouts; a zero-shot detector (OWLv2) as the reference without training;
* LoRA fine-tuning of Qwen2.5-VL-3B-Instruct on the collected `dataset.jsonl` (GPU server);
* the robot approaching a point 10 cm above the object from a model answer;
* a synthetic renderer with a known camera for tests and for the demo.

The procedure is described in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

**Status: the calibration, collection and approach programs were tested only in the UR controller simulator
(URSim e-Series 5.22, UR3 model) and on synthetic images. On a physical robot only the arm interface has
been used: a separate laboratory application moved a UR5e through `robot/ur_backend.py` and `robot/rtde.py`
on 13 November 2026.** See [Verification](#verification) and [Limitations](#limitations).

## Contents

| Folder | What |
|---|---|
| `capture/` | camera frames (OAK-D SR PoE via DepthAI v3, any OpenCV camera, a folder of images), quality checks (sharpness, exposure, moved background) |
| `calib/` | intrinsics (OAK factory data or chessboard), pointer calibration (8 points + 2 check points, solvePnP), table plane by touching |
| `collect/` | `scene_maker.py` autonomous collection, `manual_measure.py` fallback (objects placed by hand, measured with the pointer), `make_labels.py` -> `dataset.jsonl` |
| `geometry/` | pixel -> robot coordinates (ray to the plane at the object's centre height), optional ToF depth |
| `eval/` | metrics with layout bootstrap (`evaluate.py`), zero-shot detector reference OWLv2 / Grounding DINO (`zero_shot.py`), evaluator of robot approach trials (`evaluate_iga_inspection_trials.py`) |
| `robot/` | UR interface (RTDE + URScript, Robotiq 2F-140 over the URCap XML-RPC interface), safety checks, `approach.py`, `check_robot.py`, URSim adapter `ursim_docker.py` |
| `train/` | LoRA fine-tuning and inference of Qwen2.5-VL-3B on `dataset.jsonl`, response time, table and curve; `pipeline.py` runs the whole path in a fixed order (GPU server) |
| `data_gen/` | synthetic renderer with a known camera and a builder of `dataset.jsonl` from its renders ([data_gen/README.md](data_gen/README.md)) |
| `examples/` | synthetic demo: renders -> `dataset.jsonl` -> zero-shot detector -> evaluation ([examples/README.md](examples/README.md)) |
| `config/` | example configurations: `lab_ur5e.example.yaml` (lab), `ursim.example.yaml` (URSim and the offline tests) |
| `docs/` | `METHODOLOGY.md`; `cs/` the original measurement protocol and lab guides in Czech |
| `tests/` | offline tests (no robot, camera or GPU); `tests/ursim/` runners for a URSim container |

## Installation

Python 3.10 or newer (tested on Linux).

```bash
git clone <repository-url> iga-toolkit
cd iga-toolkit
python3 -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # core: numpy, scipy, opencv-python, pyyaml, pillow, pytest
```

Optional parts:

```bash
pip install -r requirements-oak.txt  # OAK-D SR PoE camera (DepthAI v3), lab PC only
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-eval.txt # zero-shot detector and the demo (torch, transformers), CPU is enough
```

Fine-tuning (`train/`) needs a CUDA GPU with at least 16 GB free memory and its own pinned environment,
see `train/requirements-train.txt`.

`opencv-python` (with GUI) is needed for clicking during the calibration. On a headless server
without OpenGL libraries `import cv2` may fail; there `opencv-python-headless` works for everything
except the clicking.

## Quick start: synthetic demo (about 10 minutes, CPU)

After the installation above (core + `requirements-eval.txt`):

```bash
python examples/synthetic_demo.py --out runs/demo
```

The script renders 4 validation layouts (session S2) and 8 test layouts (session S3) with the project
renderer, runs the zero-shot detector OWLv2 without any training, chooses its score threshold on S2,
answers on S3 and evaluates the answers. The first run downloads the OWLv2 weights (about 0.6 GB) into
the Hugging Face cache. In a fresh virtual environment on a 24-core Linux PC the installation took
about 1.5 minutes and the demo about 2.7 minutes including the download. Output of that run (the times
depend on the machine, the other numbers should not):

```text
== result (synthetic software check, not a measurement)
Test set S3: 24 queries in 8 layouts; method owlv2_zero_shot (no training), threshold 0.01 chosen on S2.
  validity of the answer (strict JSON):  100.0 %
  response time (median / p95):          4.23 s / 5.39 s
  position error (median / p90):         0.9 mm / 19.9 mm
  success within 10 mm:                  66.7 %  (95 % CI over layouts 66.7 % - 66.7 %)
  success within 5 / 20 mm:              66.7 % / 87.5 %
```

Results are written to `runs/demo/test/eval/` (`summary.json`, `table.md` with Czech column names,
`rows.jsonl`). The synthetic layouts always contain all three objects on a flat background, so the
demo exercises the software path only; presence detection and occlusion are not tested by it (and the
threshold chosen on S2 is simply the lowest one of the grid).
Use `--test-layouts` / `--val-layouts` to change the size.

## Tests

```bash
python -m pytest -q
```

About 120 tests, about a minute, no robot, camera or GPU: geometry, configuration limits, URScript, the
robot protocol against a fake controller, planner invariants, the whole chain on a mock robot with
virtual objects (including a dropped object and a moved camera), the evaluator, the fine-tuning code
without a model (including a session split into two folders), and point-to-metre conversion on renders
of the project renderer. In a fresh environment set up as above all tests pass except two skipped tests
and one expected failure. The expected failure documents a finding (see [Verification](#verification));
one test is skipped because it needs URSim run logs that are not part of this repository, one because it
needs matplotlib (installed with `train/requirements-train.txt`).

## Using it in a lab

The full procedure is in [docs/METHODOLOGY.md](docs/METHODOLOGY.md); the step-by-step guide for the
person at the robot is in Czech: [docs/cs/NAVOD_LABORATOR.md](docs/cs/NAVOD_LABORATOR.md).

### Configuration

Copy `config/lab_ur5e.example.yaml` to `config/lab.yaml` (ignored by git). Every value left `null` blocks
motion until it is filled, on purpose. Units are metres and radians in the robot **base** frame
(the pendant shows millimetres).

| Key | How to get it |
|---|---|
| `robot.host` | IP address of the UR controller |
| `robot.home_q_rad` | jog the robot to a HOME pose **outside the camera view**, run `python robot/check_robot.py pose --config config/lab.yaml` |
| `robot.ready_q_rad` | the same for READY: above the workspace centre, tool pointing down, 15-20 cm above the tallest object (all linear moves start here) |
| `robot.kinematics` | e.g. `UR5e` (nominal kinematics used to cap the TCP speed of joint moves at 0.25 m/s and to check their swept path) |
| `workspace.x_m`, `workspace.y_m` | free table rectangle (about 300 x 400 mm) reachable by the robot and fully in the camera view |
| `safety.motion_box_m` | box the TCP must never leave (workspace + parking + the space above; not the camera tripod) |
| `parking.slots_xy_m` | place on the same table **outside the camera view** ("absent" object) |
| `centering.insert_xy_m` | a mark on the table where objects are put down at the start |
| `objects` | for each of the 3 objects: English `name` for the query (e.g. `red box`), `shape`, `size_m`, `height_m` (calliper), `grasp_height_m` |
| `tcp.pointer_expected_m`, `tcp.gripper_expected_m` | TCP values from the pendant (pointer measured with the 4-point method) |
| `gripper.*` geometry | opening width, finger thickness/width/length, closing axis (checked with `check_robot.py gripper`) |
| `camera` | `type: oak` (optionally `oak.ip`) or `type: opencv`; exposure/white balance after the lights are set |
| `calibration_file` | written by the calibration step |

Hard limits that a configuration cannot raise: 0.25 m/s during collection (also for joint moves, via
kinematics), 0.10 m/s for the approach and the calibration, placements at least 100 mm apart at every
step, the carried object at least 100 mm above the tallest standing object, TCP at least 15 mm above the
table. Joint moves go only to HOME and READY; linear moves must start and end inside
`safety.motion_box_m`. The gripper is activated once per run after an explicit confirmation (activation
moves the fingers); a command to a non-activated gripper is refused. Programs for the physical robot must
run in a terminal (stop keys act immediately), not from an IDE.

### Order of a lab day

```bash
# 0. checks (no motion; then gripper and a 2 cm test move, each confirmed with Enter)
python robot/check_robot.py status --config config/lab.yaml
python robot/check_robot.py gripper --config config/lab.yaml
python robot/check_robot.py move-test --config config/lab.yaml
python capture/capture.py --config config/lab.yaml --selftest --out data/camera_selftest

# 1. calibration with the pointer (table plane by touching, then 8 + 2 points with clicks)
python calib/pointer_calibration.py table --config config/lab.yaml --out data/table_plane.json
python calib/pointer_calibration.py run --config config/lab.yaml --table data/table_plane.json
#    -> put the printed calibration.json into config: calibration_file

# 2./3. dry run of the plan, then autonomous collection (sessions S1, S2; S3 on another day)
python collect/scene_maker.py --config config/lab.yaml --session S1 --plan-only
python collect/scene_maker.py --config config/lab.yaml --session S1
#    fallback if the gripper cannot be commanded from the PC: objects placed by hand, measured with the pointer
python collect/manual_measure.py --config config/lab.yaml --session S1
python collect/make_labels.py --session-dir data/S1_<timestamp>

# 4. evaluation of saved model answers (any computer)
python eval/evaluate.py --dataset data/S3_<ts>/dataset.jsonl --predictions answers.jsonl --out-dir results/S3 --session S3

# fine-tuning + evaluation of all compared methods (GPU server, >= 16 GB free VRAM; S3 is opened only
# after the OWLv2 threshold, the epochs/learning rate and all adapters were chosen/trained on S1/S2)
python train/pipeline.py --data <folder with S1_*, S2_*, S3_*> --run <new run folder> --hf-home <model cache>
#    a session collected in two folders (new calibration in the middle) is listed explicitly:
#    ... --s1 <data>/S1_<UTC 1> --s1 <data>/S1_<UTC 2>          (see "Fine-tuning" below)

# 5. approach from saved model answers on a test session; the cohort is frozen first
python robot/approach.py plan --dataset data/S3_<ts>/dataset.jsonl --out-dir data/approach_plan \
    --method <model> --mode physical --robot-model UR5e --robot-serial <...> --tool-id <...> \
    --calibration-record-id <...> --reference-measurement-record-id <...> \
    --tcp-translation-m <x y z> --tcp-rotation-vector-rad <rx ry rz>      # prints the layouts in order
#    for every layout L printed by "plan": rebuild it, then approach its cases (rows are appended)
python collect/scene_maker.py --config config/lab.yaml --resume data/S3_<ts> --restore-layout L
python robot/approach.py run --config config/lab.yaml --plan-dir data/approach_plan \
    --predictions answers.jsonl --out-dir data/approach_run --layout L
#    when all layouts are done:
python eval/evaluate_iga_inspection_trials.py --protocol data/approach_plan/protocol.json \
    --reference data/approach_plan/reference.json --trials data/approach_run/trials.jsonl \
    --out data/approach_run/evaluation.json
```

Stop keys during any motion: `q`, `Esc` or space (stops the robot program). This software stop does
**not** replace the emergency stop button, which a person holds during the whole run.

### Fine-tuning (`train/`)

`train/pipeline.py` runs the steps in a fixed order, each as a separate process, resumable, nothing is
overwritten: input check -> OWLv2 threshold on S2 -> epochs and learning rate chosen once on S2 -> LoRA
adapters (10, 20 and 40 layouts of S1, seeds 61, 62, 63) -> S3 is opened: answers of all compared methods
-> response time (separate process, warm-up, 100 queries) -> `eval/evaluate.py` -> table and curve. It needs
a CUDA GPU with at least 16 GB free memory and the pinned environment of `train/requirements-train.txt`.

A session collected in several folders (for example after a new calibration in the middle of the
collection) is listed explicitly, one option per folder: `--s1 <folder 1> --s1 <folder 2>` (the same for
`--s2` and `--s3`). The check step merges the rows into `<run>/datasets/S1.jsonl`, `S2.jsonl`, `S3.jsonl`,
which all later steps read; `sample_id` and `layout_id` get the folder name as a prefix and the original
values stay in `source_sample_id`, `source_layout_id` and `source_dir`. Several folders of one session
found automatically are an error with the command to use. All answers (Qwen methods from
`train/predict.py`, zero-shot detector from `eval/zero_shot.py`) also carry `source_sample_id`; the robot
approach on the original session dataset needs this original id.

`python tests/train_smoke.py --data <folder with S1_*, S2_*, S3_*> --run <new folder> --hf-home <cache>` runs
the whole path on CPU with a tiny random Qwen2.5-VL (a code test; the numbers mean nothing).

### URSim

`robot/ursim_docker.py` reaches a network-isolated URSim container through
`ssh <host> docker exec -i <container> python3 relay` (the Docker host must accept key-based ssh; it can be
`localhost`). Copy `config/ursim.example.yaml` to `config/ursim.yaml`, fill `robot.docker.*` (container id,
image id, owner label) and use the runners in `tests/ursim/` (`probe.py`, `run_ursim_collection.py`,
`run_ursim_gripper.py`, `run_ursim_manual.py`, `run_ursim_approach.py`). URSim has no gripper and no camera:
the gripper is a mock and the camera a synthetic renderer of virtual objects.

## Data formats

* Session folder `data/<session>_<UTC>/`: `session.json` (config snapshot, calibration hash),
  `plan.json` (pre-registered layout conditions), `calibration.json`, `reference_rgb.png`,
  `events.jsonl` (run log incl. every motion), `state.json` (where every object is),
  `layouts/Lxxxx/` with `rgb.png`, `depth.png`, `depth_aligned.png`, `amplitude.png`,
  `frame_meta.json`, `meta.json` (object positions from the robot, condition, checks, status),
  `overlay.png` (expected outlines for a quick visual check). Discarded layouts stay on disk with
  `status: discarded` and the reason.
* `dataset.jsonl`, one row per (layout, object): `image`, `query`, `object_id`, `present`,
  `point_px` (projection of the object centre, OpenCV pixel convention: pixel centres at integers),
  `gt_robot_xyz_m` (object centre, robot base frame), `hover_target_xyz_m`, `center_plane`,
  `calibration_file`, `session`, `layout_id`, `condition`, `answer` (target JSON for training).
* Model answer (fixed by the protocol): `{"object_id": "...", "present": true, "point_px": [u, v]}`
  or `{"object_id": "...", "present": false}`. Predictions file for `eval/` and `robot/approach.py`:
  JSONL rows `{"sample_id", "method", "raw_text", "latency_s"}`.

## Verification

What was run by the author before this release (run logs are not part of the repository):

* **Offline tests** of the toolkit before `train/` was added: 109 passed, 1 expected failure (Python 3.12,
  NumPy 2.5, OpenCV 5.0); an earlier state on Python 3.10 / NumPy 1.21 / OpenCV 4.5.4: 96 passed,
  1 skipped.
* **Point to metres on renders** (40 layouts, 120 objects, known camera): toolkit projection = renderer
  projection to 1e-13 px; exact point -> plane -> centre 2e-16 m; label point rounded to whole pixels at
  most 0.82 mm (median 0.38 mm); projected centre on the rendered object 120/120. Calibration from 8
  simulated clicks (0.5 px noise, 20 repetitions): object errors at most 1.19 mm, but the 2 mm gate on
  the check points failed in 1 of 20 repetitions (2.12 mm). **Finding:** with 0.5 px click accuracy
  this gate rejects about 5 % of good calibrations (about 1.4 mm per pixel in the oblique view); the
  gate was kept as declared and the test is marked as an expected failure. Click with the zoom window.
* **Fine-tuning code** (`train/`): unit tests without a model, including a session split into two folders;
  the whole path (check, OWLv2 threshold, selection, training, answers, response time, evaluation,
  report) with a tiny random Qwen2.5-VL on CPU (`tests/train_smoke.py`) on a small synthetic dataset in
  the lab format; S3 was opened only after the selection. `train/pipeline.py` has not yet been run with
  the real model on a GPU. The training module `train/lora.py` has: in October 2026 a separate script
  called it unmodified to fine-tune Qwen2.5-VL-3B-Instruct on 64 scenes from a robot cell.
* **URSim** (isolated container, e-Series image with the UR3 model, PolyScope 5.22.2):
  * calibration + 5 autonomous layouts (insertion with centering, normal, absent object, occlusion):
    calibration RMS 0.25 px, check points 0.05 and 0.31 mm; 164 motions, 152 linear (at most 0.200 m/s)
    and 12 joint moves HOME <-> READY (tool speed at most 0.047 m/s); deviation from the command at
    most 3.9e-5 mm;
  * Robotiq protocol against a fake XML-RPC server inside the container: a command to a non-activated
    gripper returned -2 and did nothing; activation and close/open returned the expected flags through
    the RTDE register;
  * approach (15 cases, answers of zero-shot OWLv2 on synthetic renders, threshold chosen on a separate
    synthetic validation set): 15/15 accepted and 15/15 motions completed, the evaluator returned
    `COMPLETE_OFFLINE_EVALUATION`; target within 10 mm 11/15, prediction error median 0.85 mm, max
    24.5 mm, detector time median 4.7 s on CPU. This is a software check on synthetic images, not a
    measurement;
  * fallback mode (objects placed by a simulated operator with 3 mm / 3 deg error, measured with the
    pointer): calibration passed, 3/3 layouts, 8 touches, centres at most 0.50 mm (median 0.41 mm) from
    the truth; an answer equal to the label gave median error 0.28 mm.
* **Arm interface on a physical UR5e** (13 November 2026): a separate laboratory application, not part of
  this repository, moved the arm through `robot/ur_backend.py` and `robot/rtde.py` (bit-identical to
  version 1.0.0), with the connection and configuration modules from `common/`. Targets came from the
  answers of a fine-tuned model and the application's own calibration. Speed was 0.03 m/s and the operator
  confirmed every motion. Of 25 approaches started, 24 ended above the correct object according to the
  operator and 1 stopped because the arm was still settling; 5 more paths were rejected in planning,
  before any motion. The gripper was not commanded and no grasp was attempted. This does not verify
  `calib/`, `collect/scene_maker.py` or `robot/approach.py`.

## Limitations

* **The calibration, collection and approach programs have never been run on a physical robot.** Only the
  arm interface has (see Verification). Not verified: the released `capture/cameras.py` on a real
  OAK-D SR PoE (tested against a fake module only; the laboratory used a locally modified copy), the
  Robotiq URCap XML-RPC methods of this release on a real robot, the Remote Control check of these programs
  (URSim reports it as off), clicking in the OpenCV window. The first real run of these programs must be
  done by a person at the robot, slowly, with one object.
* The simulator tests used the **UR3** model (URSim e-Series image) while the intended lab robot is a
  **UR5e**; the UR5e kinematics and reach were not checked on a real robot (a forward-kinematics check after
  every joint move stops the program if the model is off by more than 20 mm).
* Reference positions come from the robot's encoders (placement pose), not from independent metrology.
  In the fallback mode the reference is a pointer touch centred by the operator (about 1-2 mm).
* Object heights come from the configuration; ToF depth is optional. ToF settings are DepthAI defaults
  unless `camera.oak.tof_config` sets them.
* The calibration gate "check points within 2 mm" rejects about 5 % of good calibrations at 0.5 px click
  accuracy (see Verification).
* In the fallback mode (objects placed by hand) the robot approach cannot be run, because rebuilding a
  stored layout needs the gripper.
* The whole fine-tuning path (`train/pipeline.py`) has been run end to end only with a tiny random
  Qwen2.5-VL model on CPU (`tests/train_smoke.py`). With the real model on a GPU only the training module
  `train/lora.py` has been used, from a separate script. No fine-tuning results are part of this release.
* The synthetic renderer draws three fixed objects (red sphere, blue cube, green cylinder) on a flat
  background; the renders of the original experiments used private room photographs that are not
  included.
* Console messages of the programs and the lab guides in `docs/cs/` are in Czech.

## Documentation

* [docs/METHODOLOGY.md](docs/METHODOLOGY.md): the procedure (collection, labels, fine-tuning,
  comparison before and after, robot approach) and what must not be tuned on the test set.
* [docs/cs/](docs/cs/): the original measurement protocol (`PROTOKOL.md`), the lab guide
  (`NAVOD_LABORATOR.md`) and the fallback mode guide (`ZALOZNI_REZIM_4_8.md`), in Czech.

## Citation, license, acknowledgement

Please cite the software with the metadata in [CITATION.cff](CITATION.cff).

License: MIT, see [LICENSE](LICENSE).

This work was supported by the Internal Grant Agency of the Faculty of Business and Economics, Mendel
University in Brno, project IGA26-PEF-DP-009. Computational resources were provided by the e-INFRA CZ
project (ID:90254), supported by the Ministry of Education, Youth and Sports of the Czech Republic.
