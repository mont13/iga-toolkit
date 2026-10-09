#!/usr/bin/env python3
"""A7 acceptance in an isolated URSim container: approaches from SAVED model answers, then the evaluator.

  1. approach.py plan  (cohort frozen before any motion: all present objects of the synthetic S3 set)
  2. approach.py run   (URSim; operator confirmations answered automatically)
  3. eval/evaluate_iga_inspection_trials.py reads protocol/reference/trials

<a7-dir> must contain test/dataset.jsonl (synthetic S3 renders, data_gen/render_dataset.py) and
test/owlv2_predictions.jsonl (answers of eval/zero_shot.py); examples/synthetic_demo.py writes both.

Usage: python tests/ursim/run_ursim_approach.py --config config/ursim.yaml --a7-dir runs/demo
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from collect.scene_maker import AutoKeys    # noqa: E402
from robot import approach                  # noqa: E402

EVALUATOR = str(ROOT / 'eval' / 'evaluate_iga_inspection_trials.py')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a7-dir', required=True)
    ap.add_argument('--config', default=str(ROOT / 'config' / 'ursim.yaml'))
    args = ap.parse_args()
    a7 = Path(args.a7_dir).resolve()
    plan_dir, run_dir = a7 / 'plan', a7 / 'run_ursim'
    rc = approach.main(['plan', '--dataset', str(a7 / 'test' / 'dataset.jsonl'), '--out-dir', str(plan_dir),
                        '--method', 'owlv2_zero_shot', '--mode', 'ursim', '--all-objects'])
    assert rc == 0
    rc = approach.main(['run', '--config', args.config, '--plan-dir', str(plan_dir),
                        '--predictions', str(a7 / 'test' / 'owlv2_predictions.jsonl'), '--out-dir', str(run_dir)],
                       keys=AutoKeys())
    res = subprocess.run([sys.executable, EVALUATOR, '--protocol', str(plan_dir / 'protocol.json'),
                          '--reference', str(plan_dir / 'reference.json'), '--trials', str(run_dir / 'trials.jsonl'),
                          '--out', str(run_dir / 'evaluation.json')], capture_output=True, text=True)
    print('evaluator stdout:', res.stdout.strip(), res.stderr.strip()[-500:])
    ev = json.loads((run_dir / 'evaluation.json').read_text())
    m = ev['methods']['owlv2_zero_shot']
    print(json.dumps({'run_rc': rc, 'evaluator_status': ev['status'], 'decisions': m['decisions'],
                      'tracking_success': m['tracking_success'], 'target_success': m['target_success'],
                      'robot_reported_task_success': m['robot_reported_task_success'],
                      'prediction_error_mm': m['prediction_error_mm'], 'tracking_error_mm': m['tracking_error_mm'],
                      'motion_duration_ms': m['motion_duration_ms']}, indent=1))
    return 0 if ev['status'] == 'COMPLETE_OFFLINE_EVALUATION' else 1


if __name__ == '__main__':
    sys.exit(main())
