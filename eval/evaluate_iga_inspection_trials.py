#!/usr/bin/env python3
"""Offline inspection evaluation. No camera, network, robot control, or model import.

Coordinates are metres in robot_base. Timing is milliseconds, measured by the
recorder on a single monotonic clock. A controller reaching its command does not
prove that the command selected the right object or independent reference target.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


class InvalidEvidence(ValueError):
    pass


def require(condition, reason):
    if not condition:
        raise InvalidEvidence(reason)


def strict_json(text):
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value, 'duplicate JSON key: ' + key)
            value[key] = item
        return value
    def nonfinite(value):
        raise InvalidEvidence('non-finite JSON number: ' + value)
    return json.loads(text, object_pairs_hook=pairs, parse_constant=nonfinite)


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def xyz(value):
    return isinstance(value, list) and len(value) == 3 and all(number(x) for x in value)


def positive(value):
    return number(value) and value > 0


def percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def distribution(values):
    return {'n': len(values), 'median': statistics.median(values) if values else None,
            'p95': percentile(values, .95), 'max': max(values) if values else None}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(protocol, reference, rows, reference_sha256):
    require(protocol.get('schema_version') == 1 and reference.get('schema_version') == 1,
            'schema_version must be 1')
    mode = protocol.get('mode')
    require(mode in ('physical', 'ursim', 'software_fixture'), 'unsupported mode')
    require(reference.get('mode') == mode, 'cannot mix physical, simulated and fixture evidence')
    require(protocol.get('reference_sha256') == reference_sha256, 'reference SHA mismatch')
    require(reference.get('coordinate_frame') == 'robot_base' and reference.get('units') == 'metres',
            'reference must use robot_base coordinates in metres')
    require(reference.get('reference_source') in ('independent_measurement', 'simulator_truth', 'test_fixture'),
            'unknown reference source')
    expected_source = {'physical': 'independent_measurement', 'ursim': 'simulator_truth',
                       'software_fixture': 'test_fixture'}[mode]
    require(reference['reference_source'] == expected_source, 'wrong reference source for mode')
    if mode == 'physical':
        for key in ('robot_model', 'robot_serial', 'tool_id', 'calibration_record_id',
                    'reference_measurement_record_id'):
            require(isinstance(reference.get(key), str) and bool(reference[key].strip()),
                    'physical reference missing ' + key)
        require(xyz(reference.get('tcp_translation_m')), 'missing verified TCP translation')
        require(xyz(reference.get('tcp_rotation_vector_rad')), 'missing verified TCP rotation')
    tolerance = protocol.get('position_tolerance_mm')
    tracking_tolerance = protocol.get('tracking_tolerance_mm')
    require(positive(tolerance) and positive(tracking_tolerance), 'positive error tolerances required')
    budget = protocol.get('decision_budget_ms')
    require(budget is None or positive(budget), 'invalid latency budget')
    cases = protocol.get('case_ids')
    methods = protocol.get('methods')
    for items, name in ((cases, 'case_ids'), (methods, 'methods')):
        require(isinstance(items, list) and bool(items), name + ' must be nonempty')
        require(all(type(x) is str and bool(x.strip()) for x in items), 'invalid ' + name)
        require(len(set(items)) == len(items), 'duplicate ' + name)
    refs = {}
    for ref in reference.get('cases', []):
        key = ref.get('case_id')
        require(key in cases and key not in refs, 'duplicate or unknown reference case')
        require(xyz(ref.get('target_xyz_m')), 'invalid reference target')
        for field in ('expected_object_id', 'scene_id', 'capture_id', 'layout_id'):
            require(type(ref.get(field)) is str and bool(ref[field].strip()), 'missing reference ' + field)
        refs[key] = ref
    require(set(refs) == set(cases), 'reference does not cover entire frozen cohort')
    expected = {(method, case) for method in methods for case in cases}
    seen, evaluated = set(), []
    for row in rows:
        key = (row.get('method'), row.get('case_id'))
        require(key in expected and key not in seen, 'duplicate or unknown trial')
        seen.add(key)
        ref = refs[row['case_id']]
        status = row.get('decision_status')
        require(status in ('accepted', 'rejected', 'invalid'), 'invalid decision status')
        require(type(row.get('controller_completed')) is bool, 'completion must be boolean')
        latency = row.get('observation_to_decision_ms')
        require(number(latency) and latency >= 0, 'invalid observation-to-decision latency')
        movement = row.get('motion_duration_ms')
        predicted, command, observed = (row.get(k) for k in
            ('predicted_target_xyz_m', 'commanded_target_xyz_m', 'robot_reported_tcp_xyz_m'))
        measured = row.get('independent_observed_tcp_xyz_m')
        require(measured is None or xyz(measured), 'invalid independent observed TCP')
        if measured is not None:
            require(type(row.get('independent_measurement_record_id')) is str
                    and bool(row['independent_measurement_record_id'].strip()),
                    'independent endpoint measurement needs a record ID')
        selected = row.get('selected_object_id')
        if status == 'accepted':
            require(type(selected) is str and bool(selected.strip()), 'accepted trial needs object ID')
            require(xyz(predicted), 'accepted trial needs finite prediction')
            require(command is None or xyz(command), 'invalid command')
            if command is not None:
                require(math.dist(predicted, command) <= 1e-9,
                        'command differs from prediction; clipped/oracle command cannot be scored as this method')
                require(number(movement) and movement >= 0, 'missing motion duration')
            else:
                require(movement is None and observed is None and measured is None,
                        'movement/observation without a command')
            require(observed is None or xyz(observed), 'invalid robot-reported endpoint')
            if row['controller_completed']:
                require(command is not None and xyz(observed), 'completion lacks command or endpoint')
        else:
            require(all(x is None for x in (selected, predicted, command, observed, measured, movement)),
                    'rejected/invalid trial must not contain selection or motion')
            require(row['controller_completed'] is False, 'rejected/invalid trial cannot complete motion')
        correct_object = status == 'accepted' and selected == ref['expected_object_id']
        prediction_error = math.dist(predicted, ref['target_xyz_m']) * 1000 if predicted is not None else None
        tracking_error = math.dist(observed, command) * 1000 if observed is not None and command is not None else None
        endpoint_error = math.dist(observed, ref['target_xyz_m']) * 1000 if observed is not None else None
        measured_error = math.dist(measured, ref['target_xyz_m']) * 1000 if measured is not None else None
        target_ok = correct_object and prediction_error <= tolerance
        tracked = (row['controller_completed'] and tracking_error is not None
                   and tracking_error <= tracking_tolerance)
        task_ok = bool(target_ok and tracked and endpoint_error <= tolerance)
        independent_ok = bool(target_ok and tracked and measured_error is not None and measured_error <= tolerance)
        evaluated.append({'method': row['method'], 'case_id': row['case_id'], 'status': status,
            'scene_id': ref['scene_id'], 'capture_id': ref['capture_id'], 'layout_id': ref['layout_id'],
            'correct_object': correct_object, 'prediction_error_mm': prediction_error,
            'tracking_error_mm': tracking_error, 'robot_reported_target_error_mm': endpoint_error,
            'independent_target_error_mm': measured_error, 'target_success': bool(target_ok),
            'tracking_success': bool(tracked), 'robot_reported_task_success': task_ok,
            'independently_measured_task_success': independent_ok,
            'observation_to_decision_ms': latency, 'motion_duration_ms': movement,
            'latency_budget_met': None if budget is None else latency <= budget,
            'robot_reported_task_within_decision_budget': None if budget is None else task_ok and latency <= budget})
    require(seen == expected, 'incomplete cohort; missing cases must not disappear from denominator')
    summaries = {}
    for method in methods:
        subset = [x for x in evaluated if x['method'] == method]
        counts = Counter(x['status'] for x in subset)
        summary = {'denominator_all_planned_trials': len(cases), 'decisions': dict(counts),
            'unique_scenes': len({x['scene_id'] for x in subset}),
            'unique_captures': len({x['capture_id'] for x in subset}),
            'unique_layouts': len({(x['capture_id'], x['layout_id']) for x in subset})}
        for field in ('correct_object', 'target_success', 'tracking_success',
                      'robot_reported_task_success', 'independently_measured_task_success'):
            n = sum(x[field] for x in subset)
            summary[field] = {'count': n, 'fraction_all_trials': n / len(cases)}
        if budget is not None:
            summary['robot_reported_task_within_decision_budget'] = sum(
                x['robot_reported_task_within_decision_budget'] for x in subset)
        summary['independently_measured_endpoints'] = sum(x['independent_target_error_mm'] is not None for x in subset)
        summary['accepted_but_wrong_target'] = sum(x['status'] == 'accepted' and not x['target_success'] for x in subset)
        for field in ('prediction_error_mm', 'tracking_error_mm', 'robot_reported_target_error_mm',
                      'independent_target_error_mm', 'observation_to_decision_ms', 'motion_duration_ms'):
            summary[field] = distribution([x[field] for x in subset if x[field] is not None])
        summaries[method] = summary
    return {'status': 'COMPLETE_OFFLINE_EVALUATION', 'schema_version': 1, 'mode': mode,
            'reference_sha256': reference_sha256, 'methods': summaries, 'trials': evaluated,
            'limitations': ['Source declarations and record IDs do not independently verify measurement authenticity.',
                'Robot-reported endpoints are encoder feedback, not independent external metrology.',
                'No inferential confidence interval: independence and replication require protocol review.',
                'Only target-present inspection trials; no grasp or absent-target safety claim.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--trials', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        require(not args.out.exists(), 'output already exists; choose a new output path')
        protocol = strict_json(args.protocol.read_text())
        reference = strict_json(args.reference.read_text())
        rows = [strict_json(line) for line in args.trials.read_text().splitlines() if line.strip()]
        result = evaluate(protocol, reference, rows, sha(args.reference))
        result['input_sha256'] = {str(p.resolve()): sha(p) for p in
                                 (args.protocol, args.reference, args.trials, Path(__file__))}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps({'status': result['status'], 'mode': result['mode'], 'trials': len(rows)}))
    except (InvalidEvidence, ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps({'status': 'BLOCKED_INVALID_OR_INCOMPLETE_EVIDENCE', 'reason': str(error)}))
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
