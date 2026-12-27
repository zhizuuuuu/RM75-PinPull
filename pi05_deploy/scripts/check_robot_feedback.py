#!/usr/bin/env python3
"""Record RM75 feedback and read controller limits; never send motion commands.

This is not a passive network sniffer: connecting configures UDP feedback for
this computer, and closing disables that UDP stream. Camera/model access is not
required. Feedback is stored in original SDK units, including joint speed RPM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shared import clock
from client.robot_io import RM75Robot, RobotSnapshot, feedback_cycle


LIMIT_SOURCE = 'https://develop.realman-robotics.com/en/robot/apipython/classes/jointsConfigQuery/'
SPEED_SOURCE = 'https://develop.realman-robotics.com/en/robot/apipython/struct/jointStatus/'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs' / 'deployment.json')
    parser.add_argument('--seconds', type=float, default=10.0,
                        help='Feedback recording duration in seconds; this does not command any movement (default: 10)')
    parser.add_argument('--outdir', type=Path, default=ROOT / 'reports' / 'robot_feedback')
    parser.add_argument('--robot-version', action='store_true', help='Also query controller software version when supported')
    parser.add_argument('--save-raw', action='store_true', help='Also save raw_state56/timestamps/sequences in an NPZ file')
    args = parser.parse_args(argv)
    if not math.isfinite(args.seconds) or not 0 < args.seconds <= 600:
        parser.error('--seconds must be between 0 and 600; it only controls diagnostic recording length')
    return args


def query_controller_limits(arm) -> dict:
    """Read software limits; preserve SDK return codes and never call setters."""
    queries = (
        ('joint_min_deg', 'rm_get_joint_min_pos', 'degree'),
        ('joint_max_deg', 'rm_get_joint_max_pos', 'degree'),
        ('joint_max_speed_deg_s', 'rm_get_joint_max_speed', 'degree/second'),
    )
    result = {'source': LIMIT_SOURCE, 'values_are_controller_settings_not_approved_deployment_limits': True,
              'queries': {}, 'errors': []}
    for key, method_name, units in queries:
        entry = {'method': method_name, 'units': units, 'return_code': None, 'values': None, 'error': None}
        try:
            method = getattr(arm, method_name, None)
            if not callable(method):
                raise RuntimeError(f'Installed SDK does not provide {method_name}')
            response = method()
            if not isinstance(response, (tuple, list)) or len(response) != 2:
                raise RuntimeError(f'{method_name} returned an unexpected response')
            code, values = response
            entry['return_code'] = int(code)
            if code != 0:
                raise RuntimeError(f'{method_name} failed with SDK code {code}')
            vector = np.asarray(values, dtype=np.float64)
            if vector.shape != (7,) or not np.isfinite(vector).all():
                raise RuntimeError(f'{method_name} must return seven finite RM75 values; got {vector.shape}')
            if key == 'joint_max_speed_deg_s' and np.any(vector <= 0):
                raise RuntimeError('Controller returned a nonpositive maximum joint speed')
            entry['values'] = vector.tolist()
        except Exception as exc:
            entry['error'] = str(exc)
            result['errors'].append(f'{key}: {exc}')
        result['queries'][key] = entry
    low = result['queries']['joint_min_deg']['values']
    high = result['queries']['joint_max_deg']['values']
    if low is not None and high is not None and np.any(np.asarray(low) >= high):
        result['errors'].append('Controller minimum positions are not below maximum positions')
    return result


def summarize_feedback(snapshots: list[RobotSnapshot], start_s: float, stop_s: float) -> dict:
    samples = [sample for sample in snapshots if start_s <= sample.received_at_s <= stop_s]
    stamps = np.asarray([sample.received_at_s for sample in samples], dtype=np.float64)
    result = {
        'measurement_elapsed_s': max(0.0, stop_s - start_s), 'valid_samples_in_window': len(samples),
        'observed_feedback_hz': None, 'callback_interval_ms': None, 'channels': [],
        'timestamp_basis': 'Local time.perf_counter at SDK callback entry; not the controller clock',
        'clock_info': clock.info(),
        'joint_speed_note': 'Raw state indices 19..25 remain SDK RPM; no conversion was applied to model input',
        'joint_speed_source': SPEED_SOURCE,
    }
    if len(samples) >= 2:
        intervals = np.diff(stamps) * 1000.0
        span = float(stamps[-1] - stamps[0])
        result['observed_feedback_hz'] = (len(samples) - 1) / span if span > 0 else None
        result['callback_interval_ms'] = {
            'min': float(intervals.min()), 'p50': float(np.quantile(intervals, .5)),
            'p95': float(np.quantile(intervals, .95)), 'p99': float(np.quantile(intervals, .99)),
            'max': float(intervals.max()), 'nonpositive_interval_count': int((intervals <= 0).sum()),
        }
    if samples:
        states = np.stack([sample.raw_state for sample in samples])
        groups = [('joint_position', 7, 'degree'), ('gripper_position', 6, 'SDK raw'),
                  ('force', 6, 'SDK raw force/torque'), ('joint_speed', 7, 'RPM'),
                  ('zero_force', 6, 'SDK raw force/torque'), ('gripper_speed', 6, 'SDK raw'),
                  ('gripper_angle', 6, 'SDK raw'), ('gripper_current', 6, 'SDK raw'),
                  ('gripper_force', 6, 'SDK raw')]
        index = 0
        for name, size, units in groups:
            for offset in range(size):
                values = states[:, index]
                result['channels'].append({
                    'index': index, 'name': f'{name}[{offset}]', 'units': units,
                    'min': float(values.min()), 'max': float(values.max()),
                    'mean': float(values.mean(dtype=np.float64)),
                    'std': float(values.std(dtype=np.float64)),
                    'nonzero_count': int(np.count_nonzero(values)),
                })
                index += 1
    return result


def _package_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main(argv=None) -> int:
    args = parse_args(argv)
    if sys.platform != 'win32':
        raise RuntimeError('Run this diagnostic with Windows Python, not WSL')
    config = json.loads(args.config.resolve().read_text(encoding='utf-8'))
    if config.get('confirmations', {}).get('hardware_network') is not True:
        raise ValueError('Confirm the robot IP and Windows feedback address before connecting')
    robot_config = dict(config['robot'])
    # No camera_mapping, motion_limits, gripper_mapping or execution gate is
    # needed: the connection cannot issue motion commands.
    startup_timeout = float(config.get('observation', {}).get('startup_timeout_s', 5.0))
    state_age = float(config.get('observation', {}).get('inspect_max_state_age_s', .5))
    robot_config['feedback_history_capacity'] = int(math.ceil(200 * (args.seconds + startup_timeout + 10))) + 1000
    session = args.outdir.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid.uuid4().hex[:6])
    session.mkdir(parents=True, exist_ok=False)
    report = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'config_path': str(args.config.resolve()),
        'motion_commands_enabled': False, 'requested_recording_seconds': args.seconds,
        'robot_address': f"{robot_config['ip']}:{robot_config['port']}",
        'feedback_address': f"{robot_config['local_push_ip']}:{robot_config['push_port']}",
        'requested_feedback_hz': robot_config['feedback_hz'],
        'sdk_cycle_in_5ms_units': feedback_cycle(float(robot_config['feedback_hz'])),
        'python': sys.version, 'python_executable': sys.executable, 'clock_info': clock.info(),
        'robotic_arm_package_version': _package_version('robotic-arm'),
        'controller_software': None, 'controller_limits': None,
        'feedback': None, 'buffer_stats': None, 'errors': [], 'cleanup_errors': [],
        'feedback_configuration_note': 'Opening sets UDP feedback destination/rate; closing disables that stream. No motion or limit settings are written.',
        'deployment_config_modified': False,
    }
    robot = RM75Robot(robot_config, motion_enabled=False, enable_realtime_push=True)
    start = stop = None
    snapshots = []
    interrupted = False
    print('This tool only reads states and joint limits. It configures UDP feedback and disables that stream on exit.')
    print(f'Report directory: {session}')
    try:
        robot.connect()
        report['controller_limits'] = query_controller_limits(robot.robot)
        if args.robot_version:
            method = getattr(robot.robot, 'rm_get_arm_software_info', None)
            if callable(method):
                try:
                    response = method()
                    report['controller_software'] = json.loads(json.dumps(response, default=str))
                except Exception as exc:
                    report['controller_software'] = {'error': str(exc)}
            else:
                report['controller_software'] = {'error': 'SDK has no rm_get_arm_software_info'}
        robot.get_state(timeout_s=startup_timeout, max_age_s=state_age)
        start = clock.monotonic()
        deadline = start + args.seconds
        while clock.monotonic() < deadline:
            # The history is filled by the callback, so this poll does not define
            # the measured sample rate. It detects a malformed/stalled stream.
            robot.get_state(timeout_s=0, max_age_s=state_age)
            time.sleep(min(.02, max(0.0, deadline - clock.monotonic())))
        stop = clock.monotonic()
    except KeyboardInterrupt:
        interrupted = True
        report['errors'].append('Interrupted by user')
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    finally:
        robot.state_buffer.close()
        if start is None:
            history = robot.state_buffer.history()
            start = history[0].received_at_s if history else clock.monotonic()
        if stop is None:
            stop = clock.monotonic()
        snapshots = robot.state_buffer.history()
        report['buffer_stats'] = robot.state_buffer.stats()
        try:
            robot.close()
        except Exception as exc:
            report['cleanup_errors'].append(str(exc))
        report['feedback'] = summarize_feedback(snapshots, start, stop)
        report['history_capacity'] = robot_config['feedback_history_capacity']
        report['history_retained_count'] = len(snapshots)
        report['history_truncated'] = report['buffer_stats']['valid_callback_count'] > len(snapshots)
        selected = [sample for sample in snapshots if start <= sample.received_at_s <= stop]
        if args.save_raw and selected:
            np.savez_compressed(session / 'raw_feedback.npz',
                                raw_state=np.stack([sample.raw_state for sample in selected]),
                                received_at_s=np.asarray([sample.received_at_s for sample in selected]),
                                sequence=np.asarray([sample.sequence for sample in selected], dtype=np.int64))
            report['raw_feedback_file'] = 'raw_feedback.npz'
        if report['feedback']['valid_samples_in_window'] < 2:
            report['errors'].append('Fewer than two valid feedback samples were recorded')
        (session / 'feedback_summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    print(json.dumps({'report': str(session / 'feedback_summary.json'),
                      'samples': report['feedback']['valid_samples_in_window'],
                      'feedback_hz': report['feedback']['observed_feedback_hz'],
                      'errors': report['errors'], 'cleanup_errors': report['cleanup_errors']}, indent=2))
    if interrupted:
        return 130
    limit_errors = report['controller_limits']['errors'] if report['controller_limits'] else ['limits unavailable']
    return 1 if report['errors'] or report['cleanup_errors'] or limit_errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
