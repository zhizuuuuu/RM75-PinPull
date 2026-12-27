from __future__ import annotations

import json
from pathlib import Path

from shared.contract import ROOT
from shared.checkpoints import selected_checkpoint


def load_settings(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    if config.get('schema_version') != 1:
        raise ValueError('Unsupported deployment configuration version')
    selected_checkpoint(config['policy']['checkpoint_step'])
    if config['policy']['preprocess'] != 'openpi_resize_with_pad_224':
        raise ValueError('Use the confirmed training-compatible preprocessing')
    return config


def pending_items(config):
    return [name for name, confirmed in config['confirmations'].items() if confirmed is not True]


def full_horizon_execution():
    """The 50-point trial inherits the shared deployment settings verbatim."""
    execution = load_settings(ROOT / 'configs/deployment.json')['execution']
    return {**execution, 'execute_steps': 50}


def validate_hardware_config(config, *, motion=False, inference=True):
    needed = ['windows_client', 'hardware_network', 'camera_mapping']
    # Only an explicitly local, non-moving inspection is independent of AutoDL.
    if motion or inference is not False:
        needed.append('autodl_inference')
    if motion:
        needed += ['motion_limits', 'control_and_stop', 'gripper_mapping']
    missing = [name for name in needed if config['confirmations'].get(name) is not True]
    if missing:
        raise ValueError('Configuration requires confirmation: ' + ', '.join(missing))
    serials = [config['cameras'][name].get('serial') for name in ('left_camera', 'right_camera')]
    if (any(not isinstance(serial, str) or not serial.strip() for serial in serials)
            or len({serial.strip().casefold() for serial in serials}) != 2):
        raise ValueError('Configure distinct physical left/right USB camera serial numbers')
    if any('index' in config['cameras'][name] for name in ('left_camera', 'right_camera')):
        raise ValueError('Fixed camera indices are no longer supported; use the confirmed serial numbers')
    if motion:
        from client.execution import ExecutionConfig
        ExecutionConfig.from_mapping(config['execution'])
        for name in ('max_frame_age_s', 'max_image_skew_s', 'max_state_image_skew_s'):
            value = config['observation'].get(name)
            if not isinstance(value, (int, float)) or not 0 < value < float('inf'):
                raise ValueError(f'observation.{name} needs a confirmed positive value')
        if config['robot']['feedback_hz'] != 100 or config['execution']['command_hz'] != 100:
            raise ValueError('The selected first deployment uses equal 100 Hz command and feedback rates')
        for name in ('gripper_min', 'gripper_max', 'gripper_clip_to_range'):
            if config['robot'][name] != config['execution'][name]:
                raise ValueError(f'Robot and execution gripper settings disagree: {name}')


def log_root(config):
    path = Path(config['logging']['root'])
    return path if path.is_absolute() else ROOT / path
