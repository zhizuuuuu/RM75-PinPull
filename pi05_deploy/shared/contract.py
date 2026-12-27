"""The selected checkpoint's wire contract, independent of GPU and hardware."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from shared.checkpoints import DEFAULT_STEP, selected_checkpoint

ROOT = Path(__file__).resolve().parents[1]
TASK_PROMPTS = json.loads((ROOT / 'configs/tasks.json').read_text(encoding='utf-8'))
STATE_INDICES = tuple(range(8)) + tuple(range(13, 33)) + (44,)
ZERO_STATE_INDICES = tuple(range(8, 13)) + tuple(range(33, 44)) + tuple(range(45, 56))
IMAGE_KEYS = tuple('observation.images.' + name + '_camera' for name in ('left', 'hand', 'right'))
MODEL_SHA256 = selected_checkpoint(DEFAULT_STEP).model_sha256


def validate_state(value):
    state = np.asarray(value, dtype=np.float32)
    if state.shape != (56,) or not np.isfinite(state).all():
        raise ValueError('Expected one finite raw state with shape (56,)')
    if np.any(state[list(ZERO_STATE_INDICES)] != 0):
        raise ValueError('Reserved state channels differ from training; inspect the feedback mapping')
    return state.copy()


def validate_actions(value):
    actions = np.asarray(value, dtype=np.float32)
    if actions.shape != (50, 13) or not np.isfinite(actions).all():
        raise ValueError('Expected decoded finite actions with shape (50, 13)')
    if np.any(actions[:, 8:] != 0):
        raise ValueError('Reserved action channels must be zero')
    return actions.copy()


def validate_observation(observation):
    result = {'observation.state': validate_state(observation['observation.state'])}
    prompt = observation['prompt']
    if isinstance(prompt, np.ndarray) and prompt.ndim == 0:
        prompt = prompt.item()
    if prompt not in TASK_PROMPTS.values():
        raise ValueError('Use an exact task instruction from configs/tasks.json')
    result['prompt'] = prompt
    for key in IMAGE_KEYS:
        image = np.asarray(observation[key])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or min(image.shape[:2]) < 1:
            raise ValueError(f'{key}: expected uint8 HWC RGB')
        result[key] = np.ascontiguousarray(image)
    return result


def validate_metadata(metadata, checkpoint_step=DEFAULT_STEP):
    expected = {
        'deployment_contract_version': 1, 'raw_state_dim': 56,
        'wire_action_dim': 13, 'action_horizon': 50, 'model_fps': 30,
        'wire_action_representation': 'absolute_joint_degrees',
        **selected_checkpoint(checkpoint_step).identity(),
        'task_prompts': TASK_PROMPTS,
    }
    if not isinstance(metadata, dict):
        raise ValueError('Server handshake must be a metadata dictionary')
    for key, value in expected.items():
        if type(metadata.get(key)) is not type(value) or metadata[key] != value:
            raise ValueError(f'Server/checkpoint mismatch for {key}: {metadata.get(key)!r}')


def load_observation(path):
    with np.load(path, allow_pickle=False) as data:
        return validate_observation({key: data[key] for key in (*IMAGE_KEYS, 'observation.state', 'prompt')})


def save_observation(path, observation):
    checked = validate_observation(observation)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **checked)
