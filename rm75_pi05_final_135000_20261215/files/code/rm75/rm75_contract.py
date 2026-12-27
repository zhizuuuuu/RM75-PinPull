"""RM75 dataset and robot I/O contract; NumPy only, no model or device loading."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

DATASET_NAMES = ('pull_out_ld', 'pull_out_lu', 'pull_out_rd', 'pull_out_ru')
STATE_INDICES = tuple(range(8)) + tuple(range(13, 33)) + (44,)
ZERO_STATE_INDICES = tuple(range(8, 13)) + tuple(range(33, 44)) + tuple(range(45, 56))
ROBOT_ACTION_DIM = 13
ACTION_HORIZON = 50
CAMERA_MAP = {
    'base_0_rgb': 'observation.images.left_camera',
    'left_wrist_0_rgb': 'observation.images.hand_camera',
    # This is a second EXTERNAL camera occupying the model's third slot, not a right wrist.
    'right_wrist_0_rgb': 'observation.images.right_camera',
}


def read_split_manifest(path):
    manifest = json.loads(Path(path).read_text())
    datasets = manifest['datasets']
    if set(datasets) != set(DATASET_NAMES):
        raise ValueError('Split manifest must describe exactly the four RM75 datasets')
    for name, entry in datasets.items():
        for split in ('train', 'validation'):
            ids = entry[split]
            if not ids or any(type(i) is not int or i < 0 for i in ids) or len(set(ids)) != len(ids):
                raise ValueError(f'Invalid {name}/{split} episode IDs')
        if set(entry['train']) & set(entry['validation']):
            raise ValueError(f'Training/validation episode overlap in {name}')
        if not isinstance(entry['task'], str) or not entry['task'].strip():
            raise ValueError(f'Missing task instruction in {name}')
    return manifest


def _float32(value, dimension, label):
    array = np.asarray(value, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] != dimension or not np.isfinite(array).all():
        raise ValueError(f'{label} must be finite with last dimension {dimension}, got {array.shape}')
    return array


def select_state(raw_state):
    state = _float32(raw_state, 56, 'Raw RM75 state')
    if state.ndim != 1:
        raise ValueError('RM75Inputs expects one observation at a time')
    if np.any(state[list(ZERO_STATE_INDICES)] != 0):
        raise ValueError('A discarded state channel is nonzero; review the RM75 contract before using this data')
    return state[list(STATE_INDICES)].copy()


def encode_actions(raw_actions, raw_state):
    actions = _float32(raw_actions, ROBOT_ACTION_DIM, 'Raw RM75 actions').copy()
    state = _float32(raw_state, 56, 'Raw RM75 state')
    if actions.ndim != 2 or state.ndim != 1:
        raise ValueError('Expected actions[time,13] and state[56]')
    if np.any(actions[:, 8:13] != 0):
        raise ValueError('Reserved RM75 action channels 8:13 must be zero')
    # Every future target is relative to the CURRENT observation, not the preceding action.
    # Joint angles remain in degrees; channel 7 is an absolute, unitless end-effector position.
    actions[:, :7] -= state[None, :7]
    return actions


def decode_actions(model_actions, selected_state):
    actions = np.asarray(model_actions, dtype=np.float32)
    state = np.asarray(selected_state, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[-1] < 13 or state.ndim != 1 or state.shape[0] < 29:
        raise ValueError('Expected actions[time,>=13] and unnormalized selected state[>=29]')
    if not np.isfinite(actions).all() or not np.isfinite(state).all():
        raise ValueError('Non-finite policy output')
    result = actions[:, :13].copy()
    result[:, :7] += state[None, :7]
    result[:, 8:13] = 0  # Reserved channels never receive policy noise.
    return result


def image_to_uint8_hwc(value):
    image = np.asarray(value)
    if image.ndim != 3:
        raise ValueError(f'Expected one RGB image, got {image.shape}')
    if image.shape[0] == 3 and image.shape[-1] != 3:
        image = image.transpose(1, 2, 0)
    if image.shape[-1] != 3:
        raise ValueError(f'Expected RGB channels, got {image.shape}')
    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError('Floating-point images must be finite RGB values in [0,1]')
        image = np.rint(image * 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ValueError(f'Expected uint8 or floating-point RGB image, got {image.dtype}')
    return np.ascontiguousarray(image)


@dataclass(frozen=True)
class RM75Inputs:
    """Accept original LeRobot field names in both dataset samples and policy requests."""
    def __call__(self, data):
        raw_state = data['observation.state']
        output = {
            'state': select_state(raw_state),
            'image': {slot: image_to_uint8_hwc(data[source]) for slot, source in CAMERA_MAP.items()},
            'image_mask': {slot: np.True_ for slot in CAMERA_MAP},
        }
        prompt = data.get('prompt', data.get('task'))
        if isinstance(prompt, np.ndarray):
            prompt = prompt.item()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Each RM75 sample/policy request requires a task instruction')
        output['prompt'] = prompt
        if 'action' in data:
            output['actions'] = encode_actions(data['action'], raw_state)
        return output


@dataclass(frozen=True)
class RM75Outputs:
    def __call__(self, data):
        return {'actions': decode_actions(data['actions'], data['state'])}
