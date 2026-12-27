"""Build training-compatible observations without fabricating sensor channels."""
from __future__ import annotations

import numpy as np

from shared import clock
from shared.contract import IMAGE_KEYS, TASK_PROMPTS, validate_observation
from shared.openpi_image_tools import resize_with_pad


def preprocess_observation(observation):
    checked = validate_observation(observation)
    for key in IMAGE_KEYS:
        checked[key] = np.ascontiguousarray(resize_with_pad(checked[key], 224, 224))
    return checked


def build_observation(snapshot, frames, task, *, max_frame_age_s=None,
                      max_image_skew_s=None, max_state_image_skew_s=None):
    if task not in TASK_PROMPTS:
        raise ValueError(f'Unknown task: {task}')
    now = clock.monotonic()
    stamps = [float(frames[key].captured_at_s) for key in IMAGE_KEYS]
    if not np.isfinite(stamps).all() or any(stamp > now for stamp in stamps):
        raise ValueError('Invalid image timestamps')
    checks = {
        'frame_age_s': (max(now - stamp for stamp in stamps), max_frame_age_s),
        'image_skew_s': (max(stamps) - min(stamps), max_image_skew_s),
        'state_image_skew_s': (max(abs(stamp - snapshot.received_at_s) for stamp in stamps),
                              max_state_image_skew_s),
    }
    for label, (actual, limit) in checks.items():
        if limit is not None and (not np.isfinite(limit) or limit <= 0 or actual > limit):
            raise ValueError(f'{label}={actual:.4f} exceeds configured limit {limit}')
    raw = {'observation.state': snapshot.raw_state, 'prompt': TASK_PROMPTS[task],
           **{key: frames[key].rgb for key in IMAGE_KEYS}}
    info = {key: value[0] for key, value in checks.items()}
    info.update(state_received_at_s=float(snapshot.received_at_s), state_sequence=snapshot.sequence,
                frame_sequences={key: frames[key].sequence for key in IMAGE_KEYS})
    return preprocess_observation(raw), info
