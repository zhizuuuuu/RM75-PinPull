"""Fixed, held-out RM75 action validation using the existing training model.

The three points in an episode are temporal fractions, not human-labelled task
phases. This measures offline action error, not real-robot task success.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np

from rm75_contract import ACTION_HORIZON, CAMERA_MAP, DATASET_NAMES, read_split_manifest


EXPECTED_EPISODES = dict(zip(DATASET_NAMES, (35, 35, 35, 33)))
TEMPORAL_FRACTIONS = (0.2, 0.5, 0.8)


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _fixed_frames(length):
    if length < 3:
        raise ValueError('Three distinct validation frames require at least three episode frames')
    # Round half up, with the endpoints of an episode at fractions zero and one.
    frames = [int(np.floor((length - 1) * fraction + 0.5)) for fraction in TEMPORAL_FRACTIONS]
    if len(set(frames)) != 3:
        raise ValueError(f'Temporal fractions did not produce three distinct frames: length={length}')
    return frames


def _sample_seed(seed, task, episode, frame):
    identity = f'{seed}:{task}:{episode}:{frame}'.encode()
    return int.from_bytes(hashlib.sha256(identity).digest()[:4], 'big')


def _sampling_manifest(split, split_sha256, norm_sha256, seed, max_episodes_per_task):
    if max_episodes_per_task is not None and (
            type(max_episodes_per_task) is not int or max_episodes_per_task < 1):
        raise ValueError('max_episodes_per_task must be a positive integer or None')
    records = []
    source_offset = 0
    counts = {}
    for name in DATASET_NAMES:
        entry = split['datasets'][name]
        episodes = sorted(entry['validation'])
        if len(episodes) != EXPECTED_EPISODES[name]:
            raise ValueError(f'Validation episode count changed: {name} has {len(episodes)}')
        chosen = episodes if max_episodes_per_task is None else episodes[:max_episodes_per_task]
        counts[name] = len(chosen)
        local_offset = 0
        for episode in episodes:
            length = int(entry['episode_lengths'][str(episode)])
            if episode in chosen:
                for fraction, frame in zip(TEMPORAL_FRACTIONS, _fixed_frames(length), strict=True):
                    records.append({
                        'task': name, 'prompt': entry['task'], 'episode_index': episode,
                        'episode_length': length, 'frame_index': frame,
                        'temporal_fraction': fraction, 'dataset_index': source_offset + local_offset + frame,
                        'sample_seed': _sample_seed(seed, name, episode, frame),
                    })
            local_offset += length
        source_offset += local_offset
    if max_episodes_per_task is None and (sum(counts.values()) != 138 or len(records) != 414):
        raise ValueError('Full validation requires exactly 138 episodes and 414 samples')
    return {
        'schema_version': 1, 'seed': seed, 'split': 'validation',
        'mode': 'full' if max_episodes_per_task is None else 'integration_test_subset',
        'max_episodes_per_task': max_episodes_per_task,
        'source_split_manifest_sha256': split_sha256, 'training_norm_stats_sha256': norm_sha256,
        'temporal_fractions': list(TEMPORAL_FRACTIONS),
        'frame_rounding': 'floor((episode_length - 1) * fraction + 0.5)',
        'semantic_phase_labels': False, 'episodes_per_task': counts,
        'episodes_count': sum(counts.values()), 'samples_count': len(records),
        'active_action_channels': list(range(8)), 'excluded_model_channels': list(range(8, 32)),
        'action_horizon': 50, 'flow_sampling_steps': 10,
        'noise': 'CPU torch.Generator per sample, float32 standard normal [1,50,32]',
        'score': 'equal-task macro average of normalized MAE over unpadded timesteps and channels 0:8',
        'samples': records,
    }


def _rng_snapshot():
    import torch
    return {
        'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state().clone(),
        # Do not initialize CUDA merely to create a CPU-side validation object.
        'torch_cuda': [state.clone() for state in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_initialized() else None,
    }


def _rng_equal(first, second):
    import torch
    numpy_equal = (first['numpy'][0] == second['numpy'][0]
                   and np.array_equal(first['numpy'][1], second['numpy'][1])
                   and first['numpy'][2:] == second['numpy'][2:])
    cuda_first, cuda_second = first['torch_cuda'], second['torch_cuda']
    cuda_equal = (cuda_first is None and cuda_second is None) or (
        cuda_first is not None and cuda_second is not None and len(cuda_first) == len(cuda_second)
        and all(torch.equal(a, b) for a, b in zip(cuda_first, cuda_second, strict=True)))
    return (first['python'] == second['python'] and numpy_equal
            and torch.equal(first['torch_cpu'], second['torch_cpu']) and cuda_equal)


@contextmanager
def _preserve_rng():
    import torch
    before = _rng_snapshot()
    receipt = {'rng_preserved': False}
    try:
        yield receipt
    finally:
        random.setstate(before['python'])
        np.random.set_state(before['numpy'])
        torch.set_rng_state(before['torch_cpu'])
        if before['torch_cuda'] is not None:
            torch.cuda.set_rng_state_all(before['torch_cuda'])
        receipt['rng_preserved'] = _rng_equal(before, _rng_snapshot())
        if not receipt['rng_preserved']:
            raise RuntimeError('Validation failed to restore the training RNG state')


def _seed_sample(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    # Avoid installing a lazy CUDA seed when CUDA has not been initialized.
    torch.random.default_generator.manual_seed(seed)
    if torch.cuda.is_initialized():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def _evaluation_state(model):
    """Restore even mixed submodule modes and the upstream inference side effects."""
    modules = list(model.modules())
    modes = [(module, module.training) for module in modules]
    checkpointing = [(module, name, getattr(module, name)) for module in modules
                     for name in ('gradient_checkpointing', 'gradient_checkpointing_enabled')
                     if isinstance(getattr(module, name, None), bool)]
    attention_configs = {}
    for module in modules:
        config = getattr(module, 'config', None)
        if config is not None and hasattr(config, '_attn_implementation'):
            attention_configs[id(config)] = (config, config._attn_implementation)
    receipt = {'model_mode_restored': False, 'gradient_checkpointing_restored': False,
               'attention_implementation_restored': False}
    with _preserve_rng() as rng_receipt:
        try:
            model.eval()
            if hasattr(model, 'gradient_checkpointing_disable'):
                model.gradient_checkpointing_disable()
            for module, name, _ in checkpointing:
                setattr(module, name, False)
            yield receipt
        finally:
            for module, value in modes:
                module.training = value
            for module, name, value in checkpointing:
                setattr(module, name, value)
            for config, value in attention_configs.values():
                config._attn_implementation = value
            receipt['model_mode_restored'] = all(module.training == value for module, value in modes)
            receipt['gradient_checkpointing_restored'] = all(
                getattr(module, name) == value for module, name, value in checkpointing)
            receipt['attention_implementation_restored'] = all(
                config._attn_implementation == value for config, value in attention_configs.values())
    receipt.update(rng_receipt)
    if not all(receipt.values()):
        raise RuntimeError(f'Validation did not restore model state: {receipt}')


class _TaskErrors:
    def __init__(self):
        self.samples = 0
        self.timesteps = 0
        self.padding_timesteps = 0
        self.normalized_sum = np.zeros(8, dtype=np.float64)
        self.raw_sum = np.zeros(8, dtype=np.float64)

    def add(self, normalized_prediction, normalized_target, raw_prediction, raw_target, valid):
        valid = np.asarray(valid)
        if valid.shape != (ACTION_HORIZON,) or valid.dtype != np.bool_ or not valid.any():
            raise ValueError('Each validation sample must have a nonempty boolean action validity mask [50]')
        arrays = (normalized_prediction, normalized_target, raw_prediction, raw_target)
        if any(array.ndim != 2 or array.shape[0] != ACTION_HORIZON or array.shape[1] < 8
               or not np.isfinite(array).all() for array in arrays):
            raise ValueError('Non-finite or malformed validation actions')
        self.normalized_sum += np.abs(normalized_prediction[valid, :8].astype(np.float64)
                                      - normalized_target[valid, :8]).sum(axis=0)
        self.raw_sum += np.abs(raw_prediction[valid, :8].astype(np.float64)
                               - raw_target[valid, :8]).sum(axis=0)
        self.samples += 1
        self.timesteps += int(valid.sum())
        self.padding_timesteps += int((~valid).sum())

    def report(self):
        if self.timesteps == 0:
            raise ValueError('A task has no valid action timesteps')
        normalized = self.normalized_sum / self.timesteps
        raw = self.raw_sum / self.timesteps
        return {'samples_count': self.samples, 'valid_timesteps': self.timesteps,
                'excluded_padding_timesteps': self.padding_timesteps,
                'normalized_action_mae': float(normalized.mean()),
                'normalized_mae_per_active_channel': normalized.tolist(),
                'joint_mae_degrees': float(raw[:7].mean()),
                'joint_mae_degrees_per_joint': raw[:7].tolist(),
                'gripper_mae': float(raw[7]), 'gripper_units': 'native dataset units (unitless)'}


class FixedRM75Validator:
    def __init__(self, config, output_dir, seed=42, *, samples_per_episode=3, max_episodes_per_task=None):
        if samples_per_episode != 3:
            raise ValueError('The frozen RM75 protocol requires exactly three samples per episode')
        if not config.model.pi05 or config.model.action_dim != 32 or config.model.action_horizon != 50:
            raise ValueError('The frozen RM75 protocol requires pi05, action_dim=32, action_horizon=50')
        self.config = config
        self.output_dir = Path(output_dir)
        self.seed = int(seed)
        self.max_episodes_per_task = max_episodes_per_task
        self._cache = None
        # Dataset/tokenizer construction is protected as well as inference.
        with _preserve_rng():
            from openpi import transforms
            self.data_config = config.data.create(config.assets_dirs, config.model)
            data = self.data_config
            if data.norm_stats is None or not data.use_quantile_norm:
                raise ValueError('Validation requires the same training quantile normalization')
            action_stats = data.norm_stats['actions']
            q01, q99 = np.asarray(action_stats.q01), np.asarray(action_stats.q99)
            if (q01.shape != (13,) or q99.shape != (13,) or not np.isfinite(q01).all()
                    or not np.isfinite(q99).all() or np.any(q99[:8] <= q01[:8])):
                raise ValueError('Training action quantiles must have 13 finite channels and 8 positive ranges')
            self.action_normalization_denominators = (q99[:8] - q01[:8] + 1e-6).tolist()
            norm_serializable = {key: {field: None if getattr(stats, field) is None else
                                      np.asarray(getattr(stats, field)).tolist()
                                      for field in ('mean', 'std', 'q01', 'q99')}
                                 for key, stats in data.norm_stats.items()}
            # Match training exactly; prompt is already supplied by the source adapter.
            self._input_transform = transforms.compose([
                *data.repack_transforms.inputs, *data.data_transforms.inputs,
                transforms.Normalize(data.norm_stats, use_quantiles=True), *data.model_transforms.inputs,
            ])
            self._output_transform = transforms.compose([
                *data.model_transforms.outputs, transforms.Unnormalize(data.norm_stats, use_quantiles=True),
                *data.data_transforms.outputs, *data.repack_transforms.outputs,
            ])
            split_path = Path(data.manifest_path)
            self.manifest = _sampling_manifest(
                read_split_manifest(split_path), hashlib.sha256(split_path.read_bytes()).hexdigest(),
                hashlib.sha256(_json_bytes(norm_serializable)).hexdigest(), self.seed, max_episodes_per_task)
        self.sampling_manifest_sha256 = hashlib.sha256(_json_bytes(self.manifest)).hexdigest()
        suffix = 'full' if max_episodes_per_task is None else f'integration_{max_episodes_per_task}'
        self.manifest_path = self.output_dir / f'validation_samples_{suffix}.json'
        if self.manifest_path.exists():
            if json.loads(self.manifest_path.read_text()) != self.manifest:
                raise ValueError(f'Frozen validation manifest differs: {self.manifest_path}')
        else:
            _write_json(self.manifest_path, self.manifest)

    def _prepare_cache(self, progress_callback):
        if self._cache is not None:
            return
        from rm75_openpi import RM75MultiDataset
        data = self.data_config
        dataset = RM75MultiDataset(data.data_root, data.manifest_path, 'validation',
                                   action_horizon=50, task_names=DATASET_NAMES)
        cached = []
        for record in self.manifest['samples']:
            raw = dataset[record['dataset_index']]
            if (int(raw['episode_index']) != record['episode_index']
                    or int(raw['frame_index']) != record['frame_index']
                    or raw.get('prompt') != record['prompt'] or raw.get('task') != record['prompt']):
                raise ValueError(f'Frozen validation sample identity mismatch: {record}')
            target = np.asarray(raw['action'], dtype=np.float32).copy()
            padding = np.asarray(raw['action_is_pad'])
            expected_padding = (record['frame_index'] + np.arange(50)) >= record['episode_length']
            if (padding.dtype != np.bool_ or padding.shape != (50,)
                    or not np.array_equal(padding, expected_padding)
                    or target.shape != (50, 13) or not np.isfinite(target).all()):
                raise ValueError('Validation target shape, finite values or episode padding changed')
            transformed = self._input_transform(raw)
            normalized_target = np.asarray(transformed.pop('actions'), dtype=np.float32).copy()
            if normalized_target.shape != (50, 32) or not np.isfinite(normalized_target).all():
                raise ValueError('Malformed normalized validation target')
            if (set(transformed['image']) != set(CAMERA_MAP)
                    or set(transformed['image_mask']) != set(CAMERA_MAP)
                    or not all(bool(value) for value in transformed['image_mask'].values())):
                raise ValueError('All three RM75 cameras must be present with valid masks')
            if any(image.shape != (224, 224, 3) or image.dtype != np.uint8
                   for image in transformed['image'].values()):
                raise ValueError('Validation cache expects the official 224x224 uint8 RGB transform')
            if transformed['state'].shape != (32,) or not np.isfinite(transformed['state']).all():
                raise ValueError('Invalid normalized observation state')
            tokens, mask = transformed['tokenized_prompt'], transformed['tokenized_prompt_mask']
            if tokens.shape != (self.config.model.max_token_len,) or mask.shape != tokens.shape:
                raise ValueError('Unexpected validation prompt token shape')
            if not 0 < int(mask.sum()) < self.config.model.max_token_len:
                raise ValueError('Missing or potentially truncated language/state prompt')
            # Check the exact training/policy round trip before evaluating the model.
            decoded = self._output_transform({'state': transformed['state'].copy(),
                                              'actions': normalized_target.copy()})['actions']
            np.testing.assert_allclose(decoded, target, rtol=0, atol=2e-4)
            cached.append({'inputs': transformed, 'raw_target': target, 'normalized_target': normalized_target,
                           'valid': ~padding.copy(), 'record': record})
            if progress_callback:
                progress_callback({'phase': 'validating', 'validation_stage': 'preparing_cache',
                                   'samples_done': len(cached), 'samples_total': len(self.manifest['samples']),
                                   'current_task': record['task']})
        if len(cached) != self.manifest['samples_count']:
            raise ValueError('Incomplete fixed validation cache')
        self._cache = cached

    def evaluate(self, model, step, progress_callback=None):
        import torch
        from openpi.models.model import Observation
        if type(step) is not int or step < 0:
            raise ValueError('Validation step must be a nonnegative optimizer-update count')
        started = time.monotonic()
        cache_was_ready = self._cache is not None
        device = next(model.parameters()).device
        sample_actions = model.sample_actions
        # A compiled callable can retain the original eager function. Never compile
        # validation or create/load another model simply to obtain an eager policy.
        while hasattr(sample_actions, '_torchdynamo_orig_callable'):
            sample_actions = sample_actions._torchdynamo_orig_callable
        errors = {name: _TaskErrors() for name in DATASET_NAMES}

        def to_tensor_tree(value):
            if isinstance(value, dict):
                return {key: to_tensor_tree(item) for key, item in value.items()}
            return torch.from_numpy(np.array(value, copy=True)).to(device)[None, ...]

        with _evaluation_state(model) as state_receipt:
            _seed_sample(self.seed)
            self._prepare_cache(progress_callback)
            with torch.inference_mode():
                for index, sample in enumerate(self._cache):
                    record = sample['record']
                    _seed_sample(record['sample_seed'])
                    generator = torch.Generator(device='cpu').manual_seed(record['sample_seed'])
                    noise = torch.randn((1, 50, 32), generator=generator, dtype=torch.float32).to(device)
                    inputs = to_tensor_tree(sample['inputs'])
                    observation = Observation.from_dict(inputs)
                    predicted = sample_actions(device, observation, noise=noise, num_steps=10)
                    if tuple(predicted.shape) != (1, 50, 32):
                        raise ValueError(f'Unexpected model prediction shape: {tuple(predicted.shape)}')
                    normalized_prediction = predicted[0].detach().float().cpu().numpy()
                    raw_prediction = self._output_transform({
                        'state': sample['inputs']['state'].copy(), 'actions': normalized_prediction.copy(),
                    })['actions']
                    errors[record['task']].add(normalized_prediction, sample['normalized_target'],
                                                raw_prediction, sample['raw_target'], sample['valid'])
                    if progress_callback:
                        progress_callback({'phase': 'validating', 'validation_stage': 'inference',
                                           'samples_done': index + 1, 'samples_total': len(self._cache),
                                           'current_task': record['task'], 'step': step})
                    del noise, inputs, observation, predicted, normalized_prediction, raw_prediction
        per_task = {name: accumulator.report() for name, accumulator in errors.items()}
        for name, metrics in per_task.items():
            if metrics['samples_count'] != 3 * self.manifest['episodes_per_task'][name]:
                raise ValueError(f'Unexpected number of evaluated samples for {name}')
        score = float(np.mean([metrics['normalized_action_mae'] for metrics in per_task.values()]))
        report = {
            'schema_version': 1, 'step': step, 'complete': True,
            'mode': self.manifest['mode'], 'score': score, 'macro_normalized_mae': score,
            'lower_is_better': True, 'score_definition': self.manifest['score'], 'per_task': per_task,
            'macro_joint_mae_degrees': float(np.mean([x['joint_mae_degrees'] for x in per_task.values()])),
            'macro_gripper_mae': float(np.mean([x['gripper_mae'] for x in per_task.values()])),
            'samples_count': len(self._cache), 'episodes_count': self.manifest['episodes_count'],
            'episodes_per_task': self.manifest['episodes_per_task'],
            'sampling_manifest_sha256': self.sampling_manifest_sha256,
            'sampling_manifest_path': str(self.manifest_path),
            'training_norm_stats_sha256': self.manifest['training_norm_stats_sha256'],
            'action_normalization_denominators': self.action_normalization_denominators,
            'active_action_channels': list(range(8)), 'action_is_pad_excluded': True,
            'reused_training_model': True, 'sampling_implementation': 'eager', 'flow_sampling_steps': 10,
            'fixed_per_sample_noise': True, 'cpu_cache_reused': cache_was_ready,
            'duration_seconds': time.monotonic() - started, **state_receipt,
            'interpretation': 'Offline action error on held-out episodes; not physical task success rate.',
        }
        _write_json(self.output_dir / f'validation_step_{step:06d}.json', report)
        return report
