#!/usr/bin/env python3
"""Inspect a trusted RM75 training checkpoint and infer one held-out frame per task.

This is an engineering acceptance check, not a physical robot success-rate test.
Only checkpoints produced by this project's local training wrapper are supported:
metadata.pt contains the serialized training configuration and is trusted input.
"""
import argparse
import dataclasses
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import time


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save_report(path, report):
    report['updated_at_utc'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(4 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


def tensor_chunks(tensor, elements=1024**2):
    # Optimizer states are contiguous tensors; reshaping must not silently copy them.
    require(tensor.is_contiguous(), 'Expected contiguous optimizer state')
    flat = tensor.view(-1)
    for start in range(0, flat.numel(), elements):
        yield flat[start:start + elements]


def inspect_optimizer(path, expected_step, torch):
    # mmap avoids allocating another full optimizer copy before loading the model.
    # The pinned trainer saves its cosine-schedule learning rate as a NumPy scalar,
    # which the restricted loader rejects. This is our just-created, trusted local
    # checkpoint, like metadata.pt below; retain mmap while using the normal loader.
    optimizer = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    require(isinstance(optimizer, dict) and optimizer.get('state'), 'Optimizer state is empty')
    steps, moment_elements = [], 0
    parameter_ids = [pid for group in optimizer['param_groups'] for pid in group['params']]
    require(len(parameter_ids) == len(set(parameter_ids)), 'Duplicate optimizer parameter IDs')
    require(set(optimizer['state']) <= set(parameter_ids), 'Unregistered optimizer states')
    for parameter_id, state in optimizer['state'].items():
        step = state.get('step')
        step = float(step.item()) if isinstance(step, torch.Tensor) else float(step)
        require(math.isfinite(step) and step == expected_step,
                f'Optimizer parameter {parameter_id} has step {step}, expected {expected_step}')
        steps.append(int(step))
        first, second = state.get('exp_avg'), state.get('exp_avg_sq')
        require(isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor),
                f'Adam moments missing for parameter {parameter_id}')
        require(first.shape == second.shape, f'Adam moment shape mismatch for {parameter_id}')
        for label, tensor in (('exp_avg', first), ('exp_avg_sq', second)):
            for chunk in tensor_chunks(tensor):
                require(bool(torch.isfinite(chunk).all()), f'Non-finite {label} for {parameter_id}')
                if label == 'exp_avg_sq':
                    require(bool((chunk >= 0).all()), f'Negative Adam second moment for {parameter_id}')
            moment_elements += tensor.numel()
    result = {'parameter_state_count': len(steps), 'registered_parameters': len(parameter_ids),
              'step_min': min(steps), 'step_max': max(steps), 'all_moments_finite': True,
              'moment_elements_checked': moment_elements, 'loaded_with_mmap': True}
    del optimizer
    gc.collect()
    return result


def inspect_weights(checkpoint_path, base_path, torch):
    from safetensors import safe_open
    comparisons = {}
    selected_names = ('action_in_proj.weight', 'action_out_proj.weight')
    tensor_count, element_count = 0, 0
    with safe_open(checkpoint_path, framework='pt', device='cpu') as checkpoint, \
            safe_open(base_path, framework='pt', device='cpu') as base:
        checkpoint_keys, base_keys = set(checkpoint.keys()), set(base.keys())
        require(set(selected_names) <= checkpoint_keys & base_keys,
                'Expected action projection tensors missing from checkpoint or base')
        for name in sorted(checkpoint_keys):
            view = checkpoint.get_slice(name)
            shape = view.get_shape()
            total = math.prod(shape)
            compare = name in selected_names
            if compare:
                base_view = base.get_slice(name)
                require(base_view.get_shape() == shape, f'Base shape mismatch: {name}')
                changed, max_abs_delta = 0, 0.0
            # The pinned model contains non-scalar dense tensors. Scalar support is
            # retained for future state buffers, without loading other tensors.
            row_elements = math.prod(shape[1:]) if shape else 1
            row_step = max(1, 1024**2 // max(1, row_elements))
            intervals = [(start, min(start + row_step, shape[0]))
                         for start in range(0, shape[0], row_step)] if shape else [(0, 1)]
            for start, end in intervals:
                value = view[start:end] if shape else checkpoint.get_tensor(name)
                require(bool(torch.isfinite(value).all()), f'Non-finite model weight: {name}')
                if compare:
                    reference = base_view[start:end] if shape else base.get_tensor(name)
                    require(bool(torch.isfinite(reference).all()), f'Non-finite base weight: {name}')
                    delta = value.float() - reference.float()
                    changed += int(torch.count_nonzero(delta).item())
                    max_abs_delta = max(max_abs_delta, float(delta.abs().max().item()))
            if compare:
                comparisons[name] = {'shape': shape, 'elements': total,
                                     'changed_elements': changed, 'max_abs_delta': max_abs_delta,
                                     'comparison': 'checkpoint and base values converted to float32'}
            tensor_count += 1
            element_count += total
    require(any(entry['changed_elements'] for entry in comparisons.values()),
            'No action projection values changed from the base checkpoint')
    gc.collect()
    return {'all_checkpoint_tensors_finite': True, 'tensor_count': tensor_count,
            'element_count': element_count, 'selected_parameter_changes': comparisons,
            'at_least_one_selected_parameter_changed': True,
            'checkpoint_bytes': checkpoint_path.stat().st_size,
            'base_bytes': base_path.stat().st_size,
            'scope': 'finite scan covers every checkpoint tensor; update comparison covers the two action projections'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='Trusted local checkpoint directory containing model/optimizer/metadata files')
    parser.add_argument('--base', type=Path, help='Converted base model directory; defaults to the RM75 configuration')
    parser.add_argument('--expected-step', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--use-config-compile', action='store_true',
                        help='Keep the configured torch.compile mode; default uses eager inference for this check only')
    args = parser.parse_args()
    if args.expected_step < 1:
        parser.error('--expected-step must be positive')
    if args.output.exists():
        parser.error('Use a new --output path to preserve prior acceptance reports')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    report = {'status': 'running', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'checkpoint': str(checkpoint), 'expected_step': args.expected_step, 'seed': args.seed,
              'formal_training_started_by_this_check': False, 'robot_commands_sent': False,
              'metric_scope': 'GPU checkpoint/load/inference engineering check; not task success or model convergence'}
    save_report(args.output, report)
    started = time.perf_counter()
    try:
        import numpy as np
        import torch
        from rm75_openpi import DATASET_NAMES, RM75MultiDataset, configuration_summary, register
        from openpi.training import config as configs
        from openpi.policies.policy_config import create_trained_policy

        register()
        require(torch.cuda.is_available(), 'CUDA GPU is required')
        config = configs.get_config('pi05_rm75_multitask')
        report['configured_pytorch_compile_mode'] = config.model.pytorch_compile_mode
        if not args.use_config_compile:
            config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
        report['effective_pytorch_compile_mode'] = config.model.pytorch_compile_mode
        report['compile_scope'] = 'This probe only; saved training recipe and serving configuration are unchanged'
        base = (args.base or Path(config.pytorch_weight_path)).resolve()
        report['base'] = str(base)
        report['device'] = torch.cuda.get_device_name(0)
        report['torch_version'] = torch.__version__
        files = {name: checkpoint / name for name in ('model.safetensors', 'metadata.pt', 'optimizer.pt')}
        for path in (*files.values(), base / 'model.safetensors'):
            require(path.is_file(), f'Missing checkpoint file: {path}')

        # This file was created by our own training wrapper. It includes dataclass
        # configuration objects, so PyTorch's restricted weights-only loader is unsuitable.
        metadata = torch.load(files['metadata.pt'], map_location='cpu', weights_only=False)
        step = metadata.get('global_step')
        require(type(step) is int and step == args.expected_step,
                f'Checkpoint metadata step {step!r} != expected {args.expected_step}')
        saved_config = metadata.get('config', {})
        require(saved_config.get('name') in ('pi05_rm75_pilot', 'pi05_rm75_multitask'),
                'Checkpoint was not produced by a registered RM75 recipe')
        report['metadata'] = {'global_step': step, 'config_name': saved_config['name'],
                              'batch_size': saved_config.get('batch_size'),
                              'sha256': file_sha256(files['metadata.pt'])}
        source_norm = Path(configuration_summary(config)['norm_stats_path'])
        saved_norm = checkpoint / 'assets/rm75/norm_stats.json'
        require(saved_norm.is_file(), f'Missing checkpoint normalization: {saved_norm}')
        require(json.loads(source_norm.read_text()) == json.loads(saved_norm.read_text()),
                'Checkpoint normalization differs from the frozen training normalization')
        report['normalization'] = {'matches_training_statistics': True,
                                   'training_sha256': file_sha256(source_norm),
                                   'checkpoint_sha256': file_sha256(saved_norm)}
        print('Inspecting saved optimizer states and completed steps...', flush=True)
        report['optimizer'] = inspect_optimizer(files['optimizer.pt'], args.expected_step, torch)
        del metadata
        save_report(args.output, report)
        print('Checking all saved weights and action projection updates...', flush=True)
        report['weights'] = inspect_weights(files['model.safetensors'], base / 'model.safetensors', torch)
        save_report(args.output, report)

        torch.manual_seed(args.seed)
        torch.cuda.reset_peak_memory_stats()
        load_started = time.perf_counter()
        print('Loading checkpoint policy on CUDA...', flush=True)
        policy = create_trained_policy(config, str(checkpoint), pytorch_device='cuda')
        policy._model.eval()
        torch.cuda.synchronize()
        require(not any(module.training for module in policy._model.modules()), 'Policy must be in eval mode')
        trainable_names = {name for name, parameter in policy._model.named_parameters() if parameter.requires_grad}
        compared_names = set(report['weights']['selected_parameter_changes'])
        require(compared_names <= trainable_names, 'Compared projection parameters are not trainable')
        report['weights']['compared_parameters_trainable_in_loaded_model'] = True
        report['model_load_seconds'] = time.perf_counter() - load_started
        report['model_load_peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['model_load_peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
        report['tasks'] = {}
        for task in DATASET_NAMES:
            dataset = RM75MultiDataset(config.data.data_root, config.data.manifest_path, 'validation',
                                      config.model.action_horizon, (task,))
            index = len(dataset) // 2
            sample = dataset[index]
            expected_prompt = dataset.manifest['datasets'][task]['task']
            require(sample['prompt'] == expected_prompt and sample['task'] == expected_prompt,
                    f'Wrong task instruction: {task}')
            sample.pop('action')
            sample.pop('action_is_pad')
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            inference_started = time.perf_counter()
            with torch.inference_mode():
                output = policy.infer(sample)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - inference_started
            actions = np.asarray(output['actions'])
            require(actions.shape == (config.model.action_horizon, 13),
                    f'Unexpected action shape for {task}: {actions.shape}')
            require(np.isfinite(actions).all(), f'Non-finite inference output for {task}')
            require(np.all(actions[:, 8:13] == 0), f'Reserved action channels nonzero for {task}')
            report['tasks'][task] = {
                'prompt': expected_prompt, 'split': 'validation', 'local_index': index,
                'episode_index': int(sample['episode_index']), 'frame_index': int(sample['frame_index']),
                'action_shape': list(actions.shape), 'all_actions_finite': True, 'reserved_channels_zero': True,
                'joint_target_min_degrees': float(actions[:, :7].min()),
                'joint_target_max_degrees': float(actions[:, :7].max()),
                'gripper_target_min_native_units': float(actions[:, 7].min()),
                'gripper_target_max_native_units': float(actions[:, 7].max()),
                'inference_seconds_including_policy_transforms': elapsed,
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
            }
            print(json.dumps({'task': task, 'inference_seconds': elapsed,
                              'action_shape': list(actions.shape)}), flush=True)
            save_report(args.output, report)
            del dataset, sample, output, actions
            gc.collect()
        report['peak_cuda_allocated_bytes'] = max(report['model_load_peak_cuda_allocated_bytes'],
            *(entry['peak_cuda_allocated_bytes'] for entry in report['tasks'].values()))
        report['peak_cuda_reserved_bytes'] = max(report['model_load_peak_cuda_reserved_bytes'],
            *(entry['peak_cuda_reserved_bytes'] for entry in report['tasks'].values()))
        report['status'] = 'passed'
        report['elapsed_seconds'] = time.perf_counter() - started
        save_report(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                      elapsed_seconds=time.perf_counter() - started)
        save_report(args.output, report)
        raise


if __name__ == '__main__':
    main()
