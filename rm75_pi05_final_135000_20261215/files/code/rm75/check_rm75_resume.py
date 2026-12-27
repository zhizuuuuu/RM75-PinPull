#!/usr/bin/env python3
"""Resume the batch-4 pilot from step 20 to 21 without saving another checkpoint."""
import argparse
from collections import Counter
import dataclasses
import json
import os
from pathlib import Path
import time


def checkpoint_inventory(directory):
    """Track paths, sizes and modification times without rereading multi-GB weights."""
    return {
        str(path.relative_to(directory)): {'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
        for path in sorted(directory.rglob('*')) if path.is_file()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', required=True, help='Existing pi05_rm75_pilot experiment with latest step 20')
    parser.add_argument('--output', required=True, help='New JSON report outside the experiment checkpoint directory')
    args = parser.parse_args()
    if Path(args.exp_name).name != args.exp_name or args.exp_name in ('.', '..'):
        parser.error('--exp-name must be a single directory name')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        parser.error('This acceptance check supports one GPU process only')

    from rm75_openpi import configuration_summary, project_root, register
    from train_rm75_pi05 import load_upstream
    from openpi.training import config as configs
    import torch

    register()
    config = dataclasses.replace(configs.get_config('pi05_rm75_pilot'), exp_name=args.exp_name,
                                 resume=True, overwrite=False, batch_size=4, num_train_steps=21,
                                 num_workers=0, log_interval=1, wandb_enabled=False)
    experiment = config.checkpoint_dir.resolve()
    output = Path(args.output).resolve()
    if output.is_relative_to(experiment):
        parser.error('--output must be outside the experiment checkpoint directory')
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError('Resume acceptance requires the A800 GPU mode')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('The selected GPU must support BF16')
    if not experiment.is_dir():
        raise FileNotFoundError(experiment)
    latest = max((int(path.name) for path in experiment.iterdir()
                  if path.is_dir() and path.name.isdigit()), default=-1)
    if latest != 20:
        raise ValueError(f'This check requires latest persisted step 20, got {latest}')
    for relative in ('20/model.safetensors', '20/optimizer.pt', '20/metadata.pt', '20/assets/rm75/norm_stats.json'):
        if not (experiment / relative).is_file():
            raise FileNotFoundError(experiment / relative)
    metadata = torch.load(experiment / '20/metadata.pt', map_location='cpu', weights_only=False)
    saved_config = metadata.get('config', {})
    if metadata.get('global_step') != 20 or saved_config.get('batch_size') != 4:
        raise ValueError('Expected a completed step-20 checkpoint trained with batch_size=4')
    if saved_config.get('name') != config.name:
        raise ValueError('Checkpoint must come from pi05_rm75_pilot')
    for field in ('seed', 'lr_schedule', 'optimizer', 'pytorch_training_precision'):
        current = getattr(config, field)
        if dataclasses.is_dataclass(current):
            current = dataclasses.asdict(current)
        if saved_config.get(field) != current:
            raise ValueError(f'Pilot configuration changed since checkpoint creation: {field}')
    del metadata, saved_config

    before_files = checkpoint_inventory(experiment)
    report = {'status': 'running', 'checkpoint_dir': str(experiment), 'persisted_step': 20,
              'requested_completed_step': 21, 'batch_size': 4, 'optimizer_updates_requested': 1,
              'resumed_state_saved': False, 'checkpoint_content_hash_verified': False,
              'scope': 'model, Adam state and global-step continuation; RNG and sampler are not restored upstream',
              'configuration': configuration_summary(config), 'losses': [], 'save_hook_calls': [],
              'optimizer_step_calls': 0}
    upstream = load_upstream('rm75_resume_upstream_train', project_root() / 'openpi/scripts/train_pytorch.py')
    original_load = upstream.load_checkpoint
    captured = {}
    handles = []
    projection_name = 'action_out_proj.weight'
    unused_head_name = 'paligemma_with_expert.gemma_expert.lm_head.weight'

    def optimizer_steps(model, optimizer):
        return {name: int(state['step'].item()) if isinstance(state['step'], torch.Tensor) else int(state['step'])
                for name, parameter in model.named_parameters()
                if (state := optimizer.state.get(parameter)) and 'step' in state}

    def observe_load(model, optimizer, checkpoint_dir, device):
        completed_step = original_load(model, optimizer, checkpoint_dir, device)
        if completed_step != 20:
            raise AssertionError(f'Upstream restored unexpected step {completed_step}')
        parameters = dict(model.named_parameters())
        projection = parameters[projection_name]
        if projection.dtype != torch.float32:
            raise AssertionError(f'{projection_name} must stay FP32, got {projection.dtype}')
        captured['projection_before'] = projection.detach().cpu().clone()
        captured['steps_before'] = optimizer_steps(model, optimizer)
        if not captured['steps_before'] or set(captured['steps_before'].values()) != {20}:
            raise AssertionError('Loaded Adam counters must all equal 20')
        report['restored_global_step'] = completed_step
        report['loaded_optimizer_parameter_count'] = len(captured['steps_before'])
        report['loaded_optimizer_step_histogram'] = dict(Counter(captured['steps_before'].values()))
        report['model_parameter_dtypes_numel'] = dict(Counter({
            dtype: sum(parameter.numel() for parameter in parameters.values() if str(parameter.dtype) == dtype)
            for dtype in {str(parameter.dtype) for parameter in parameters.values()}}))
        report['projection_dtype'] = str(projection.dtype)
        original_step = optimizer.step

        def observe_optimizer_step(*positional, **keyword):
            report['optimizer_step_calls'] += 1
            if report['optimizer_step_calls'] != 1:
                raise AssertionError('Acceptance check must perform exactly one optimizer update')
            gradient = projection.grad
            if gradient is None or not bool(torch.isfinite(gradient).all()):
                raise AssertionError('FP32 output projection gradient is missing or non-finite')
            report['projection_gradient_dtype'] = str(gradient.dtype)
            report['projection_gradient_norm'] = float(gradient.detach().float().norm().item())
            unused_head = parameters[unused_head_name]
            report['unused_expert_head_requires_grad'] = unused_head.requires_grad
            report['unused_expert_head_gradient_is_none'] = unused_head.grad is None
            report['unused_expert_head_has_optimizer_state'] = bool(optimizer.state.get(unused_head))
            if unused_head.grad is not None or optimizer.state.get(unused_head):
                raise AssertionError('The expert vocabulary head unexpectedly participates in training')
            return original_step(*positional, **keyword)

        optimizer.step = observe_optimizer_step

        def observe_forward(module, inputs, losses):
            if isinstance(losses, (tuple, list)):
                losses = torch.stack(losses)
            if not isinstance(losses, torch.Tensor) or not bool(torch.isfinite(losses).all()):
                raise AssertionError('Resume forward loss must be a finite tensor')
            report['losses'].append({'mean': float(losses.detach().mean().item()), 'shape': list(losses.shape)})

        handles.append(model.register_forward_hook(observe_forward))
        return completed_step

    def observe_save(model, optimizer, global_step, active_config, is_main, data_config):
        # This process intentionally never delegates to a checkpoint writer.
        report['save_hook_calls'].append(int(global_step))
        if not is_main or global_step != 21 or report['save_hook_calls'] != [21]:
            raise AssertionError('Expected precisely one completed-step callback at step 21')
        after = optimizer_steps(model, optimizer)
        before = captured['steps_before']
        incremented = after.keys() == before.keys() and all(after[name] == step + 1 for name, step in before.items())
        report['all_loaded_optimizer_steps_incremented_once'] = incremented
        report['completed_optimizer_step_histogram'] = dict(Counter(after.values()))
        projection = dict(model.named_parameters())[projection_name].detach().cpu()
        change = projection - captured['projection_before']
        report['projection_changed_elements'] = int(torch.count_nonzero(change).item())
        report['projection_max_absolute_change'] = float(change.abs().max().item())
        report['projection_change_is_finite'] = bool(torch.isfinite(change).all())
        report['completed_global_step'] = int(global_step)
        if not incremented or not report['projection_changed_elements'] or not report['projection_change_is_finite']:
            raise AssertionError('Resume did not produce one finite optimizer update and a changed FP32 projection')

    upstream.load_checkpoint = observe_load
    upstream.save_checkpoint = observe_save
    upstream.init_logging()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        upstream.train_loop(config)
        if report['save_hook_calls'] != [21] or report['optimizer_step_calls'] != 1 or len(report['losses']) != 1:
            raise AssertionError('The upstream loop did not complete exactly one resumed training step')
        report['status'] = 'passed'
    except BaseException as error:
        report['status'] = 'failed'
        report['error_type'] = type(error).__name__
        report['error'] = str(error)
        raise
    finally:
        for handle in handles:
            handle.remove()
        report['elapsed_seconds'] = time.monotonic() - start
        report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        report['cuda_device_name'] = torch.cuda.get_device_name()
        report['cuda_device_total_bytes'] = torch.cuda.get_device_properties(0).total_memory
        report['checkpoint_inventory_unchanged'] = before_files == checkpoint_inventory(experiment)
        if not report['checkpoint_inventory_unchanged']:
            report['status'] = 'failed'
            report['checkpoint_integrity_error'] = 'Experiment file paths, sizes or modification times changed'
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x') as stream:
            json.dump(report, stream, indent=2)
            stream.write('\n')
        print(json.dumps(report, indent=2))
    if report['status'] != 'passed':
        raise RuntimeError('Resume acceptance failed; inspect the JSON report')


if __name__ == '__main__':
    main()
