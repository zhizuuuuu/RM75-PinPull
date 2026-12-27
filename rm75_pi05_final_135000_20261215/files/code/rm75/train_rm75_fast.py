#!/usr/bin/env python3
"""Accelerated RM75 continuation from the pinned 30000-step model to the plan target."""
import argparse
from collections import deque
import dataclasses
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import time
import traceback

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.new')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def rng_state():
    import numpy as np
    import torch
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch_cpu': torch.get_rng_state(), 'torch_cuda': torch.cuda.get_rng_state_all()}


def restore_rng(value):
    import numpy as np
    import torch
    random.setstate(value['python'])
    np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch_cpu'])
    torch.cuda.set_rng_state_all(value['torch_cuda'])


def main():
    run_started = time.monotonic()
    from rm75_fast_training import load_fast_plan, check_fast_compatibility, GPUTelemetry, speed_summary, LATEST_RETENTION
    from rm75_fast_data import FastBatches
    from rm75_fast_compile import prepare_compiled_training
    from rm75_continuation import (ContinuationSchedule, check_metadata, check_optimizer_steps,
                                   check_recipe_compatibility, load_plan, recipe_signature,
                                   storage_preflight, verify_source)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', required=True)
    parser.add_argument('--continuation-plan', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-step', type=int,
                        help='Save and stop at this step for the explicit save/reload acceptance; does not change the final target')
    parser.add_argument('--preflight-only', action='store_true', help='Verify source/recipe/metadata/space; no model or updates')
    for key in ('micro_batch_size', 'num_train_steps', 'validation_interval',
                'validation_samples_per_episode', 'validation_max_episodes_per_task'):
        parser.add_argument('--' + key.replace('_', '-'), type=int)
    args = parser.parse_args()
    plan = load_fast_plan(args.continuation_plan)
    if args.stop_after_step is not None and not plan['source']['step'] < args.stop_after_step <= plan['num_train_steps']:
        parser.error('stop-after-step must be after the parent and no later than the final target')
    latest_only = plan.get('checkpoint_retention') == 'latest'
    if args.exp_name != plan['exp_name']:
        parser.error('Experiment name must match the pinned continuation plan')
    for key in ('micro_batch_size', 'num_train_steps', 'validation_interval',
                'validation_samples_per_episode', 'validation_max_episodes_per_task'):
        if getattr(args, key) is not None and getattr(args, key) != plan[key]:
            parser.error(f'{key} override differs from the continuation plan')
        setattr(args, key, plan[key])
    schedule = ContinuationSchedule(**plan['lr_schedule'])
    from rm75_openpi import configuration_summary, project_root, register
    from openpi.training import config as configs
    register()
    config = configs.get_config('pi05_rm75_multitask')
    config = dataclasses.replace(config, exp_name=args.exp_name, resume=args.resume,
                                 num_train_steps=args.num_train_steps, save_interval=args.validation_interval,
                                 lr_schedule=schedule, batch_size=64, num_workers=4,
                                 model=dataclasses.replace(config.model, dtype='bfloat16', pytorch_compile_mode=None))
    root = project_root()
    parent_recipe, parent_manifest, source_checkpoint = verify_source(root, plan)
    output = root / 'outputs/rm75_training' / args.exp_name
    if not args.preflight_only:
        output.mkdir(parents=True, exist_ok=True)
    gpu_lock = (root / 'outputs/rm75_gpu_acceptance.lock').open('a')
    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_lock = None
    if not args.preflight_only:
        run_lock = (output / 'trainer.lock').open('a')
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    progress_path = output / 'progress.json'
    if progress_path.exists() and not args.resume and not args.preflight_only:
        raise FileExistsError('Existing run progress; use a new experiment name or explicit --resume')
    previous_progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    progress = {'schema_version': 1, 'exp_name': args.exp_name, 'pid': os.getpid(),
                'started_at_utc': previous_progress.get('started_at_utc', utc_now()),
                'process_started_at_utc': utc_now(), 'completed_step': plan['source']['step'],
                'source_checkpoint': str(source_checkpoint), 'source_step': plan['source']['step'],
                'baseline_validation_score': parent_manifest['score'],
                'total_steps': config.num_train_steps, 'batch_size': 64,
                'micro_batch_size': args.micro_batch_size, 'phase': 'initializing',
                'validation_interval': args.validation_interval, 'resume_requested': args.resume,
                'checkpoint_retention': 'latest' if latest_only else 'latest_and_best',
                'stop_after_step': args.stop_after_step,
                'eta_scope': 'remaining training updates only; excludes future validation and saving',
                'best_step': None, 'best_score': None, 'latest_checkpoint': None}

    def update(**values):
        progress.update(values)
        progress.update(updated_at_utc=utc_now(), free_disk_bytes=shutil.disk_usage(root).free)
        if not args.preflight_only:
            atomic_json(progress_path, progress)

    update()
    telemetry = None
    batches = None
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    try:
        from rm75_checkpoint_store import CheckpointStore
        from rm75_fast_checkpoint import LatestCheckpointStore
        from rm75_fixed_validation import FixedRM75Validator
        import jax
        import numpy as np
        import safetensors.torch
        import torch
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from openpi.training import data_loader
        if not args.preflight_only and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
            raise RuntimeError('This managed recipe requires exactly one CUDA GPU')
        torch.set_num_threads(1)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        if not args.preflight_only:
            torch.cuda.reset_peak_memory_stats()
        store_type = LatestCheckpointStore if latest_only else CheckpointStore
        store = None if args.preflight_only else store_type(config, output)
        if store is not None and not args.resume and store.latest_path() is not None:
            raise FileExistsError('Existing continuation checkpoint; explicit --resume required')
        weights = Path(config.pytorch_weight_path) / 'model.safetensors'
        accounting = (storage_preflight(root, parent_manifest, weights.stat().st_size)
                      if store is None else store.preflight_storage(weights.stat().st_size))
        if not args.preflight_only:
            atomic_json(output / 'storage_preflight.json', accounting)
        summary = configuration_summary(config)
        if latest_only:
            summary['validation'] = 'every 27000 cumulative steps and final; 414 fixed samples; latest-only retention'
        recipe = {'schema_version': 1, 'configuration': summary,
                  'num_train_steps': config.num_train_steps, 'global_batch_size': 64,
                  'micro_batch_size': args.micro_batch_size, 'seed': config.seed,
                  'model': dataclasses.asdict(config.model),
                  'optimizer': dataclasses.asdict(config.optimizer),
                  'lr_schedule': dataclasses.asdict(config.lr_schedule),
                  'validation_interval': args.validation_interval,
                  'validation_samples_per_episode': args.validation_samples_per_episode,
                  'validation_max_episodes_per_task': args.validation_max_episodes_per_task,
                  'split_sha256': sha256(config.data.manifest_path),
                  'normalization_sha256': sha256(summary['norm_stats_path']),
                  'base_weights_sha256': sha256(weights),
                  'source_sha256': {name: sha256(Path(__file__).parent / name) for name in (
                      'train_rm75_fast.py', 'rm75_fast_training.py', 'rm75_fast_data.py',
                      'rm75_fast_compile.py', 'rm75_fast_checkpoint.py', 'rm75_continuation.py', 'train_rm75_managed.py',
                      'rm75_openpi.py', 'rm75_contract.py',
                      'rm75_fixed_validation.py', 'rm75_checkpoint_store.py')},
                  'validation_metric': 'equal-task mean normalized MAE; channels 0:8; exclude action_is_pad',
                  'retention': LATEST_RETENTION if latest_only else 'latest and best complete checkpoints; final is an index marker',
                  'shuffle': 'uniform shuffled training frames; torch.randperm(seed + epoch)',
                  'checkpoint_resume': 'model, Adam state, completed step, all RNG states, epoch/batch cursor'}
        recipe['continuation'] = {'plan': plan, 'source_checkpoint': str(source_checkpoint),
                                  'parent_checkpoint_files': parent_manifest['files']}
        check_fast_compatibility(parent_recipe, recipe)
        signature = recipe_signature(recipe)
        recipe_path = output / 'recipe.json'
        if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
            raise RuntimeError('Frozen recipe/code/data changed; refuse incompatible resume')
        if args.preflight_only:
            metadata = torch.load(source_checkpoint / 'metadata.pt', map_location='cpu', weights_only=False)
            check_metadata(metadata, step=plan['source']['step'], signature=plan['source']['recipe_signature'])
            print(json.dumps({'status': 'preflight_passed', 'exp_name': args.exp_name,
                              'source_step': plan['source']['step'], 'target_step': config.num_train_steps,
                              'recipe_sha256': signature, 'storage': accounting,
                              'data_cursor': metadata['runtime_state']['data_cursor'],
                              'schedule': dataclasses.asdict(schedule),
                              'model_loaded': False, 'training_started': False}, indent=2))
            return
        atomic_json(recipe_path, recipe)
        continuation_path = store.latest_path() if args.resume else None
        from_parent = continuation_path is None
        load_checkpoint = source_checkpoint if from_parent else continuation_path
        metadata = (torch.load(source_checkpoint / 'metadata.pt', map_location='cpu', weights_only=False)
                    if from_parent else store.latest_metadata())
        step = int(metadata['global_step'])
        if not plan['source']['step'] <= step <= config.num_train_steps:
            raise RuntimeError('Checkpoint is outside the continuation range')
        if args.stop_after_step is not None and args.stop_after_step <= step:
            raise RuntimeError('Acceptance stop must be after the restored checkpoint step')
        if from_parent and step != plan['source']['step']:
            raise RuntimeError('Parent step differs from the pinned source')
        check_metadata(metadata, step=step,
                       signature=plan['source']['recipe_signature'] if from_parent else signature)
        atomic_json(output / 'continuation_source.json', {
            'plan': plan, 'source_checkpoint': str(source_checkpoint),
            'parent_validation_score': parent_manifest['score'],
            'source_read_only': True, 'resume_checkpoint': str(load_checkpoint),
            'resumed_from_parent': from_parent, 'resumed_step': step,
            'recipe_sha256': signature, 'updated_at_utc': utc_now()})
        update(phase='loading_data', completed_step=step, recipe_sha256=signature)
        # Build the identical transformed dataset without starting the official
        # iterator; FastBatches owns worker processes and the committed sample cursor.
        loader = data_loader.create_data_loader(dataclasses.replace(config, num_workers=0), framework='pytorch', shuffle=True)
        data_config = loader.data_config()
        batches = FastBatches(loader, config.seed, metadata['runtime_state']['data_cursor'],
                              source_batch_size=32, batch_size=64, workers=4, prefetch_factor=2)
        update(data_cursor=batches.state())
        update(phase='loading_model')
        model = PI0Pytorch(config.model).to('cuda')
        model.gradient_checkpointing_disable()
        load_path = load_checkpoint / 'model.safetensors'
        safetensors.torch.load_model(model, str(load_path), strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr_schedule.peak_lr,
                                     betas=(config.optimizer.b1, config.optimizer.b2),
                                     eps=config.optimizer.eps, weight_decay=config.optimizer.weight_decay)
        if metadata is not None:
            optimizer.load_state_dict(torch.load(load_checkpoint / 'optimizer.pt',
                                                map_location='cpu', weights_only=False))
            optimizer_states_count = check_optimizer_steps(optimizer, step)
            restore_rng(metadata['runtime_state']['rng'])
            snapshot = store.snapshot()
            update(resumed_from_step=step, optimizer_states_restored=optimizer_states_count,
                   latest_checkpoint=str(load_checkpoint),
                   best_step=None if latest_only else (plan['source']['step'] if from_parent else snapshot['best_step']),
                   best_score=None if latest_only else (parent_manifest['score'] if from_parent else snapshot['best_score']),
                   best_observed_step=snapshot.get('best_observed_step'),
                   best_observed_score=snapshot.get('best_observed_score'))
        model.train()
        model, compiled_forward, acceleration = prepare_compiled_training(model, compile_threads=2)
        atomic_json(output / 'acceleration.json', acceleration)
        logging.info('Acceleration configured: %s', acceleration)
        telemetry = GPUTelemetry(output / 'gpu_telemetry.csv')
        validator = FixedRM75Validator(config, output, seed=config.seed,
                                      samples_per_episode=args.validation_samples_per_episode,
                                      max_episodes_per_task=args.validation_max_episodes_per_task)
        def validation_callback(value):
            values = dict(value)
            values['validation_samples_done'] = values.pop('samples_done', 0)
            values['validation_samples_total'] = values.pop('samples_total', 0)
            values.pop('step', None)
            update(**values)

        durations = deque(maxlen=100)
        stop_at = args.stop_after_step if args.stop_after_step is not None else config.num_train_steps
        setup_seconds = time.monotonic() - run_started
        update(phase='training', setup_seconds=setup_seconds, acceleration=acceleration)
        with (output / 'training_metrics.jsonl').open('a', buffering=1) as metrics:
            while step < stop_at:
                started = time.monotonic()
                observation, actions = next(batches)
                data_wait_seconds = time.monotonic() - started
                compute_started = time.monotonic()
                first_timing = {}
                if step == plan['source']['step']:
                    update(phase='compiling_first_update')
                lr = schedule.value(step)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                loss_value = 0.0
                for offset in range(0, 64, args.micro_batch_size):
                    end = offset + args.micro_batch_size
                    obs_gpu = jax.tree.map(lambda value: value[offset:end].to('cuda', non_blocking=True), observation)
                    act_gpu = actions[offset:end].to(device='cuda', dtype=torch.float32, non_blocking=True)
                    forward_started = time.monotonic()
                    losses = compiled_forward(obs_gpu, act_gpu)
                    if step == plan['source']['step']:
                        torch.cuda.synchronize()
                        first_timing['first_forward_seconds'] = first_timing.get('first_forward_seconds', 0.0) + time.monotonic() - forward_started
                    if isinstance(losses, (list, tuple)):
                        losses = torch.stack(losses)
                    loss = losses.mean() * (args.micro_batch_size / 64)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite training loss; stopping before optimizer update')
                    backward_started = time.monotonic()
                    loss.backward()
                    if step == plan['source']['step']:
                        torch.cuda.synchronize()
                        first_timing['first_backward_seconds'] = first_timing.get('first_backward_seconds', 0.0) + time.monotonic() - backward_started
                    loss_value += float(loss.detach())
                    del obs_gpu, act_gpu, losses, loss
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.optimizer.clip_gradient_norm,
                                                           error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                del observation, actions
                step += 1
                elapsed = time.monotonic() - started
                durations.append(elapsed)
                mean = sum(durations) / len(durations)
                row = {'completed_step': step, 'timestamp_utc': utc_now(), 'loss': loss_value,
                       'learning_rate': lr, 'grad_norm': float(grad_norm), 'step_seconds': elapsed,
                       'data_wait_seconds': data_wait_seconds, 'compute_seconds': time.monotonic() - compute_started,
                       'samples_per_second': 64 / elapsed, 'batch_size': 64, **first_timing,
                       'mean_step_seconds': mean, 'eta_seconds': (config.num_train_steps - step) * mean,
                       'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()}
                metrics.write(json.dumps(row, allow_nan=False) + '\n')
                update(phase='training', **row)
                if step <= plan['source']['step'] + 3 or step % config.log_interval == 0:
                    logging.info('completed_step=%d/%d loss=%.6f lr=%.3g grad_norm=%.4f seconds=%.2f',
                                 step, config.num_train_steps, loss_value, lr, float(grad_norm), elapsed)
                if step % args.validation_interval == 0 or step == stop_at:
                    update(phase='validating', validation_step=step)
                    validation = validator.evaluate(model, step, progress_callback=validation_callback)
                    update(phase='saving', validation_score=validation['score'])
                    receipt = store.save(model, optimizer, step, data_config, validation,
                                         {'rng': rng_state(), 'data_cursor': batches.state(),
                                          'recipe_sha256': signature, 'completed_step': step})
                    atomic_json(output / f'save_receipt_step_{step:06d}.json', receipt)
                    update(phase='training', latest_checkpoint=receipt['path'],
                           best_step=receipt['best_step'], best_score=receipt['best_score'],
                           best_observed_step=store.snapshot().get('best_observed_step'),
                           best_observed_score=store.snapshot().get('best_observed_score'),
                           last_saved_step=step)
                    logging.info('Checkpoint committed step=%d score=%.6f best=%s retained=%s',
                                 step, validation['score'], receipt['best_step'], receipt['retained_steps'])
        final_phase = 'completed' if step == config.num_train_steps else 'acceptance_stopped'
        update(phase=final_phase, completed_at_utc=utc_now(), completed_step=step,
               eta_seconds=0 if final_phase == 'completed' else progress.get('eta_seconds'))
        timing = speed_summary(output, source_step=plan['source']['step'], batch_size=64,
                               setup_seconds=setup_seconds, end_to_end_seconds=time.monotonic() - run_started)
        atomic_json(output / 'speed_summary.json', timing)
        logging.info('Run %s at completed_step=%d; speed_summary=%s', final_phase, step, timing)
    except BaseException as exc:
        update(phase='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        if telemetry is not None:
            telemetry.close()
        if batches is not None:
            batches.shutdown()
        gpu_lock.close()
        if run_lock is not None:
            run_lock.close()


if __name__ == '__main__':
    main()
