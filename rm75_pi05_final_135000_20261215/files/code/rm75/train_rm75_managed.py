#!/usr/bin/env python3
"""Single-A800 RM75 training with fixed validation and bounded checkpoints."""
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


def learning_rate(step, schedule):
    if step < schedule.warmup_steps:
        initial = schedule.peak_lr / (schedule.warmup_steps + 1)
        return initial + (schedule.peak_lr - initial) * step / schedule.warmup_steps
    progress = min(1.0, (step - schedule.warmup_steps) / max(1, schedule.decay_steps - schedule.warmup_steps))
    return float(schedule.decay_lr + (schedule.peak_lr - schedule.decay_lr) * 0.5 * (1 + math.cos(math.pi * progress)))


class ResumableBatches:
    """Uniform shuffled epochs; resume by index, without decoding skipped video."""
    def __init__(self, official_loader, seed, completed_step):
        import torch
        self.loader = official_loader._data_loader.torch_loader
        if self.loader.num_workers != 0 or not self.loader.drop_last:
            raise ValueError('Exact epoch/cursor resume requires num_workers=0 and drop_last=True')
        self.batch_size = self.loader.batch_size
        self.batches_per_epoch = len(self.loader.dataset) // self.batch_size
        self.completed_step = int(completed_step)
        self.seed = int(seed)
        self.iterator = None
        self.epoch = None
        self.torch = torch

    def __next__(self):
        import jax
        from openpi.models.model import Observation
        epoch, offset = divmod(self.completed_step, self.batches_per_epoch)
        if self.iterator is None or epoch != self.epoch:
            generator = self.torch.Generator().manual_seed(self.seed + epoch)
            indices = self.torch.randperm(len(self.loader.dataset), generator=generator).tolist()
            self.loader.batch_sampler.sampler = indices[offset * self.batch_size:]
            # DataLoader worker base seeds use this generator, never training RNG.
            self.loader.generator.manual_seed(self.seed + epoch)
            self.iterator = iter(self.loader)
            self.epoch = epoch
        batch = jax.tree.map(self.torch.as_tensor, next(self.iterator))
        self.completed_step += 1
        return Observation.from_dict(batch), batch['actions']

    def state(self):
        epoch, batch = divmod(self.completed_step, self.batches_per_epoch)
        return {'completed_step': self.completed_step, 'next_epoch': epoch,
                'next_batch_in_epoch': batch, 'batches_per_epoch': self.batches_per_epoch,
                'seed': self.seed, 'method': 'torch.randperm(seed + epoch), skip completed batch indices'}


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--micro-batch-size', type=int, default=32)
    parser.add_argument('--num-train-steps', type=int, default=30000)
    parser.add_argument('--validation-interval', type=int, default=2000)
    parser.add_argument('--validation-samples-per-episode', type=int, default=3)
    parser.add_argument('--validation-max-episodes-per-task', type=int)
    parser.add_argument('--stop-after-step', type=int, help='Integration acceptance only; save before a controlled stop')
    args = parser.parse_args()
    if (not args.exp_name or Path(args.exp_name).name != args.exp_name or args.exp_name.startswith('.')):
        parser.error('Experiment name must be one ordinary directory name')
    if args.micro_batch_size < 1 or 32 % args.micro_batch_size:
        parser.error('Micro batch must divide the fixed global batch size 32')
    if args.num_train_steps < 1 or args.validation_interval < 1:
        parser.error('Step counts must be positive')
    if args.stop_after_step is not None and (args.validation_max_episodes_per_task is None
            or not 0 < args.stop_after_step < args.num_train_steps):
        parser.error('Controlled stops are only available for an explicit integration-validation subset')
    from rm75_openpi import configuration_summary, project_root, register
    from openpi.training import config as configs
    register()
    config = configs.get_config('pi05_rm75_multitask')
    config = dataclasses.replace(config, exp_name=args.exp_name, resume=args.resume,
                                 num_train_steps=args.num_train_steps, save_interval=args.validation_interval,
                                 model=dataclasses.replace(config.model, dtype='bfloat16', pytorch_compile_mode=None))
    root = project_root()
    output = root / 'outputs/rm75_training' / args.exp_name
    output.mkdir(parents=True, exist_ok=True)
    gpu_lock = (root / 'outputs/rm75_gpu_acceptance.lock').open('a')
    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    run_lock = (output / 'trainer.lock').open('a')
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    progress_path = output / 'progress.json'
    if progress_path.exists() and not args.resume:
        raise FileExistsError('Existing run progress; use a new experiment name or explicit --resume')
    previous_progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    progress = {'schema_version': 1, 'exp_name': args.exp_name, 'pid': os.getpid(),
                'started_at_utc': previous_progress.get('started_at_utc', utc_now()),
                'process_started_at_utc': utc_now(), 'completed_step': 0,
                'total_steps': config.num_train_steps, 'batch_size': 32,
                'micro_batch_size': args.micro_batch_size, 'phase': 'initializing',
                'validation_interval': args.validation_interval, 'resume_requested': args.resume,
                'eta_scope': 'remaining training updates only; excludes future validation and saving',
                'best_step': None, 'best_score': None, 'latest_checkpoint': None}

    def update(**values):
        progress.update(values)
        progress.update(updated_at_utc=utc_now(), free_disk_bytes=shutil.disk_usage(root).free)
        atomic_json(progress_path, progress)

    update()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s', force=True)
    try:
        from rm75_checkpoint_store import CheckpointStore
        from rm75_fixed_validation import FixedRM75Validator
        import jax
        import numpy as np
        import safetensors.torch
        import torch
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from openpi.training import data_loader
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError('This managed recipe requires exactly one CUDA GPU')
        torch.set_num_threads(1)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats()
        store = CheckpointStore(config, output)
        if not args.resume and store.latest_path() is not None:
            raise FileExistsError('Existing checkpoint; explicit --resume required')
        weights = Path(config.pytorch_weight_path) / 'model.safetensors'
        accounting = store.preflight_storage(weights.stat().st_size)
        atomic_json(output / 'storage_preflight.json', accounting)
        summary = configuration_summary(config)
        recipe = {'schema_version': 1, 'configuration': summary,
                  'num_train_steps': config.num_train_steps, 'global_batch_size': 32,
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
                      'train_rm75_managed.py', 'rm75_openpi.py', 'rm75_contract.py',
                      'rm75_fixed_validation.py', 'rm75_checkpoint_store.py')},
                  'validation_metric': 'equal-task mean normalized MAE; channels 0:8; exclude action_is_pad',
                  'retention': 'latest and best complete checkpoints; final is an index marker',
                  'shuffle': 'uniform shuffled training frames; torch.randperm(seed + epoch)',
                  'checkpoint_resume': 'model, Adam state, completed step, all RNG states, epoch/batch cursor'}
        signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        recipe_path = output / 'recipe.json'
        if recipe_path.exists() and json.loads(recipe_path.read_text()) != recipe:
            raise RuntimeError('Frozen recipe/code/data changed; refuse incompatible resume')
        atomic_json(recipe_path, recipe)
        metadata = store.latest_metadata() if args.resume else None
        if args.resume and metadata is None:
            raise RuntimeError('No committed checkpoint exists to resume')
        step = 0 if metadata is None else int(metadata['global_step'])
        if step > config.num_train_steps:
            raise RuntimeError('Checkpoint is beyond configured final step')
        if metadata is not None and metadata['runtime_state']['recipe_sha256'] != signature:
            raise RuntimeError('Checkpoint recipe signature differs')
        update(phase='loading_data', completed_step=step, recipe_sha256=signature)
        loader = data_loader.create_data_loader(config, framework='pytorch', shuffle=True)
        data_config = loader.data_config()
        batches = ResumableBatches(loader, config.seed, step)
        if metadata is not None and metadata['runtime_state']['data_cursor'] != batches.state():
            raise RuntimeError('Saved data cursor no longer matches the training dataset')
        update(phase='loading_model')
        model = PI0Pytorch(config.model).to('cuda')
        model.gradient_checkpointing_enable()
        load_path = store.latest_path() / 'model.safetensors' if metadata else weights
        safetensors.torch.load_model(model, str(load_path), strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr_schedule.peak_lr,
                                     betas=(config.optimizer.b1, config.optimizer.b2),
                                     eps=config.optimizer.eps, weight_decay=config.optimizer.weight_decay)
        if metadata is not None:
            optimizer.load_state_dict(torch.load(store.latest_path() / 'optimizer.pt',
                                                map_location='cpu', weights_only=False))
            counters = [int(state['step'].item()) for state in optimizer.state.values() if 'step' in state]
            if not counters or set(counters) != {step}:
                raise RuntimeError('Adam counters differ from the completed checkpoint step')
            restore_rng(metadata['runtime_state']['rng'])
            snapshot = store.snapshot()
            update(resumed_from_step=step, optimizer_states_restored=len(counters),
                   latest_checkpoint=snapshot['latest_path'], best_step=snapshot['best_step'],
                   best_score=snapshot['best_score'])
        model.train()
        validator = FixedRM75Validator(config, output, seed=config.seed,
                                      samples_per_episode=args.validation_samples_per_episode,
                                      max_episodes_per_task=args.validation_max_episodes_per_task)
        def validation_callback(value):
            values = dict(value)
            values['validation_samples_done'] = values.pop('samples_done', 0)
            values['validation_samples_total'] = values.pop('samples_total', 0)
            values.pop('step', None)
            update(**values)

        if metadata is None:
            update(phase='validating', validation_step=0)
            baseline = validator.evaluate(model, 0, progress_callback=validation_callback)
            update(baseline_validation_score=baseline['score'])
            logging.info('Baseline validation: samples=%s score=%.6f', baseline['samples_count'], baseline['score'])
        durations = deque(maxlen=100)
        stop_at = args.stop_after_step or config.num_train_steps
        if stop_at <= step and step < config.num_train_steps:
            raise ValueError('Requested integration stop must exceed the resumed step')
        update(phase='training')
        with (output / 'training_metrics.jsonl').open('a', buffering=1) as metrics:
            while step < stop_at:
                started = time.monotonic()
                observation, actions = next(batches)
                lr = learning_rate(step, config.lr_schedule)
                for group in optimizer.param_groups:
                    group['lr'] = lr
                loss_value = 0.0
                for offset in range(0, 32, args.micro_batch_size):
                    end = offset + args.micro_batch_size
                    obs_gpu = jax.tree.map(lambda value: value[offset:end].to('cuda'), observation)
                    act_gpu = actions[offset:end].to(device='cuda', dtype=torch.float32)
                    losses = model(obs_gpu, act_gpu)
                    if isinstance(losses, (list, tuple)):
                        losses = torch.stack(losses)
                    loss = losses.mean() * (args.micro_batch_size / 32)
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite training loss; stopping before optimizer update')
                    loss.backward()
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
                       'mean_step_seconds': mean, 'eta_seconds': (config.num_train_steps - step) * mean,
                       'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                       'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()}
                metrics.write(json.dumps(row, allow_nan=False) + '\n')
                update(phase='training', **row)
                if step <= 3 or step % config.log_interval == 0:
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
                           last_saved_step=step)
                    logging.info('Checkpoint committed step=%d score=%.6f best=%d retained=%s',
                                 step, validation['score'], receipt['best_step'], receipt['retained_steps'])
        final_phase = 'completed' if step == config.num_train_steps else 'acceptance_stopped'
        update(phase=final_phase, completed_at_utc=utc_now(), completed_step=step,
               eta_seconds=0 if final_phase == 'completed' else progress.get('eta_seconds'))
        logging.info('Run %s at completed_step=%d', final_phase, step)
    except BaseException as exc:
        update(phase='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        raise
    finally:
        gpu_lock.close()
        run_lock.close()


if __name__ == '__main__':
    main()
