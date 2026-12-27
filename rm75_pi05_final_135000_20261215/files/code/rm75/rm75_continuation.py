#!/usr/bin/env python3
"""Explicit, verified continuation from an immutable RM75 parent checkpoint."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

SHARED_SOURCES = ('rm75_openpi.py', 'rm75_contract.py',
                  'rm75_fixed_validation.py', 'rm75_checkpoint_store.py')
PAYLOAD = {'model.safetensors', 'optimizer.pt', 'metadata.pt', 'assets/rm75/norm_stats.json'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def recipe_signature(recipe):
    # Preserve the original trainer's exact canonical JSON convention.
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def plain_path(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError(f'Symbolic-link path is not allowed: {path}')
    return path


@dataclasses.dataclass(frozen=True)
class ContinuationSchedule:
    start_step: int
    warmup_steps: int
    initial_lr: float
    peak_lr: float
    decay_steps: int
    decay_lr: float

    def __post_init__(self):
        if (type(self.start_step) is not int or type(self.warmup_steps) is not int
                or type(self.decay_steps) is not int or self.start_step < 1
                or self.warmup_steps < 1
                or self.decay_steps <= self.start_step + self.warmup_steps):
            raise ValueError('Invalid continuation schedule step boundaries')
        if any(not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0
               for x in (self.initial_lr, self.peak_lr, self.decay_lr)):
            raise ValueError('Learning rates must be finite and positive')
        if max(self.initial_lr, self.decay_lr) > self.peak_lr:
            raise ValueError('Schedule endpoints cannot exceed its peak')

    def value(self, completed_step):
        """LR for the next update; source=30000 starts update30001 at initial_lr."""
        if not self.start_step <= completed_step <= self.decay_steps:
            raise ValueError('Completed step is outside the continuation schedule')
        peak_step = self.start_step + self.warmup_steps
        if completed_step < peak_step:
            fraction = (completed_step - self.start_step) / self.warmup_steps
            return self.initial_lr + (self.peak_lr - self.initial_lr) * fraction
        fraction = (completed_step - peak_step) / (self.decay_steps - peak_step)
        return self.decay_lr + (self.peak_lr - self.decay_lr) * 0.5 * (1 + math.cos(math.pi * fraction))


def load_plan(path):
    plan = json.loads(plain_path(path).read_text(encoding='utf-8'))
    if plan.get('schema') != 'rm75_continuation_v1':
        raise ValueError('Unknown continuation plan schema')
    for name in (plan['exp_name'], plan['source']['exp_name']):
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', name):
            raise ValueError('Invalid experiment name')
    if plan['exp_name'] == plan['source']['exp_name']:
        raise ValueError('Continuation requires a new experiment; parent must remain unchanged')
    for name in ('num_train_steps', 'global_batch_size', 'micro_batch_size', 'validation_interval',
                 'validation_samples_per_episode'):
        if type(plan[name]) is not int or plan[name] <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if (plan['global_batch_size'] != 32 or plan['micro_batch_size'] != 32
            or plan['validation_samples_per_episode'] != 3
            or plan.get('validation_max_episodes_per_task') is not None):
        raise ValueError('Preserve batch32 and full414-sample validation for this continuation')
    schedule = ContinuationSchedule(**plan['lr_schedule'])
    if (type(plan['source']['step']) is not int or schedule.start_step != plan['source']['step']
            or schedule.decay_steps != plan['num_train_steps']):
        raise ValueError('Plan steps and schedule boundaries differ')
    for name in ('manifest_sha256', 'recipe_file_sha256', 'recipe_signature'):
        if not re.fullmatch('[0-9a-f]{64}', plan['source'][name]):
            raise ValueError(f'Invalid source {name}')
    return plan


def source_paths(root, plan):
    root = plain_path(root)
    parent = plan['source']
    checkpoint = plain_path(root / 'checkpoints/pi05_rm75_multitask' / parent['exp_name'] / str(parent['step']))
    run = plain_path(root / 'outputs/rm75_training' / parent['exp_name'])
    return checkpoint, run


def verify_source(root, plan, *, verify_hashes=True):
    """Read only: never instantiate the mutating CheckpointStore on the parent."""
    checkpoint, run = source_paths(root, plan)
    expected = plan['source']
    recipe_path, manifest_path = run / 'recipe.json', checkpoint / '.rm75_checkpoint.json'
    for path in (recipe_path, manifest_path):
        plain_path(path)
    if sha256(recipe_path) != expected['recipe_file_sha256']:
        raise ValueError('Parent recipe file SHA256 differs from the approved source')
    old = json.loads(recipe_path.read_text())
    if recipe_signature(old) != expected['recipe_signature']:
        raise ValueError('Parent canonical recipe signature differs')
    if sha256(manifest_path) != expected['manifest_sha256']:
        raise ValueError('Parent checkpoint manifest SHA256 differs')
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('status') != 'complete' or manifest.get('step') != expected['step']
            or set(manifest.get('files', {})) != PAYLOAD):
        raise ValueError('Parent checkpoint is incomplete or at a different step')
    actual = set()
    for path in checkpoint.rglob('*'):
        plain_path(path)
        if path.is_file():
            actual.add(path.relative_to(checkpoint).as_posix())
        elif not path.is_dir():
            raise ValueError(f'Unexpected checkpoint entry: {path}')
    if actual != PAYLOAD | {'.rm75_checkpoint.json'}:
        raise ValueError('Unexpected checkpoint files; refusing to continue')
    for name, record in manifest['files'].items():
        path = plain_path(checkpoint / name)
        if (path.stat().st_size != record['bytes']
                or (verify_hashes and sha256(path) != record['sha256'])):
            raise ValueError(f'Parent checkpoint payload verification failed: {name}')
    if sum(record['bytes'] for record in manifest['files'].values()) != manifest['payload_bytes']:
        raise ValueError('Parent checkpoint byte accounting differs')
    if old['num_train_steps'] != expected['step'] or old['global_batch_size'] != 32:
        raise ValueError('Expected the completed batch32 parent experiment')
    for name in SHARED_SOURCES:
        if sha256(plain_path(Path(root) / 'scripts' / name)) != old['source_sha256'][name]:
            raise ValueError(f'Frozen training component changed: {name}')
    return old, manifest, checkpoint


def check_recipe_compatibility(parent, current):
    """Only the explicit schedule, target steps, trainer and lineage may change."""
    keys = ('global_batch_size', 'micro_batch_size', 'seed', 'model', 'optimizer',
            'validation_interval', 'validation_samples_per_episode', 'validation_max_episodes_per_task',
            'split_sha256', 'normalization_sha256', 'base_weights_sha256', 'validation_metric',
            'retention', 'shuffle', 'checkpoint_resume')
    for key in keys:
        if parent[key] != current[key]:
            raise ValueError(f'Continuation changed frozen recipe field: {key}')
    def comparable_summary(recipe):
        return {key: value for key, value in recipe['configuration'].items() if key not in ('steps', 'lr_schedule')}
    if comparable_summary(parent) != comparable_summary(current):
        raise ValueError('Continuation changed frozen data/model configuration')
    for name in SHARED_SOURCES:
        if parent['source_sha256'][name] != current['source_sha256'][name]:
            raise ValueError(f'Continuation changed frozen source: {name}')


def check_metadata(metadata, *, step, signature):
    runtime = metadata['runtime_state']
    if (metadata['global_step'] != step or metadata['checkpoint_step'] != step
            or runtime['completed_step'] != step or runtime['data_cursor']['completed_step'] != step):
        raise ValueError('Checkpoint step/cursor fields disagree')
    if runtime['recipe_sha256'] != signature:
        raise ValueError('Checkpoint recipe signature differs')
    if set(runtime['rng']) != {'python', 'numpy', 'torch_cpu', 'torch_cuda'}:
        raise ValueError('Checkpoint random-number state is incomplete')


def check_optimizer_steps(optimizer, step):
    counters = [int(state['step'].item()) for state in optimizer.state.values() if 'step' in state]
    if not counters or set(counters) != {step}:
        raise ValueError('Adam counters differ from the completed checkpoint step')
    return len(counters)


def storage_preflight(root, parent_manifest, weight_bytes):
    """New experiment budget; old model is already charged in current disk usage."""
    estimate = math.ceil(int(weight_bytes) * 3.3) + 1024**2
    reserve = 8 * 1024**3
    free = shutil.disk_usage(root).free
    required = 3 * estimate + reserve
    result = {'free_bytes': free, 'estimated_new_checkpoint_bytes': estimate,
              'new_checkpoint_peak_copies': 3, 'reserve_bytes': reserve,
              'additional_free_required_bytes': required, 'margin_bytes': free - required,
              'parent_checkpoint_bytes_already_on_disk': parent_manifest['payload_bytes'],
              'parent_preserved': True, 'new_run_retention': 'latest + best; temporary new copy during save',
              'passed': free >= required}
    if not result['passed']:
        raise RuntimeError('Insufficient continuation storage: ' + json.dumps(result, sort_keys=True))
    return result


def main():
    parser = argparse.ArgumentParser(description='Read-only continuation source and space check; no training')
    parser.add_argument('--plan', required=True)
    parser.add_argument('--root', default='/root/autodl-tmp/pi_real')
    parser.add_argument('--check-metadata', action='store_true', help='Requires the original pi conda environment')
    args = parser.parse_args()
    plan = load_plan(args.plan)
    parent, manifest, path = verify_source(args.root, plan)
    result = {'plan': plan, 'source_checkpoint': str(path), 'parent_sha256_passed': True,
              'storage': storage_preflight(args.root, manifest,
                  (Path(parent['configuration']['pytorch_weight_path']) / 'model.safetensors').stat().st_size),
              'training_started': False}
    if args.check_metadata:
        import torch
        metadata = torch.load(path / 'metadata.pt', map_location='cpu', weights_only=False)
        check_metadata(metadata, step=plan['source']['step'], signature=plan['source']['recipe_signature'])
        result['metadata_passed'] = True
        result['data_cursor'] = metadata['runtime_state']['data_cursor']
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
