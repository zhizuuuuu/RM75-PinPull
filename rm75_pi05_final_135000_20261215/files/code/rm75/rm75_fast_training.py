#!/usr/bin/env python3
"""Configuration and performance records for authorized fast continuations."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import statistics
import subprocess

from rm75_continuation import ContinuationSchedule, check_recipe_compatibility, plain_path

LATEST_RETENTION = 'latest complete checkpoint only; validation history retained; final is an index marker'


def load_fast_plan(path):
    plan = json.loads(plain_path(path).read_text())
    if plan.get('schema') != 'rm75_fast_continuation_v1':
        raise ValueError('Expected the fast continuation plan')
    import re
    for name in (plan['exp_name'], plan['source']['exp_name']):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}', name):
            raise ValueError('Invalid experiment name')
    if plan['exp_name'] == plan['source']['exp_name']:
        raise ValueError('Fast continuation must preserve its parent experiment')
    if (plan['source']['step'] != 30000 or plan['num_train_steps'] not in (31000, 135000)
            or plan['global_batch_size'] != 64 or plan['micro_batch_size'] not in (8, 16, 32, 64)):
        raise ValueError('This plan authorizes batch64 from 30000 to 31000 or 135000')
    if (plan['num_workers'] != 4 or plan['prefetch_factor'] != 2
            or plan['gradient_checkpointing'] is not False or plan['compile_mode'] != 'default'
            or plan['compile_threads'] != 2):
        raise ValueError('Unexpected acceleration configuration')
    retention = plan.get('checkpoint_retention', 'latest_and_best')
    if retention not in ('latest', 'latest_and_best'):
        raise ValueError('Unknown checkpoint retention policy')
    expected_interval = 27000 if retention == 'latest' else 2000
    if retention == 'latest' and plan['num_train_steps'] != 135000:
        raise ValueError('Latest-only retention is authorized for the 135000-step plan')
    if (plan['validation_interval'] != expected_interval or plan['validation_samples_per_episode'] != 3
            or plan['validation_max_episodes_per_task'] is not None):
        raise ValueError('Validation must preserve the original full414-sample protocol')
    schedule = ContinuationSchedule(**plan['lr_schedule'])
    if schedule.start_step != plan['source']['step'] or schedule.decay_steps < plan['num_train_steps']:
        raise ValueError('Schedule does not cover the requested continuation')
    if plan['num_train_steps'] == 135000 and (
            schedule.decay_steps != 135000 or plan['micro_batch_size'] != 8):
        raise ValueError('The 135000-step continuation requires microbatch8 and decay ending at 135000')
    for key in ('manifest_sha256', 'recipe_file_sha256', 'recipe_signature'):
        if not re.fullmatch('[0-9a-f]{64}', plan['source'][key]):
            raise ValueError('Invalid parent signature')
    return plan


def check_fast_compatibility(parent, current):
    # User expressly approved larger batches and parallel data loading. All
    # other invariants still go through the original strict comparison.
    comparable = copy.deepcopy(current)
    if current['global_batch_size'] != 64 or current['micro_batch_size'] not in (8, 16, 32, 64):
        raise ValueError('Unexpected fast-run batch sizes')
    if current['configuration']['batch_size'] != 64 or current['configuration']['num_workers'] != 4:
        raise ValueError('Runtime and fast plan differ')
    comparable['global_batch_size'] = parent['global_batch_size']
    comparable['micro_batch_size'] = parent['micro_batch_size']
    comparable['configuration']['batch_size'] = parent['configuration']['batch_size']
    comparable['configuration']['num_workers'] = parent['configuration']['num_workers']
    if current['continuation']['plan'].get('checkpoint_retention') == 'latest':
        if (current['retention'] != LATEST_RETENTION or current['validation_interval'] != 27000
                or current['configuration']['save_interval'] != 27000):
            raise ValueError('Latest-only continuation must validate and save every 27000 steps')
        comparable['validation_interval'] = parent['validation_interval']
        comparable['retention'] = parent['retention']
        comparable['configuration']['save_interval'] = parent['configuration']['save_interval']
        comparable['configuration']['validation'] = parent['configuration']['validation']
    check_recipe_compatibility(parent, comparable)


class GPUTelemetry:
    """A bounded-rate observer of this run; does not allocate CUDA memory."""
    def __init__(self, path):
        self.path = Path(path)
        self.file = self.path.open('ab', buffering=0)
        self.process = subprocess.Popen([
            'nvidia-smi', '--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw',
            '--format=csv,noheader,nounits', '--loop-ms=1000'],
            stdin=subprocess.DEVNULL, stdout=self.file, stderr=subprocess.STDOUT)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        self.file.close()


def speed_summary(output, *, source_step, batch_size, setup_seconds, end_to_end_seconds):
    # Restarts may leave repeated rows beyond the last committed checkpoint;
    # use the most recent occurrence of each optimizer step.
    rows = {}
    for line in (Path(output) / 'training_metrics.jsonl').read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        rows[row['completed_step']] = row
    ordered = [rows[k] for k in sorted(rows) if k > source_step]
    if not ordered:
        return {'completed_updates': 0}
    stable = ordered[20:] if len(ordered) > 20 else []
    def summarize(items):
        if not items:
            return None
        values = [r['step_seconds'] for r in items]
        return {'updates': len(items), 'mean_step_seconds': statistics.mean(values),
                'median_step_seconds': statistics.median(values),
                'samples_per_second': len(items) * batch_size / sum(values),
                'mean_data_wait_seconds': statistics.mean(r['data_wait_seconds'] for r in items),
                'mean_compute_seconds': statistics.mean(r['compute_seconds'] for r in items)}
    result = {'completed_updates': len(ordered), 'source_step': source_step,
              'final_step': ordered[-1]['completed_step'], 'batch_size': batch_size,
              'new_sample_exposures': len(ordered) * batch_size,
              'all_updates': summarize(ordered), 'stable_excluding_first20': summarize(stable),
              'initialization_seconds': setup_seconds, 'end_to_end_seconds': end_to_end_seconds,
              'first_update_seconds_including_lazy_compilation': ordered[0]['step_seconds'],
              'first_forward_seconds_including_lazy_compilation': ordered[0].get('first_forward_seconds'),
              'first_backward_seconds_including_lazy_compilation': ordered[0].get('first_backward_seconds'),
              'peak_cuda_allocated_GiB': max(r['cuda_peak_allocated_bytes'] for r in ordered) / 1024**3,
              'peak_cuda_reserved_GiB': max(r['cuda_peak_reserved_bytes'] for r in ordered) / 1024**3,
              'timing_note': 'Compilation is included in the first update; not a separately measured pure compiler duration. End-to-end includes source checks, loading, final validation and saving.'}
    return result
