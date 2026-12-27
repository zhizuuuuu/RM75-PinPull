#!/usr/bin/env python3
"""Run three real training updates to measure GPU capacity, without saving weights."""
import argparse
import dataclasses
import json
import os
from pathlib import Path
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import torch
    from rm75_openpi import project_root, register
    from openpi.training import config as configs
    from train_rm75_pi05 import load_upstream
    register()
    cfg = configs.get_config('pi05_rm75_multitask')
    cfg = dataclasses.replace(cfg, batch_size=args.batch_size, num_train_steps=3, log_interval=1,
                              checkpoint_base_dir=str(args.output.parent / 'probe_directories'),
                              exp_name=f'batch{args.batch_size}',
                              model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    report = {'status': 'running', 'batch_size': args.batch_size, 'updates_completed': 0,
              'checkpoint_saved': False, 'formal_training_started': False}
    upstream = load_upstream('rm75_batch_probe_train', project_root() / 'openpi/scripts/train_pytorch.py')
    def observe(model, optimizer, step, config, is_main, data_config):
        report['updates_completed'] = int(step)
        counters = [int(s['step'].item()) for s in optimizer.state.values() if 'step' in s]
        assert counters and set(counters) == {step}
        report['optimizer_states'] = len(counters)
        report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        report['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    upstream.save_checkpoint = observe
    upstream.init_logging()
    start = time.monotonic()
    try:
        assert torch.cuda.is_available()
        torch.cuda.reset_peak_memory_stats()
        upstream.train_loop(cfg)
        assert report['updates_completed'] == 3
        report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        if torch.cuda.is_available():
            report['gpu'] = torch.cuda.get_device_name(0)
            report['cuda_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            report['cuda_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
