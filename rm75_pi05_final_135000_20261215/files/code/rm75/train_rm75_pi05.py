#!/usr/bin/env python3
"""Launch the registered RM75 recipe with the official PyTorch training loop."""
import argparse
import dataclasses
import importlib.util
import json
import logging
from pathlib import Path
import shutil
import time


def load_upstream(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_checkpoint(model, optimizer, global_step, config, is_main, data_config):
    """Save actual completed steps, including the final step (fixes upstream off-by-one)."""
    if not is_main or global_step <= 0 or (global_step % config.save_interval != 0 and global_step != config.num_train_steps):
        return
    import safetensors.torch
    import torch
    from openpi.shared import normalize
    final = config.checkpoint_dir / str(global_step)
    temporary = config.checkpoint_dir / f'tmp_{global_step}'
    if final.exists() or temporary.exists():
        raise FileExistsError(f'Checkpoint destination already exists: {final} or {temporary}')
    target = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
    seen = set()
    def tensor_bytes(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            identity = (str(value.device), storage.data_ptr(), storage.nbytes())
            if identity in seen:
                return 0
            seen.add(identity)
            return storage.nbytes()
        if isinstance(value, dict):
            return sum(tensor_bytes(item) for item in value.values())
        if isinstance(value, (list, tuple)):
            return sum(tensor_bytes(item) for item in value)
        return 0
    payload_bytes = tensor_bytes(target.state_dict()) + tensor_bytes(optimizer.state_dict())
    existing_parent = config.checkpoint_dir
    while not existing_parent.exists():
        existing_parent = existing_parent.parent
    required = int(payload_bytes * 1.05) + 8 * 1024**3
    if shutil.disk_usage(existing_parent).free < required:
        raise RuntimeError(f'Checkpoint needs about {required / 1024**3:.1f} GiB including reserve; insufficient free space')
    temporary.mkdir(parents=True)
    safetensors.torch.save_model(target, temporary / 'model.safetensors')
    torch.save(optimizer.state_dict(), temporary / 'optimizer.pt')
    torch.save({'global_step': global_step, 'config': dataclasses.asdict(config), 'timestamp': time.time()},
               temporary / 'metadata.pt')
    if data_config.norm_stats is not None and data_config.asset_id is not None:
        normalize.save(temporary / 'assets' / data_config.asset_id, data_config.norm_stats)
    temporary.rename(final)
    logging.info('Saved checkpoint at completed step %s -> %s', global_step, final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', choices=['pi05_rm75_multitask', 'pi05_rm75_pilot'], default='pi05_rm75_multitask')
    parser.add_argument('--exp-name', default=None)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--num-train-steps', type=int)
    parser.add_argument('--save-interval', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--describe', action='store_true', help='Print resolved configuration without loading weights or training')
    args = parser.parse_args()
    from rm75_openpi import configuration_summary, project_root, register
    from openpi.training import config as configs
    register()
    changes = {key: getattr(args, key) for key in ('batch_size', 'num_train_steps', 'save_interval', 'num_workers')
               if getattr(args, key) is not None}
    for key, value in changes.items():
        if value < (0 if key == 'num_workers' else 1):
            parser.error(f'{key} has an invalid value')
    config = dataclasses.replace(configs.get_config(args.config), **changes)
    if args.exp_name:
        if Path(args.exp_name).name != args.exp_name or args.exp_name in ('.', '..'):
            parser.error('--exp-name must be a single directory name')
        config = dataclasses.replace(config, exp_name=args.exp_name, resume=args.resume)
    if args.describe:
        print(json.dumps(configuration_summary(config), indent=2))
        return
    if not args.exp_name:
        parser.error('--exp-name is required for training')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Training requires the A800 GPU mode; current CUDA device is unavailable')
    weights = Path(config.pytorch_weight_path) / 'model.safetensors'
    norm_path = Path(configuration_summary(config)['norm_stats_path'])
    for path in (weights, norm_path, Path(config.data.manifest_path)):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not config.resume and config.checkpoint_dir.exists() and any(config.checkpoint_dir.iterdir()):
        raise FileExistsError('Use a new experiment name, or explicitly --resume the existing run')
    if config.resume and not config.checkpoint_dir.is_dir():
        raise FileNotFoundError(config.checkpoint_dir)
    latest = max((int(p.name) for p in config.checkpoint_dir.iterdir() if p.is_dir() and p.name.isdigit()), default=0) if config.checkpoint_dir.is_dir() else 0
    future = set(range(config.save_interval, config.num_train_steps + 1, config.save_interval)) | {config.num_train_steps}
    remaining_saves = sum(step > latest for step in future)
    # Model + two Adam moments, with a margin. No automatic deletion of model/checkpoint files.
    estimated_bytes = int(remaining_saves * weights.stat().st_size * 3.3 + 8 * 1024**3)
    free = shutil.disk_usage(project_root()).free
    if free < estimated_bytes:
        raise RuntimeError(f'Checkpoint storage estimate {estimated_bytes / 1024**3:.1f} GiB exceeds free {free / 1024**3:.1f} GiB; increase save interval or free space')
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (config.checkpoint_dir / 'rm75_recipe.json').write_text(json.dumps(configuration_summary(config), indent=2) + '\n')
    upstream = load_upstream('rm75_upstream_train', project_root() / 'openpi/scripts/train_pytorch.py')
    upstream.save_checkpoint = save_checkpoint
    upstream.init_logging()
    upstream.train_loop(config)


if __name__ == '__main__':
    main()
