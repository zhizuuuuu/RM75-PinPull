#!/usr/bin/env python3
"""Serve an explicitly selected RM75 checkpoint using the official OpenPI server."""
import argparse
import importlib.util
import logging
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Trained RM75 PyTorch checkpoint directory')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    checkpoint = args.checkpoint.resolve()
    for relative in ('model.safetensors', 'assets/rm75/norm_stats.json'):
        path = checkpoint / relative
        if not path.is_file():
            raise FileNotFoundError(f'Incomplete RM75 checkpoint: {path}')

    # Parse --help and validate paths before importing heavy runtime dependencies.
    from rm75_openpi import project_root, register
    import torch
    register()
    if not torch.cuda.is_available():
        raise RuntimeError('RM75 inference requires normal A800 GPU mode; no CUDA device is available')

    module_name = '_rm75_official_serve'
    spec = importlib.util.spec_from_file_location(module_name, project_root() / 'openpi/scripts/serve_policy.py')
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = upstream
    spec.loader.exec_module(upstream)
    # Construct the official dataclasses directly: no default policy branch or tyro subcommand ambiguity.
    server_args = upstream.Args(
        policy=upstream.Checkpoint(config='pi05_rm75_multitask', dir=str(checkpoint)),
        port=args.port,
    )
    logging.basicConfig(level=logging.INFO, force=True)
    upstream.main(server_args)


if __name__ == '__main__':
    main()
