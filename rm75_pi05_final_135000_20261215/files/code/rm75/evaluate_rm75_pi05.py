#!/usr/bin/env python3
"""Separate per-task held-out action prediction check; this is not a robot success-rate test."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--frames-per-task', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.frames_per_task < 1:
        parser.error('--frames-per-task must be positive')
    import numpy as np
    from rm75_openpi import DATASET_NAMES, RM75MultiDataset, register
    from openpi.training import config as configs
    from openpi.policies.policy_config import create_trained_policy
    import torch
    register()
    if not torch.cuda.is_available():
        raise RuntimeError('Checkpoint inference requires normal A800 GPU mode')
    torch.manual_seed(args.seed)
    config = configs.get_config('pi05_rm75_multitask')
    policy = create_trained_policy(config, args.checkpoint, pytorch_device='cuda')
    policy._model.eval()
    results = {}
    for task in DATASET_NAMES:
        dataset = RM75MultiDataset(config.data.data_root, config.data.manifest_path, 'validation',
                                  config.model.action_horizon, (task,))
        indices = np.unique(np.linspace(0, len(dataset) - 1, min(args.frames_per_task, len(dataset)), dtype=np.int64))
        joint_error, gripper_error, valid_steps = 0., 0., 0
        sampled = []
        for index in indices:
            sample = dataset[int(index)]
            target = np.asarray(sample.pop('action'))
            valid = ~np.asarray(sample.pop('action_is_pad'))
            with torch.inference_mode():
                prediction = policy.infer(sample)['actions']
            error = np.abs(prediction[valid] - target[valid])
            joint_error += float(error[:, :7].sum())
            gripper_error += float(error[:, 7].sum())
            valid_steps += int(valid.sum())
            sampled.append({'local_index': int(index), 'episode_index': int(sample['episode_index']),
                            'frame_index': int(sample['frame_index'])})
        results[task] = {'joint_mae_degrees': joint_error / (7 * valid_steps),
                         'gripper_mae_native_units': gripper_error / valid_steps,
                         'valid_predicted_steps': valid_steps, 'sampled_frames': sampled,
                         'task': dataset.manifest['datasets'][task]['task']}
        del dataset
    report = {'checkpoint': str(Path(args.checkpoint).resolve()), 'split': 'validation', 'seed': args.seed,
              'metric_scope': 'offline action prediction only; not physical task success',
              'padding_excluded': True, 'unused_action_channels_excluded': True, 'tasks': results}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
