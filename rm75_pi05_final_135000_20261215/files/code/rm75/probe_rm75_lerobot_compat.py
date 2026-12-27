#!/usr/bin/env python3
"""Read an isolated RM75 sample with the installed LeRobot, without training."""
import gc
import json
import os
from pathlib import Path
import traceback

PROJECT = Path('/root/autodl-tmp/pi_real')
ROOT = PROJECT / 'outputs/data_compatibility_audit_20261128'
os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                  HF_HOME=str(PROJECT / '.cache/huggingface'),
                  HF_DATASETS_CACHE=str(ROOT / 'hf_datasets_cache'),
                  JAX_PLATFORMS='cpu')

import numpy as np
import torch
from datasets import load_dataset
from lerobot.common.datasets.lerobot_dataset import CODEBASE_VERSION, LeRobotDataset, LeRobotDatasetMetadata
from lerobot.common.datasets.utils import check_timestamps_sync, hf_transform_to_torch

report = {'lerobot_codebase_version': CODEBASE_VERSION, 'offline': True,
          'raw_source_modified': False, 'model_loaded': False, 'training_started': False,
          'metadata_and_parquet_probes': [], 'video_loader_probe': {}}
for name in ('pull_out_ld', 'pull_out_lu', 'pull_out_rd', 'pull_out_ru'):
    item = {'dataset': name}
    root = ROOT / 'input' / name
    try:
        meta = LeRobotDatasetMetadata(f'local/{name}', root=root)
        item['metadata_load'] = 'passed'
        item['total_episodes'] = meta.total_episodes
        item['tasks'] = meta.tasks
        raw = load_dataset('parquet', data_files=str(root / meta.get_data_file_path(0)), split='train')
        item['stored_features'] = str(raw.features)
        raw.set_transform(hf_transform_to_torch)
        sample = raw[0]
        item['loaded_state_dtype'] = str(sample['observation.state'].dtype)
        item['loaded_action_dtype'] = str(sample['action'].dtype)
        item['loaded_state_shape'] = list(sample['observation.state'].shape)
        item['loaded_action_shape'] = list(sample['action'].shape)
        check_timestamps_sync(torch.stack(raw['timestamp']).numpy(),
                              torch.stack(raw['episode_index']).numpy(),
                              {'from': np.array([0]), 'to': np.array([len(raw)])},
                              meta.fps, 1e-4)
        item['episode_0_timestamp_check'] = 'passed'
        del raw, sample, meta
    except Exception as exc:
        item['error'] = f'{type(exc).__name__}: {exc}'
        item['traceback'] = traceback.format_exc()
    report['metadata_and_parquet_probes'].append(item)
    gc.collect()
    print(json.dumps(item, ensure_ascii=False), flush=True)

try:
    dataset = LeRobotDataset('local/pull_out_ld', root=ROOT / 'input/pull_out_ld', episodes=[0],
                            delta_timestamps={'action': [i / 30 for i in range(50)]})
    result = report['video_loader_probe']
    result['backend'] = dataset.video_backend
    result['episode_frames'] = len(dataset)
    result['samples'] = []
    for index in [0, len(dataset) // 2, len(dataset) - 1]:
        sample = dataset[index]
        frames = {key: {'shape': list(sample[key].shape), 'dtype': str(sample[key].dtype),
                        'min': sample[key].min().item(), 'max': sample[key].max().item()}
                  for key in dataset.meta.video_keys}
        assert tuple(sample['action'].shape) == (50, 13)
        assert tuple(sample['observation.state'].shape) == (56,)
        assert all(tuple(sample[key].shape) == (3, 720, 1280) for key in dataset.meta.video_keys)
        result['samples'].append({'index': index, 'action_shape': list(sample['action'].shape),
                                  'state_shape': list(sample['observation.state'].shape),
                                  'action_dtype': str(sample['action'].dtype),
                                  'action_padding_count': sample['action_is_pad'].sum().item(),
                                  'images': frames})
        del sample
        gc.collect()
    result['status'] = 'passed'
except Exception as exc:
    report['video_loader_probe'].update(status='failed', error=f'{type(exc).__name__}: {exc}',
                                        traceback=traceback.format_exc())

report['status'] = ('passed' if all('error' not in x for x in report['metadata_and_parquet_probes'])
                    and report['video_loader_probe'].get('status') == 'passed' else 'failed')
(ROOT / 'cloud_loader_probe.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
