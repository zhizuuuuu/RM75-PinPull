#!/usr/bin/env python3
"""Validate robot transforms and dataset boundaries without loading model weights."""
import argparse
import dataclasses
import gc
import json
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-root', type=Path, help='Optional isolated pull_out_ld episode-0 copy for early validation')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import torch
    from rm75_contract import RM75Inputs, RM75Outputs
    from rm75_openpi import DATASET_NAMES, RM75MultiDataset, SelectedEpisodesLeRobotDataset, register, validation_config
    from openpi.training import config as configs
    from openpi import transforms
    register()
    config = configs.get_config('pi05_rm75_multitask')
    data_config = config.data.create(config.assets_dirs, config.model)
    assert data_config.norm_stats is not None
    assert data_config.norm_stats['state'].mean.shape == (29,)
    assert data_config.norm_stats['actions'].mean.shape == (13,)

    # Exercise the installed v2.1 implementation with sparse original IDs, independently of real files.
    sparse = SelectedEpisodesLeRobotDataset.__new__(SelectedEpisodesLeRobotDataset)
    sparse._original_to_selected = {2: 0, 7: 1}
    sparse.episode_data_index = {'from': torch.tensor([0, 3]), 'to': torch.tensor([3, 5])}
    sparse.delta_indices = {'action': list(range(50))}
    indices, padding = sparse._get_query_indices(2, 2)
    assert indices['action'] == [2] * 50 and int(padding['action_is_pad'].sum()) == 49
    indices, padding = sparse._get_query_indices(3, 7)
    assert indices['action'] == [3] + [4] * 49 and int(padding['action_is_pad'].sum()) == 48

    normalize = transforms.Normalize(data_config.norm_stats, use_quantiles=True)
    unnormalize = transforms.Unnormalize(data_config.norm_stats, use_quantiles=True)
    model_transforms = transforms.compose(data_config.model_transforms.inputs)
    report = {'status': 'running', 'model_loaded': False, 'training_started': False,
              'source_data_modified': False, 'sparse_episode_boundary_test': 'passed',
              'mode': 'isolated_episode_0' if args.sample_root else 'full_split_datasets', 'samples': []}
    for split in (('train',) if args.sample_root else ('train', 'validation')):
        if args.sample_root:
            source = SelectedEpisodesLeRobotDataset('local/pull_out_ld', root=args.sample_root, episodes=[0],
                                                    delta_timestamps={'action': [i / 30 for i in range(50)]})
            sources = [('pull_out_ld', source)]
            parent = None
        else:
            current = config if split == 'train' else validation_config(config)
            parent = RM75MultiDataset(current.data.data_root, current.data.manifest_path, split)
            sources = list(zip(parent.names, parent.datasets))
        for source_number, (name, source) in enumerate(sources):
            starts = source.episode_data_index['from'].tolist()
            ends = source.episode_data_index['to'].tolist()
            positions = sorted({starts[0], ends[0] - 1, starts[-1], ends[-1] - 1})
            for position in positions:
                if parent is None:
                    raw = source[position]
                    raw['prompt'] = raw['task']
                else:
                    offset = parent.ends[source_number - 1] if source_number else 0
                    raw = parent[offset + position]
                    assert raw['prompt'] == raw['task'] == parent.manifest['datasets'][name]['task']
                episode = int(raw['episode_index'])
                ordinal = source._original_to_selected[episode]
                expected_indices = np.clip(np.arange(position, position + 50), starts[ordinal], ends[ordinal] - 1)
                expected = np.stack([np.asarray(x) for x in source.hf_dataset.select(expected_indices.tolist())['action']])
                np.testing.assert_array_equal(np.asarray(raw['action']), expected)
                expected_mask = np.arange(position, position + 50) >= ends[ordinal]
                np.testing.assert_array_equal(np.asarray(raw['action_is_pad']), expected_mask)
                encoded = RM75Inputs()(raw)
                restored = RM75Outputs()({'actions': encoded['actions'], 'state': encoded['state']})['actions']
                np.testing.assert_allclose(restored, np.asarray(raw['action']), atol=2e-5)
                transformed = model_transforms(normalize(encoded))
                assert transformed['state'].shape == (32,) and transformed['actions'].shape == (50, 32)
                assert all(image.shape == (224, 224, 3) and image.dtype == np.uint8
                           for image in transformed['image'].values())
                token_count = int(transformed['tokenized_prompt_mask'].sum())
                assert token_count < config.model.max_token_len, 'Potential language/state token truncation'
                decoded = RM75Outputs()(unnormalize({'actions': transformed['actions'], 'state': transformed['state']}))['actions']
                np.testing.assert_allclose(decoded, np.asarray(raw['action']), atol=2e-4)
                report['samples'].append({'split': split, 'task_source': name, 'task': raw['task'],
                                          'episode_index': episode, 'frame_index': int(raw['frame_index']),
                                          'padding_steps': int(expected_mask.sum()), 'tokens': token_count,
                                          'state_shape': [32], 'action_shape': [50, 32],
                                          'image_shape_per_camera': [224, 224, 3]})
                del raw, encoded, restored, transformed, decoded
            del source
            gc.collect()
        del sources, parent
        gc.collect()

    # Check checkpoint final-step semantics and actual save/load on a tiny CPU model only.
    from train_rm75_pi05 import save_checkpoint
    import safetensors.torch
    with tempfile.TemporaryDirectory(prefix='rm75_checkpoint_test_') as temporary:
        tiny = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(tiny.parameters())
        tiny(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        test_config = dataclasses.replace(config, checkpoint_base_dir=temporary, exp_name='fixture',
                                           num_train_steps=3, save_interval=2)
        for step in (1, 2, 3):
            save_checkpoint(tiny, optimizer, step, test_config, True, data_config)
        assert sorted(p.name for p in test_config.checkpoint_dir.iterdir()) == ['2', '3']
        metadata = torch.load(test_config.checkpoint_dir / '3/metadata.pt', weights_only=False)
        assert metadata['global_step'] == 3
        reloaded = torch.nn.Linear(2, 1)
        safetensors.torch.load_model(reloaded, test_config.checkpoint_dir / '3/model.safetensors')
        for first, second in zip(tiny.parameters(), reloaded.parameters(), strict=True):
            torch.testing.assert_close(first, second)
        optimizer_state = torch.load(test_config.checkpoint_dir / '3/optimizer.pt', weights_only=False)
        assert len(optimizer_state['state']) == 2
        assert (test_config.checkpoint_dir / '3/assets/rm75/norm_stats.json').is_file()
    report['tiny_cpu_checkpoint_save_load_test'] = 'passed'
    report['status'] = 'passed'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
