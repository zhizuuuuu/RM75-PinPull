"""Runtime registration for RM75 multi-task SFT; the OpenPI checkout is unchanged."""
import bisect
import dataclasses
import json
import os
from pathlib import Path

from rm75_contract import ACTION_HORIZON, CAMERA_MAP, DATASET_NAMES, RM75Inputs, RM75Outputs, STATE_INDICES, read_split_manifest


def project_root():
    return Path(os.environ.get('RM75_PROJECT_ROOT', '/root/autodl-tmp/pi_real')).resolve()


def prepare_environment():
    root = project_root()
    defaults = {
        'HF_HOME': root / '.cache/huggingface',
        'HF_DATASETS_CACHE': root / '.cache/huggingface/datasets',
        'HF_LEROBOT_HOME': root / '.cache/huggingface/lerobot',
        'OPENPI_DATA_HOME': root / '.cache/openpi',
        'XDG_CACHE_HOME': root / '.cache',
        'TMPDIR': root / 'tmp',
    }
    for key, value in defaults.items():
        os.environ.setdefault(key, str(value))
    # Dataset files are explicitly local; fail locally if anything is missing.
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('HF_DATASETS_OFFLINE', '1')


prepare_environment()

import numpy as np
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from openpi.models import pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data
from openpi.training import optimizer as _optimizer
from openpi.training import weight_loaders
from openpi import transforms


class SelectedEpisodesLeRobotDataset(LeRobotDataset):
    """Fix pinned v2.1 delta lookup for noncontiguous episode subsets.

    Upstream stores compact selected-episode boundaries but looks them up using original
    episode IDs. Only the boundary lookup is remapped; video paths keep their original IDs.
    """
    def __init__(self, *args, episodes, **kwargs):
        if episodes != sorted(set(episodes)):
            raise ValueError('Selected episodes must be sorted and unique')
        self._original_to_selected = {episode: ordinal for ordinal, episode in enumerate(episodes)}
        super().__init__(*args, episodes=episodes, **kwargs)

    def _get_query_indices(self, idx, ep_idx):
        return super()._get_query_indices(idx, self._original_to_selected[int(ep_idx)])


class RM75MultiDataset:
    """Concatenate selected episodes while resolving task_index separately in each source."""
    def __init__(self, data_root, manifest_path, split, action_horizon=ACTION_HORIZON, task_names=DATASET_NAMES):
        if split not in ('train', 'validation'):
            raise ValueError('Expected train or validation split')
        if not task_names or len(set(task_names)) != len(task_names) or set(task_names) - set(DATASET_NAMES):
            raise ValueError('Invalid RM75 task selection')
        manifest = read_split_manifest(manifest_path)
        self.datasets, self.names, self.ends = [], [], []
        self.manifest, self.split = manifest, split
        self.action_horizon = action_horizon
        total = 0
        for name in task_names:
            entry = manifest['datasets'][name]
            episodes = sorted(entry[split])
            root = Path(data_root) / name
            info = json.loads((root / 'meta/info.json').read_text())
            if info['codebase_version'] != 'v2.1' or info['fps'] != 30:
                raise ValueError(f'Unexpected dataset format/fps: {name}')
            dataset = SelectedEpisodesLeRobotDataset(
                f'local/{name}', root=root, episodes=episodes,
                delta_timestamps={'action': [step / info['fps'] for step in range(action_horizon)]},
            )
            if set(dataset.meta.tasks.values()) != {entry['task']}:
                raise ValueError(f'Task text differs from the frozen split manifest: {name}')
            self.datasets.append(dataset)
            self.names.append(name)
            total += len(dataset)
            self.ends.append(total)

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        index = int(index)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        source = bisect.bisect_right(self.ends, index)
        return source, index - (self.ends[source - 1] if source else 0)

    def __getitem__(self, index):
        source, local_index = self.locate(index)
        data = self.datasets[source][local_index]
        expected = self.manifest['datasets'][self.names[source]]['task']
        if data['task'] != expected:
            raise ValueError('Task label does not match its source dataset')
        return {**data, 'prompt': expected}


@dataclasses.dataclass(frozen=True)
class RM75DataConfig(_config.DataConfig):
    data_root: str = ''
    manifest_path: str = ''
    split: str = 'train'
    task_names: tuple[str, ...] = DATASET_NAMES


@dataclasses.dataclass(frozen=True)
class RM75DataConfigFactory(_config.DataConfigFactory):
    repo_id: str = 'local/rm75_multitask'
    data_root: str = ''
    manifest_path: str = ''
    split: str = 'train'
    task_names: tuple[str, ...] = DATASET_NAMES

    def create(self, assets_dirs, model_config):
        if (not isinstance(model_config, pi0_config.Pi0Config) or not model_config.pi05
                or model_config.action_dim != 32 or model_config.action_horizon != 50):
            raise ValueError('This RM75 configuration and its normalization require pi05 action_dim=32, action_horizon=50')
        base = self.create_base_config(assets_dirs, model_config)
        values = {field.name: getattr(base, field.name) for field in dataclasses.fields(_config.DataConfig)}
        values.update(data_root=self.data_root, manifest_path=self.manifest_path, split=self.split,
                      task_names=self.task_names, action_sequence_keys=('action',), prompt_from_task=False,
                      data_transforms=transforms.Group(inputs=[RM75Inputs()], outputs=[RM75Outputs()]),
                      model_transforms=_config.ModelTransformFactory()(model_config))
        return RM75DataConfig(**values)


_ORIGINAL_CREATE = _data.create_torch_dataset


def _create_dataset(data_config, action_horizon, model_config):
    if isinstance(data_config, RM75DataConfig):
        return RM75MultiDataset(data_config.data_root, data_config.manifest_path, data_config.split,
                                action_horizon, data_config.task_names)
    return _ORIGINAL_CREATE(data_config, action_horizon, model_config)


def register():
    root = project_root()
    data = RM75DataConfigFactory(
        data_root=os.environ.get('RM75_DATA_ROOT', str(root / 'data/rm75_lerobot')),
        manifest_path=os.environ.get('RM75_SPLIT_MANIFEST', str(root / 'configs/rm75_pi05/split_manifest.json')),
        assets=_config.AssetsConfig(assets_dir=str(root / 'assets/pi05_rm75_multitask'), asset_id='rm75'),
    )
    common = dict(
        project_name='rm75_pi05', model=pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=50, max_token_len=200),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(root / 'models/pi05_base/params')),
        pytorch_weight_path=os.environ.get('RM75_PYTORCH_WEIGHTS', str(root / 'models/pi05_base_pytorch')),
        pytorch_training_precision='bfloat16', data=data,
        assets_base_dir=str(root / 'assets'), checkpoint_base_dir=str(root / 'checkpoints'),
        batch_size=32, num_workers=0, seed=42, ema_decay=None, wandb_enabled=False,
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        policy_metadata={'robot': 'RM75', 'action_units': 'joint degrees; end-effector position unitless',
                         'state_indices': list(STATE_INDICES), 'camera_map': CAMERA_MAP,
                         'model_third_camera_is_external': True,
                         'joint_action_representation': 'delta from current state; first 7 only',
                         'robot_action_dim': 13, 'reserved_output_indices': list(range(8, 13)),
                         'fps': 30, 'action_horizon': 50},
    )
    configs = [
        _config.TrainConfig(name='pi05_rm75_multitask', num_train_steps=30_000, save_interval=2_000,
                            keep_period=None, log_interval=50,
                            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5,
                                                                       decay_steps=30_000, decay_lr=2.5e-6), **common),
        _config.TrainConfig(name='pi05_rm75_pilot', num_train_steps=20, save_interval=20,
                            keep_period=None, log_interval=1,
                            lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=5, peak_lr=2.5e-5,
                                                                       decay_steps=20, decay_lr=2.5e-6), **{**common, 'batch_size': 1}),
    ]
    for config in configs:
        previous = _config._CONFIGS_DICT.get(config.name)
        if previous is not None and not isinstance(previous.data, RM75DataConfigFactory):
            raise ValueError(f'An unrelated config already owns {config.name}')
        _config._CONFIGS_DICT[config.name] = config
    _data.create_torch_dataset = _create_dataset
    return configs


def validation_config(config, task_names=DATASET_NAMES):
    return dataclasses.replace(config, data=dataclasses.replace(config.data, split='validation', task_names=tuple(task_names)))


def configuration_summary(config):
    return {
        'name': config.name, 'project_root': str(project_root()),
        'data_root': config.data.data_root, 'split_manifest': config.data.manifest_path,
        'split': config.data.split, 'tasks': list(config.data.task_names),
        'state_indices': list(STATE_INDICES), 'state_dim_before_model_padding': 29,
        'robot_action_dim': 13, 'model_action_dim': 32, 'action_horizon': 50,
        'action_representation': 'first 7 joints are deltas relative to current state; gripper remains absolute',
        'camera_map': CAMERA_MAP, 'max_token_len': config.model.max_token_len,
        'norm_stats_path': str(Path(config.data.assets.assets_dir) / 'rm75/norm_stats.json'),
        'pytorch_weight_path': config.pytorch_weight_path,
        'precision': config.pytorch_training_precision, 'batch_size': config.batch_size,
        'num_workers': config.num_workers, 'steps': config.num_train_steps,
        'save_interval': config.save_interval, 'seed': config.seed,
        'lr_schedule': dataclasses.asdict(config.lr_schedule),
        'validation': 'train_rm75_managed.py: baseline and every 2000 steps, 414 fixed samples; latest/best retention',
        'gpu_validation_receipt': str(project_root() / 'outputs/rm75_gpu_acceptance_20261128/acceptance_summary.json'),
    }
