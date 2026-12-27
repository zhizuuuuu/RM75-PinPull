"""Parallel RM75 batches with a committed sample cursor across batch-size changes.

The sampler may run ahead to prefetch, but only batches returned to the trainer
advance ``state()``. Save that state only after the corresponding optimizer
update succeeds. The fixed OpenPI dataset transforms used here are deterministic;
training-time augmentation and flow noise remain in the main model process.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import random


CURSOR_METHOD = 'torch.randperm(seed + epoch); committed sample cursor; cross-epoch batches'
OLD_CURSOR_METHOD = 'torch.randperm(seed + epoch), skip completed batch indices'


def _positive_integer(value, label, *, allow_zero=False):
    minimum = 0 if allow_zero else 1
    if type(value) is not int or value < minimum:
        raise ValueError(f'{label} must be an integer >= {minimum}')
    return value


def _worker_init(worker_id):
    """Keep video decoding workers on CPU and avoid per-worker thread pools."""
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    import numpy as np
    import torch
    import rm75_openpi

    torch.set_num_threads(1)
    # Dataset classes are restored by spawn; register the local adapter as well
    # so any lazy loader initialization sees the same custom dataset factory.
    rm75_openpi.register()
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class _TensorCollate:
    official_collate: object

    def __call__(self, items):
        import jax
        import torch
        from openpi.models.model import Observation

        batch = jax.tree.map(torch.as_tensor, self.official_collate(items))
        # This is the exact official conversion, performed before DataLoader's
        # pin-memory thread. Repeating from_dict in the main process then does
        # not allocate new unpinned float images: they are already float/CHW.
        Observation.from_dict(batch)
        return batch


@dataclass(frozen=True)
class _SampleBatches:
    dataset_size: int
    sample_limit: int
    seed: int
    epoch: int
    offset: int
    batch_size: int

    def __iter__(self):
        import torch

        epoch, offset = self.epoch, self.offset
        permutation = None
        while True:
            batch = []
            while len(batch) < self.batch_size:
                if permutation is None:
                    generator = torch.Generator().manual_seed(self.seed + epoch)
                    permutation = torch.randperm(self.dataset_size, generator=generator).tolist()
                count = min(self.batch_size - len(batch), self.sample_limit - offset)
                batch.extend(permutation[offset:offset + count])
                offset += count
                if offset == self.sample_limit:
                    epoch, offset, permutation = epoch + 1, 0, None
            yield batch


class FastBatches:
    """Consume the old sample stream with a larger batch and CPU prefetch.

    Construct the official loader with ``num_workers=0`` and do not iterate it.
    This class reuses its already transformed dataset and exact collate routine,
    then owns the sole active DataLoader and its worker processes.
    """

    def __init__(self, official_loader, seed, saved_cursor, source_batch_size=32,
                 batch_size=64, workers=4, prefetch_factor=2):
        import torch

        original = official_loader._data_loader.torch_loader
        if original.num_workers != 0 or not original.drop_last:
            raise ValueError('Create the official loader with num_workers=0 and drop_last=True')
        self.seed = _positive_integer(seed, 'seed', allow_zero=True)
        self.source_batch_size = _positive_integer(source_batch_size, 'source_batch_size')
        self.batch_size = _positive_integer(batch_size, 'batch_size')
        workers = _positive_integer(workers, 'workers')
        prefetch_factor = _positive_integer(prefetch_factor, 'prefetch_factor')
        self.dataset_size = len(original.dataset)
        self.sample_limit = self.dataset_size // self.source_batch_size * self.source_batch_size
        if self.sample_limit == 0:
            raise ValueError('Dataset is smaller than the source batch size')
        self.completed_step = _positive_integer(saved_cursor['completed_step'], 'completed_step', allow_zero=True)
        if saved_cursor.get('seed') != self.seed:
            raise ValueError('Saved shuffle seed differs from the current seed')
        self.epoch = _positive_integer(saved_cursor['next_epoch'], 'next_epoch', allow_zero=True)
        if saved_cursor.get('version') == 2:
            expected = {'dataset_size': self.dataset_size, 'sample_limit_per_epoch': self.sample_limit,
                        'source_batch_size': self.source_batch_size, 'batch_size': self.batch_size,
                        'method': CURSOR_METHOD}
            for name, value in expected.items():
                if saved_cursor.get(name) != value:
                    raise ValueError(f'Saved sample cursor differs at {name}')
            self.offset = _positive_integer(saved_cursor['next_sample_in_epoch'], 'next_sample_in_epoch', allow_zero=True)
        else:
            batches_per_epoch = self.sample_limit // self.source_batch_size
            expected_epoch, expected_batch = divmod(self.completed_step, batches_per_epoch)
            if (saved_cursor.get('method') != OLD_CURSOR_METHOD
                    or saved_cursor.get('batches_per_epoch') != batches_per_epoch
                    or self.epoch != expected_epoch
                    or saved_cursor.get('next_batch_in_epoch') != expected_batch):
                raise ValueError('Parent batch cursor no longer matches this dataset')
            self.offset = expected_batch * self.source_batch_size
        if self.offset >= self.sample_limit:
            raise ValueError('Sample cursor is outside its epoch')

        # A dedicated generator prevents worker seeding from consuming the model
        # RNG restored from the checkpoint. Epoch permutations also use their
        # own generators and retain the original randperm(seed + epoch) order.
        generator = torch.Generator().manual_seed(self.seed + self.epoch + self.offset)
        sampler = _SampleBatches(self.dataset_size, self.sample_limit, self.seed,
                                self.epoch, self.offset, self.batch_size)
        self.loader = torch.utils.data.DataLoader(
            original.dataset, batch_sampler=sampler, num_workers=workers,
            multiprocessing_context='spawn', persistent_workers=True,
            prefetch_factor=prefetch_factor, pin_memory=True,
            collate_fn=_TensorCollate(original.collate_fn), worker_init_fn=_worker_init,
            generator=generator,
        )
        self.iterator = None
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if self.closed:
            raise RuntimeError('The parallel data loader is closed')
        if self.iterator is None:
            # These CPU-only settings must be inherited before spawn imports
            # the model/data modules, rather than set after JAX initializes.
            names = ('JAX_PLATFORMS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
            previous = {name: os.environ.get(name) for name in names}
            try:
                os.environ.update({name: 'cpu' if name == 'JAX_PLATFORMS' else '1' for name in names})
                self.iterator = iter(self.loader)
            finally:
                for name, value in previous.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        from openpi.models.model import Observation

        batch = next(self.iterator)
        observation = Observation.from_dict(batch)
        if batch['actions'].shape[0] != self.batch_size:
            raise ValueError('Parallel data loader returned an incomplete batch')
        epochs, self.offset = divmod(self.offset + self.batch_size, self.sample_limit)
        self.epoch += epochs
        self.completed_step += 1
        return observation, batch['actions']

    def state(self):
        return {'version': 2, 'completed_step': self.completed_step,
                'next_epoch': self.epoch, 'next_sample_in_epoch': self.offset,
                'dataset_size': self.dataset_size, 'sample_limit_per_epoch': self.sample_limit,
                'source_batch_size': self.source_batch_size, 'batch_size': self.batch_size,
                'seed': self.seed, 'method': CURSOR_METHOD}

    def shutdown(self):
        if self.closed:
            return
        self.closed = True
        iterator, self.iterator = self.iterator, None
        if iterator is not None:
            # PyTorch exposes no public explicit close for persistent workers.
            # Closing here prevents prefetched video reads surviving training.
            iterator._shutdown_workers()
        self.loader._iterator = None
