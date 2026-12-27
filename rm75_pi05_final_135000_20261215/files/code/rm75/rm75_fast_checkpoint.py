#!/usr/bin/env python3
"""Latest-only storage for new fast runs; the frozen parent store stays intact."""
from __future__ import annotations

import json
import shutil

from rm75_checkpoint_store import CheckpointStore, MANIFEST, _sha256


class LatestCheckpointStore(CheckpointStore):
    """Keep the latest payload and historical scores, with atomic replacement.

    The original writer verifies and publishes the new directory before pruning.
    ``best_observed_*`` describes score history; it is never a retained-model
    pointer. Keeping ``best_step`` unset lets the original recovery/pruning code
    operate exclusively on the latest complete checkpoint.
    """

    def _read_index(self):
        index = super()._read_index()
        policy = index.get('retention_policy')
        if policy not in (None, 'latest_only'):
            raise RuntimeError('Checkpoint store uses a different retention policy')
        if index.get('best_step') is not None or index.get('best_score') is not None:
            raise RuntimeError('Refusing to convert an existing best/latest store')
        # Base __init__ creates an empty index before the first save. Existing
        # payloads without our policy must never be implicitly adopted/deleted.
        if policy is None and index.get('checkpoints'):
            raise RuntimeError('Refusing to adopt checkpoints without latest-only policy')
        return index

    def _adopt(self, index, step, manifest, final):
        score = float(manifest['score'])
        digest = _sha256(final / MANIFEST)
        index['checkpoints'][str(step)] = {
            'name': str(step), 'step': step, 'score': score,
            'payload_bytes': manifest['payload_bytes'],
            'manifest_sha256': digest, 'saved_at': manifest['saved_at'],
        }
        index['retention_policy'] = 'latest_only'
        index['latest_step'] = step
        index['best_step'] = None
        index['best_score'] = None
        if (index.get('best_observed_step') is None
                or score < index['best_observed_score']):
            index['best_observed_step'] = step
            index['best_observed_score'] = score
        history = index.setdefault('save_history', [])
        if not any(item['step'] == step for item in history):
            history.append({'step': step, 'score': score,
                            'saved_at': manifest['saved_at'],
                            'manifest_sha256': digest})
        if step == int(self.config.num_train_steps):
            index['final_step'] = step
        index['pending'] = None
        # Publish all pointers/policy/history in one transaction. Calling the
        # base _adopt first would temporarily commit an unwanted best pointer.
        self._write_index(index)

    def _accounting(self, one_bytes, index):
        managed = sum(record['payload_bytes'] for record in index['checkpoints'].values())
        free = shutil.disk_usage(self.root).free
        peak = int(one_bytes) * 2
        required = max(0, peak - managed) + self.reserve_bytes
        accounting = {'max_concurrent_copies': 2, 'estimated_checkpoint_bytes': int(one_bytes),
                      'peak_checkpoint_bytes': peak, 'owned_checkpoint_bytes': managed,
                      'reserve_bytes': self.reserve_bytes, 'free_bytes': free,
                      'additional_free_required_bytes': required,
                      'margin_bytes': free - required}
        if free < required:
            raise RuntimeError('Insufficient checkpoint storage (latest + new + reserve): '
                               + json.dumps(accounting, sort_keys=True))
        return accounting
