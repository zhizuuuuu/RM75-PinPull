"""Append-only decisions, independent of the continuous sensor recording."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from io import BytesIO
from pathlib import Path
from time import perf_counter as now

import numpy as np

from . import HERE
from shared.checkpoints import selected_checkpoint


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, indent=2)


class Journal:
    def __init__(self, backend, start, batch):
        self.folder = backend.folder
        self.files = self.folder / 'action'
        self.files.mkdir()
        self.stream = (self.folder/'decisions.jsonl').open('x', encoding='utf-8', buffering=1)
        self.count = self.frames = 0
        self.log("start", schema="rm75-assisted-first-grasp-1", start_s=start,
                 trial_id=self.folder.name, synthetic=backend.simulated,
                 motion_enabled=backend.motion, mode=backend.mode, reset_batch=batch,
                 task="pull_out_lu", orientation="正右", autonomous=False,
                 policy=None if backend.simulated else selected_checkpoint(135000).identity(),
                 execution=backend.settings['execution'],
                 geometry=getattr(backend, 'geometry', None),
                 source={f.name: sha(f) for f in HERE.glob('*.py') if not f.name.startswith('test')})

    def log(self, event, **fields):
        obj = dict(event=event, index=self.count, logged_s=now(), **fields)
        self.stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False)+'\n')
        self.count += 1

    def snapshot(self, kind, packet, **data):
        """Save the exact pre-resize arrays at decision boundaries, without lossy codecs."""
        self.frames += 1
        path = self.files/f'{self.frames:04d}-{kind}.npz'
        row = packet['row']
        fields = {k: packet[k] for k in ('hand', 'left', 'right', 'depth', 'scale')}
        with BytesIO() as stream:
            np.savez(stream, **fields, state56=row['state'], seq=row['seq'], feedback_s=row['time_s'],
                     image_s=[packet['times'][k] for k in ('hand','left','right')], **data)
            with stream.getbuffer() as raw:
                digest = hashlib.sha256(raw).hexdigest()
                with path.open('xb') as f:
                    f.write(raw)
        self.log('snapshot', role=kind, file=path.name, sha256=digest,
                 stamp=packet.get('depth_stamp'), feedback_seq=row['seq'],
                 force_valid=any(row['state'][13:19]), zero_force_valid=any(row['state'][26:32]))
        return path.name

    def finish(self, **fields):
        try:
            self.log('end', **fields)
        finally:
            self.stream.close()


OUTCOMES = ('夹住', '夹空', '不确定', '中止')


def label(folder: Path, outcome, *, synthetic):
    if outcome not in OUTCOMES:
        raise ValueError('请选择现场结果')
    write(folder/'outcome.json', dict(trial_id=folder.name, outcome=outcome,
          source='synthetic' if synthetic else 'operator_report',
          recorded_at=datetime.now().astimezone().isoformat(), autonomous=False,
          independent_verification=False, synthetic=synthetic))
