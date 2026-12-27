"""Reproduce front training from the immutable files for every submitted start."""
from __future__ import annotations
from pathlib import Path

from ..design import digest, require, keys, load_json
from . import front, session

SCHEMA = 'rm75-front-rounds-v3'
ROOT = Path(__file__).resolve().parents[2]


def _loc(folder):
    path = Path(folder).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _origin(path):
    from hashlib import sha256
    root = ROOT/path
    require(root.is_dir(), f'no start folder {path}')
    files = [p for p in root.iterdir() if p.name in ('start.json','front.json','review.json',
             'interrupted.json') or p.name.endswith(('-proposal.json','-receipt.json',
                                                     '-commands.npz','-input.npz','-feedback.npz'))]
    return digest({p.name:sha256(p.read_bytes()).hexdigest() for p in files})


def _advance(c, history, previous, paths, options):
    keys(options, ('algorithm','iterations','seed'))
    require(paths and all(isinstance(v, str) for v in paths), 'no input starts')
    src = [_origin(p) for p in paths]
    earlier = {v for h in history for v in h['paths']}
    require(not earlier.intersection(paths), 'trial directory already submitted')
    failed_batches = set()
    failed_ids = set()
    for h in history:
        if h['version'] is None:
            failed_batches.update(h['batches'])
            failed_ids.update(h['episodes'])
    ids, groups = set(), set()
    for path in paths:
        try:
            start = load_json(ROOT/path/'start.json')
        except (ValueError,OSError):
            continue
        if isinstance(start,dict):
            for k,s in [('episode_id',ids),('batch',groups)]:
                if isinstance(start.get(k), str):
                    s.add(start[k])
    require(not ids.intersection(failed_ids) and not groups.intersection(failed_batches),
            'reusing starts from an excluded batch')
    report = session.fit(c, [ROOT/p for p in paths], previous=previous, **options)
    for p,row in zip(paths,report['audit']):
        row['path']=p
    require(src == [_origin(p) for p in paths], 'evidence changed while fitting')
    snap = report['snapshot']
    entry = dict(paths=paths, inputs=src, options=options, episodes=sorted(ids), batches=sorted(groups),
                 version=snap and snap['version'], audit=report['audit'], added=report['new_steps'])
    out = dict(schema=SCHEMA, config=c, history=history+[entry], snapshot=snap)
    return dict(out, version=digest(out))


def replay(bundle):
    require(bundle['schema']==SCHEMA and bundle['version']==digest(
        {k:v for k,v in bundle.items() if k!='version'}), 'report modified')
    history, last = [], None
    require(bundle['history'], 'missing rounds')
    for h in bundle['history']:
        current = _advance(bundle['config'], history, last, h['paths'], h['options'])
        require(digest(h)==digest(current['history'][-1]), 'round replay mismatch')
        history = current['history']
        if current['snapshot'] is not None:
            last = current['snapshot']
    require(current['version']==bundle['version'], 'report did not replay')
    return last


def fit(c, folders, *, algorithm='masked-fqi', iterations=32, seed=75, previous=None):
    prior = replay(previous) if previous else None
    if previous:
        require(digest(previous['config'])==digest(c),'protocol changed')
    opts = dict(algorithm=algorithm, iterations=iterations, seed=seed)
    return _advance(c, previous['history'] if previous else [], prior,
                    [_loc(path) for path in folders], opts)


def export(bundle):
    snap = replay(bundle)
    require(bundle['snapshot'] and snap, 'no new verified data')
    return front.verify(snap)


def summary(bundle):
    last = bundle['history'][-1]
    snap = bundle['snapshot']
    return dict(synthetic=bundle['config']['synthetic'], rounds=len(bundle['history']),
                submitted=len(last['paths']), accepted=sum(e['count']>0 for e in last['audit']),
                added=last['added'], total_steps=len(snap['rows']) if snap else None,
                version=snap and snap['version'], motion_authorized=False)
