"""Offline short-segment training with linked native evidence. No device startup.

Use PYTHONPATH=.:../pi05_deploy. For each start the supplied parent directory
contains front/ (Session) and inputs/ (FieldInput). A missing review or an
interrupted start is still submitted for the original exclusion accounting.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

from ..design import canonical, digest, load_json, require
from . import rounds, session
from .field_owner import verify_run

SCHEMA = 'rm75-local-fit-1'


def _files(root):
    files = {}
    for folder in ('front', 'inputs'):
        for p in (root/folder).iterdir():
            if p.is_file():
                files[str(p.relative_to(root))] = sha256(p.read_bytes()).hexdigest()
    return digest(files)


def _check(root, c):
    """Link sensor sidecars to Session, never substitute a proposal for a call."""
    path = root/'front'
    start = load_json(path/'start.json')
    require(start['synthetic'] is c['synthetic'] and start['config_hash']==digest(c),
            'mixed sources or protocol')
    if not c['synthetic']:
        require('sim' not in root.resolve().parts, 'simulation cannot be field data')
    before = _files(root)
    if (path/'front.json').exists() and not (path/'interrupted.json').exists():
        verify_run(path, root/'inputs', c)
        require(not (path/'shutdown.json').exists() and
                not any(path.glob('*-interrupted-native.json')), 'shutdown on completed run')
    require(before==_files(root), 'input evidence changed during verification')
    return before


def replay(record):
    require(record['schema']==SCHEMA and record['version']==digest(
        {k:v for k,v in record.items() if k!='version'}), 'changed field fit')
    b = record['rounds']
    require(len(record['evidence'])==len(b['history']), 'missing native audit')
    for expected, step in zip(record['evidence'], b['history']):
        paths = [rounds.ROOT/p for p in step['paths']]
        require(all(p.name=='front' for p in paths) and
                expected==[_check(p.parent,b['config']) for p in paths], 'native evidence changed')
    return rounds.replay(b)


def fit(c, roots, *, previous=None):
    old = None
    history = []
    if previous is not None:
        replay(previous)
        old, history = previous['rounds'], previous['evidence']
    paths = [Path(p).resolve() for p in roots]
    require(paths and len(set(paths))==len(paths), 'duplicate or missing start')
    stamps = [_check(p,c) for p in paths]
    bundle = rounds.fit(c, [p/'front' for p in paths], previous=old)
    require(stamps == [_files(p) for p in paths], 'inputs changed during training')
    record = dict(schema=SCHEMA, rounds=bundle, evidence=history+[stamps])
    return dict(record,version=digest(record))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='operation', required=True)
    train = command.add_parser('fit')
    train.add_argument('--config',required=True,type=Path)
    train.add_argument('--previous',type=Path)
    train.add_argument('--out',required=True,type=Path)
    train.add_argument('roots',type=Path,nargs='+')
    command.add_parser('replay').add_argument('bundle',type=Path)
    opts = parser.parse_args()
    if opts.operation=='fit':
        c = load_json(opts.config)
        require(not (opts.out.exists() or (c['synthetic'] and 'bench' in opts.out.resolve().parts)),
                'invalid output path')
        for root in opts.roots:
            require(not any(opts.out.resolve().is_relative_to((root/part).resolve())
                            for part in ('front','inputs')), 'do not write into the original evidence')
        record = fit(c,opts.roots,previous=load_json(opts.previous) if opts.previous else None)
        replay(record)
        session.save(opts.out, record)
    else:
        record = load_json(opts.bundle)
        replay(record)
    print(canonical(rounds.summary(record['rounds'])))


if __name__=='__main__':
    main()
