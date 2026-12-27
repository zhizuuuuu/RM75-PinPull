"""Offline, version-bound contact training from archived first-closure transactions.

The control process records a protocol_id before collection. Real trials must
also pass the field intake. This module does not dispatch or grant releases.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import BadZipFile

from ..design import digest, keys, load_json, name, require
from ..mbrl import rounds
from ..rl_bridge import intake, journal, runtime, training


SCHEMA = "pinexp-v3-contact-1"
ROOT = Path(__file__).resolve().parents[2]
BAD = (ValueError, KeyError, TypeError, OSError, IndexError, AttributeError,
       BadZipFile, EOFError, OverflowError)


def protocol_id(front_version: str, protocol: str) -> str:
    """Use this identifier in config and release *before* collecting a journal."""
    require(re.fullmatch('[0-9a-f]{64}', name(front_version, 'front version')),
            'expected a frozen front version digest')
    return digest(dict(schema=SCHEMA, front_version=front_version, protocol=name(protocol, 'protocol')))


def _binding(config, front_version, protocol):
    rounds.validate_config(config)
    require(config['versions']['protocol'] == protocol_id(front_version, protocol),
            'front or protocol does not match the locked contact config')


def _path(p):
    path = Path(p).resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def _ingest(folder, config, parent):
    """Failures reserve any known identity but never create a transition."""
    info = dict(path=_path(folder), files={}, reasons=[])
    identity = {}
    try:
        require(folder.is_dir(), 'missing trial folder')
        if config['synthetic']:
            sources = {f: folder/f for f in ('bridge.jsonl', 'annotation.json', 'snapshot.json')
                       if (folder/f).is_file()}
            info['files'] = {f: sha256(p.read_bytes()).hexdigest() for f, p in sources.items()}
            require('bridge.jsonl' in sources, 'missing bridge.jsonl')
            with sources['bridge.jsonl'].open(encoding='utf8') as f:
                start = json.loads(f.readline())
            require(start['event'] == 'start', 'missing start event')
            identity = start['payload']
        else:
            field = intake.inspect_trial(folder)
            identity = field
            info['files'] = field['files']
            info['field_state'] = field['state']
            if not field['record_passed']:
                info['reasons'].extend(field['gaps'])
                raise ValueError('field_intake_failed')
            require(field['handoff_verified'] and field['journal_verified']
                    and field['dispatch_verified'] and not field['ambiguous'],
                    'incomplete field evidence')
            sources = {Path(p).name: folder/p for p in field['files']
                       if Path(p).name in ('bridge.jsonl', 'annotation.json', 'snapshot.json')}
        require(identity['split'] == 'train' and identity['batch'] in config['training_batches'],
                'unregistered_or_held_out_batch')
        if 'snapshot.json' in sources:
            require(parent is not None and digest(load_json(sources['snapshot.json'])) == digest(parent),
                    'wrong archived parent snapshot')
        require('annotation.json' in sources, 'missing annotation.json')
        record = journal.reviewed(sources['bridge.jsonl'], load_json(sources['annotation.json']),
                                  snapshot=parent)
        require(record['synthetic'] is config['synthetic'], 'source_mismatch')
        require(record['episode_id'] == identity['episode_id'] and record['batch'] == identity['batch']
                and record['split'] == identity['split'], 'trial identity mismatch')
        require(digest(record['trace']['config']) == digest(config), 'experiment_config_changed')
        ref = record['decision']['signals']['hand']['ref']
        filename, expected = ref.split('#sha256=', 1)
        archive = sources['bridge.jsonl'].parent/filename
        info['files'][str(archive.relative_to(folder))] = expected.split('/')[0]
        require(all(sha256((folder/p).read_bytes()).hexdigest() == checksum
                    for p, checksum in info['files'].items()), 'trial files changed during intake')
        return info, record
    except BAD as exc:
        info['reasons'].append(str(exc) or type(exc).__name__)
        # Only the identity is used by training.update's duplicate/split guards.
        if not isinstance(identity, dict):
            identity = {}
        marker = {k: identity.get(k) if isinstance(identity.get(k), str) else None
                  for k in ('episode_id','batch','split')}
        return info, marker


def _advance(config, paths, front_version, protocol, history, last_fit):
    require(paths, 'empty trial list')
    parent = last_fit and last_fit['snapshot']
    entries, records = [], []
    old_ids = {e['episode_id'] for a in history for e in a['sources'] if e['episode_id']}
    old_batches = {e['batch'] for a in history for e in a['sources'] if e['batch']}
    for folder in paths:
        info, row = _ingest(folder, config, parent)
        info.update(episode_id=row['episode_id'], batch=row['batch'])
        if row['episode_id'] in old_ids:
            info['reasons'].append('duplicate_episode')
        if row['batch'] in old_batches:
            info['reasons'].append('reused_batch')
        if info['reasons']:
            row = {k: row[k] for k in ('episode_id','batch','split')}
        entries.append(info)
        records.append(row)
    report = training.update(config, records, previous=last_fit)
    snap = report['snapshot']
    for folder, info, audit in zip(paths, entries, report['audit'], strict=True):
        if info['reasons']:
            require(audit['reasons'], 'excluded start passed training')
        else:
            info['reasons'] = list(audit['reasons'])
        if not info['reasons'] and not config['synthetic']:
            verified = intake.inspect_trial(folder, report=report)
            require(verified['fit_verified'] and verified['files'] == info['files']
                    and verified['policy_version'] == snap['version'], 'field fit reconciliation failed')
    step = dict(sources=entries, accepted=report['accepted'], report_version=report['version'],
                policy_version=snap and snap['version'])
    result = dict(schema=SCHEMA, config=deepcopy(config), front_version=front_version,
                  protocol=protocol, history=history+[step], report=report, snapshot=snap)
    return dict(result, version=digest(result))


def verify(bundle):
    """Check a saved envelope and recompute the policy from its admitted rows."""
    keys(bundle, ('schema','config','front_version','protocol','history','report','snapshot','version'))
    require(bundle['schema'] == SCHEMA and bundle['version'] == digest(
        {k:v for k,v in bundle.items() if k != 'version'}), 'contact checksum mismatch')
    cfg, report, snap = bundle['config'], bundle['report'], bundle['snapshot']
    _binding(cfg, bundle['front_version'], bundle['protocol'])
    require(report['schema'] == training.SCHEMA and digest(report['config']) == digest(cfg)
            and report['version'] == digest({k:v for k,v in report.items() if k != 'version'})
            and digest(snap) == digest(report['snapshot']), 'wrong fit report or snapshot')
    history = bundle['history']
    require(history and history[-1]['report_version'] == report['version']
            and history[-1]['accepted'] == report['accepted']
            and len(history[-1]['sources']) == len(report['audit'])
            and report['accepted'] == sum(not a['reasons'] for a in report['audit']),
            'audit mismatch')
    admitted = []
    for attempt in history:
        ids = [s['episode_id'] for s in attempt['sources'] if not s['reasons']]
        require(len(ids) == attempt['accepted'] and bool(ids) == bool(attempt['policy_version']),
                'inconsistent admission ledger')
        admitted.extend(ids)
    require(admitted == [row['episode_id'] for row in report['rows']], 'training ledger mismatch')
    if not report['accepted']:
        require(snap is None, 'no new records for this policy')
        return None
    training._previous(cfg, report)
    if not cfg['synthetic']:
        require(snap['bridge_release'] in runtime.FIELD_RELEASES, 'no accepted field release')
    prefix, rebuilt = [], None
    for attempt in history:
        if not attempt['accepted']:
            continue
        start = len(prefix)
        prefix.extend(report['rows'][start:start+attempt['accepted']])
        rebuilt = rounds.fit_round(cfg, prefix, previous=rebuilt)
        rebuilt.pop('version')
        rebuilt['bridge_release'] = snap['bridge_release']
        rebuilt['version'] = digest(rebuilt)
        require(rebuilt['version'] == attempt['policy_version'], 'refit policy mismatch')
    require(digest(rebuilt) == digest(snap), 'frozen snapshot mismatch')
    return snap


def _rebuild(bundle):
    verify(bundle)
    history, last = [], None
    for attempt in bundle['history']:
        paths = [ROOT / r['path'] for r in attempt['sources']]
        new = _advance(bundle['config'], paths, bundle['front_version'], bundle['protocol'], history, last)
        history = new['history']
        require(digest(attempt) == digest(history[-1]), 'source or review changed during replay')
        if new['snapshot']:
            last = new['report']
    require(new['version'] == bundle['version'], 'replay mismatch')
    return new, last


def replay(bundle):
    """Reopen every submitted source, including rejected attempts, in original order."""
    return _rebuild(bundle)[0]


def fit(config, trials, *, front_version, protocol, previous=None):
    _binding(config, front_version, protocol)
    history, last = [], None
    if previous is not None:
        require(digest(previous['config']) == digest(config) and front_version == previous['front_version']
                and protocol == previous['protocol'], 'new experiment required')
        prior, last = _rebuild(previous)
        history = prior['history']
    result = _advance(config, [Path(p).resolve() for p in trials], front_version, protocol, history, last)
    verify(result)
    return result


def save(bundle, path):
    verify(bundle)
    training.save(bundle, path)


def load(path):
    bundle = load_json(path)
    verify(bundle)
    return bundle


def freeze(bundle, path):
    """Export only a replayed, populated planner snapshot. Never enable hardware."""
    checked = replay(bundle)
    require(checked['snapshot'] is not None, 'no eligible new records; no snapshot exported')
    training.save(checked['snapshot'], path)
    return checked['snapshot']


def summary(bundle):
    snap = verify(bundle)
    last = bundle['history'][-1]
    reasons = Counter(r for source in last['sources'] for r in source['reasons'])
    cells = {skill:[cell['n'] for cell in snap['model']['table'][skill][:2]]
             for skill in rounds.SKILLS} if snap else None
    return dict(version=bundle['version'], synthetic=bundle['config']['synthetic'],
                front_version=bundle['front_version'], protocol=bundle['protocol'],
                submissions=len(bundle['history']), latest_submitted=len(last['sources']),
                latest_accepted=last['accepted'], cumulative_accepted=len(bundle['report']['rows']),
                excluded_by_reason=dict(reasons), policy=snap and snap['version'],
                counts_by_skill_and_state=cells, min_count=bundle['config']['min_count'],
                status='fitted' if snap else 'no_new_eligible_records')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('audit', help='reconcile field originals without any assumed release')
    p.add_argument('trials', type=Path, nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p = commands.add_parser('bind', help='protocol identifier for config and release before collection')
    p.add_argument('--front-version', required=True)
    p.add_argument('--protocol', required=True)
    p = commands.add_parser('fit', help='new trial folders only, with a frozen experiment config')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--front-version', required=True)
    p.add_argument('--protocol', required=True)
    p.add_argument('--previous', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('trials', type=Path, nargs='+')
    for cmd in ('verify', 'replay', 'freeze', 'report'):
        p = commands.add_parser(cmd)
        p.add_argument('bundle', type=Path)
        if cmd in ('freeze', 'report'):
            p.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'bind':
            print(protocol_id(args.front_version, args.protocol))
            return
        if args.command == 'audit':
            result = intake.summarize(args.trials)
            training.save(result, args.out)
            output = {k:v for k,v in result.items() if k != 'trials'}
        else:
            if args.command == 'fit':
                bundle = fit(load_json(args.config), args.trials, front_version=args.front_version,
                             protocol=args.protocol, previous=load(args.previous) if args.previous else None)
                save(bundle, args.out)
            else:
                bundle = load(args.bundle)
                if args.command == 'freeze':
                    freeze(bundle, args.out)
                elif args.command in ('replay', 'report'):
                    bundle = replay(bundle)
                    if args.command == 'report':
                        training.save(bundle['report'], args.out)
            output = summary(bundle)
        print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
    except BAD as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
