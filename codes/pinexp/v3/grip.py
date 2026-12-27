"""Offline in-socket binary scoring on frozen state56 windows. No device access."""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np

from ..design import digest, keys, load_json, name, names, number, require
from ..rl_bridge import belief, closure, training


SCHEMA = 'pinexp-v3-grip-1'
SPLITS = ('model', 'calibration', 'validation')


def _config(c):
    keys(c, ('synthetic','versions','closure','batches','max_age_s','bins','min_count',
             'max_brier','max_gap'))
    require(type(c['synthetic']) is bool, 'source')
    keys(c['versions'], ('base','front','tool','constraint','protocol'))
    for k,v in c['versions'].items():
        name(v, k)
    closure.ClosureTracker(**c['closure'])
    keys(c['batches'], (*SPLITS,'constraint'))
    for k,v in c['batches'].items():
        names(v, k, allow_empty=k == 'constraint')
    names([b for v in c['batches'].values() for b in v], 'batch split conflict')
    number(c['max_age_s'], 'age', low=1e-6)


def _extract(c, s):
    keys(s, ('episode_id','batch','synthetic','versions','archive','sha256','proof',
             'constraint','score_s','cutoff_s'))
    eid = name(s['episode_id'], 'episode')
    name(s['batch'], 'batch')
    require(s['synthetic'] is c['synthetic'] and s['versions'] == c['versions'],
            'wrong source or versions')
    proof = s['proof']
    point = closure.verify_handoff(proof)
    require(proof['config'] == c['closure'] and
            proof.get('origin') == dict(episode_id=eid,synthetic=c['synthetic'])
            and proof['origin']['synthetic'] is c['synthetic'], 'wrong closure proof')
    closed = point['closure_s']
    cutoff = number(s['cutoff_s'], 'decision cutoff', low=point['ready_s'])
    floor = max(closed, cutoff-c['max_age_s'])
    score_at = number(s['score_s'], 'score time', low=floor, high=cutoff)
    gate = s['constraint']
    keys(gate, ('confirmed','independent','ref','at_s'))
    require(gate['confirmed'] is True and gate['independent'] is True, 'unverified constraint')
    name(gate['ref'], 'constraint evidence')
    number(gate['at_s'], 'constraint time', low=floor, high=cutoff)
    blob = Path(s['archive']).read_bytes()
    require(sha256(blob).hexdigest() == s['sha256'], 'input checksum')
    with np.load(BytesIO(blob), allow_pickle=False) as f:
        require(f['episode_id'].item() == eid and f['synthetic'].item() is c['synthetic'],
                'wrong archive identity')
        end = number(f['input_cutoff_s'].item(), 'input cutoff', low=floor, high=score_at)
        t, seq, x = f['received_at_s'], f['sequence'], f['state56']
    require(t.ndim == 1 and len(t) >= 4 and seq.shape == t.shape and seq.dtype.kind in 'iu'
            and x.shape == (len(t),56) and x.dtype.kind in 'fiu' and t.dtype.kind in 'fiu'
            and np.isfinite(x).all() and np.isfinite(t).all() and (x[:,13:19]!=0).any(1).all(),
            'incomplete state56')
    require(0 <= t[0] < closed < t[-1] <= end and t[-1] >= floor
            and (np.diff(t)>0).all() and (np.diff(t)<=c['closure']['max_gap_s']).all()
            and seq[0] >= 1 and (np.diff(seq.astype('int64')) == 1).all(), 'timing or sequence')
    packets = {e['seq']:e for e in proof['events'] if 'seq' in e}
    for stamp, index, state in zip(t, seq, x, strict=True):
        p = packets.get(int(index))
        require(p and p['time_s'] == stamp and p['opening'] == state[7] and p['speed'] == state[32]
                and p['joint_still'] == bool((state[19:26] == 0).all()), 'feedback disagrees with proof')
    # Use the end of the measured incoming motion and the first stable segment.
    # Never use later pull results, image annotations, identifiers or final success.
    x = x.astype(float)
    pre, post = x[t < closed][-4:], x[t >= closed]
    require(len(pre) >= 2 and len(post) >= 2 and max(pre[:,7]) > post[-1,7],
            'no pre/post closure coverage')
    wrench = np.median(post[:,13:19],axis=0) - np.median(pre[:,13:19],axis=0)
    features = np.r_[post[-1,7], max(pre[:,7])-post[-1,7], np.max(abs(pre[:,32])),
                     np.median(post[:,44]), np.median(post[:,50]), wrench]
    require(np.isfinite(features).all(),'nonfinite features')
    return closed, features


def _sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-35.,35.)))


def _train(c, rows):
    x = np.stack([r[2] for r in rows])
    y = np.array([r[0]['label']['relation'] for r in rows])
    require(set(y)=={0,1}, 'both grip classes required')
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-8] = 1
    z = (x-mean)/scale
    w, b = np.zeros(z.shape[1]), 0.
    for _ in range(300):
        error = _sigmoid(z @ w+b)-y
        w -= .1*(z.T@error/len(y) + .01*w)
        b -= .1*float(error.mean())
    model = dict(schema=SCHEMA, config=deepcopy(c), episodes=sorted(
        r[0]['input']['episode_id'] for r in rows), inputs=digest([r[0] for r in rows]),
        mean=mean.tolist(), scale=scale.tolist(), w=w.tolist(), b=b)
    return dict(model, version=digest(model))


def _observation(model, s, x):
    scaled = (x-model['mean'])/model['scale']
    score = float(_sigmoid(scaled@model['w']+model['b']))
    ref = 'state56/' + s['sha256'] + '/' + model['version']
    return dict(episode_id=s['episode_id'], synthetic=s['synthetic'], perception=model['version'],
                constraint=deepcopy(s['constraint']), four_state=None,
                grip=dict(score=score, at_s=s['score_s'], ref=ref))


def fit(config, rows):
    """Reject a compromised submission as a whole, preserving validation denominators."""
    _config(config)
    require(isinstance(rows,list) and rows, 'no reviewed starts')
    groups = {k:[] for k in SPLITS}
    episodes, refs = set(), set()
    for r in rows:
        keys(r, ('input','split','label'))
        s, split, label = r['input'], r['split'], r['label']
        require(split in groups and s['batch'] in config['batches'][split], 'batch split conflict')
        closed, x = _extract(config,s)
        keys(label, ('episode_id','input_digest','relation','independent','provenance','witness_ref'))
        source = 'synthetic_oracle' if config['synthetic'] else 'independent_measurement'
        eid = s['episode_id']
        require(label['episode_id']==eid and label['input_digest']==digest(s) and eid not in episodes,
                'duplicate or mismatched label')
        require(label['independent'] is True and label['provenance']==source
                and type(label['relation']) is int and label['relation'] in (0,1),
                'independent binary label required')
        witness = name(label['witness_ref'], 'witness')
        pair = {witness,s['constraint']['ref']}
        require(len(pair)==2 and not refs.intersection(pair)
                and witness not in (s['archive'], s['sha256'], s['proof']['gate']['closure_ref'],
                                    s['proof']['gate']['controller_ready_ref']), 'reused evidence')
        refs.update(pair)
        episodes.add(eid)
        groups[split].append((r,closed,x))
    require(all(groups.values()), 'model, calibration and validation required')
    model = _train(config,groups['model'])
    data = []
    for split in ('calibration','validation'):
        for row,closed,x in groups[split]:
            s = row['input']
            data.append(dict(observation=_observation(model,s,x), closure_s=closed,
                             cutoff_s=s['cutoff_s'], batch=s['batch'], split=split,
                             independent=True, witness_ref=row['label']['witness_ref'],
                             relation=row['label']['relation']))
    cal = belief.fit_calibration(data, perception=model['version'],
        model_batches=config['batches']['model']+config['batches']['constraint'],
        **{k:config[k] for k in ('synthetic','max_age_s','bins','min_count','max_brier','max_gap')})
    report = dict(model=model, calibration=cal, sources=digest(rows),
                  counts={k:len(v) for k,v in groups.items()})
    return dict(report, version=digest(report))


def resolve(bundle, sample):
    """Score an unseen frozen observation and request the existing calibration guard."""
    model, cal = bundle['model'], bundle['calibration']
    for obj in (bundle, model):
        require(obj['version'] == digest({k:v for k,v in obj.items() if k!='version'}),
                'changed score model')
    config = model['config']
    _config(config)
    require(model['schema']==SCHEMA and sample['episode_id'] not in model['episodes']
            and all(sample['batch'] not in ids for ids in config['batches'].values()),
            'development overlap')
    closed, x = _extract(config,sample)
    obs = _observation(model,sample,x)
    result = belief.resolve(obs,cal,synthetic=config['synthetic'],perception=model['version'],
        episode_id=sample['episode_id'],batch=sample['batch'],closure_s=closed,
        cutoff_s=sample['cutoff_s'],max_age_s=config['max_age_s'])
    return dict(observation=obs, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cli = p.add_subparsers(dest='action', required=True)
    train = cli.add_parser('fit')
    train.add_argument('--config',required=True)
    train.add_argument('--rows',required=True)
    train.add_argument('--out',required=True)
    run = cli.add_parser('resolve')
    run.add_argument('--bundle',required=True)
    run.add_argument('--sample',required=True)
    args = p.parse_args()
    if args.action == 'fit':
        report = fit(load_json(args.config),load_json(args.rows))
        training.save(report,args.out)
        print(json.dumps(dict(version=report['model']['version'],counts=report['counts'],
                              failures=report['calibration']['failures'])))
    else:
        print(json.dumps(resolve(load_json(args.bundle), load_json(args.sample)),allow_nan=False))


if __name__=='__main__':
    main()
