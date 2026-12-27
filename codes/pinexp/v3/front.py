"""Local residual RL, audited episode -> eligible one-step transitions.

No controller imports. The metric schema uses metres and radians. A separate
visual schema uses image features and finite joint options in degrees.
The action modifies that reference, never measured joint angles.
"""
from __future__ import annotations
from copy import deepcopy
from collections import Counter
import math

import numpy as np

from ..design import digest, keys, name, names, number, require
from .geometry import array
from . import visual

SCHEMA = 'rm75-front-v3.1'
MODES = ('observe', 'refine', 'close')
START = 'accepted-options'
VERSIONS = ('base', 'perception', 'tool', 'controller', 'protocol')
# An explicit calibration/acceptance artefact must precede any physical integration.
# This module learns from archived transitions. It has no actuator permissions.


def config(c):
    image = c['schema']==visual.SCHEMA
    dimension = 7 if image else 4
    keys(c, ('schema', 'synthetic', 'versions', 'batches', 'limit', 'age_s',
             'horizon_s', 'reward', 'gamma', 'neighbors', 'radius', 'action_radius', 'timing_version') + (('visual',) if image else ('near','scale')))
    require((image or c['schema'] == SCHEMA) and type(c['synthetic']) is bool, 'unexpected protocol')
    number(c['action_radius'], 'normalized action support', 0, 1)
    if c['timing_version'] is not None:
        name(c['timing_version'], 'timing model version')
    versions = c['versions']
    keys(versions, VERSIONS)
    for k, v in versions.items():
        name(v, k)
    keys(c['batches'], ('train', 'dev', 'eval'))
    groups = []
    for k, ids in c['batches'].items():
        names(ids, k, allow_empty=k != 'train')
        groups.extend(ids)
    names(groups, 'split collision')
    for k in (('limit',) if image else ('limit', 'near', 'scale')):
        require((array(c[k], (dimension,), k) > 0).all(), k)
    if image:
        visual.config(c)
    keys(c['reward'], ('first', 'miss', 'potential', 'time', 'effort'))
    for k, v in c['reward'].items():
        number(v, k, 1e-10 if k in ('first', 'miss') else 0)
    for k in ('age_s', 'horizon_s', 'radius'):
        number(c[k], k, 1e-9)
    number(c['gamma'], 'discount per second', 1e-9, 1)
    require(type(c['neighbors']) is int and c['neighbors'] > 0, 'support count')
    return c


def action(mode, delta=None):
    return dict(mode=mode, delta=[0., 0., 0., 0.] if delta is None else list(delta))


def vector(c, a):
    keys(a, ('mode', 'delta'))
    mode = a['mode']
    require(mode in MODES, 'unknown choice')
    image = c['schema']==visual.SCHEMA
    d = array(a['delta'], (7 if image else 4,), 'local action') / c['limit']
    if image and mode == 'refine':
        require(a['delta'] in c['visual']['catalog_deg'], 'unregistered joint option')
    require((abs(d) <= 1).all() and (mode == 'refine' or not d.any()), 'out of range action')
    return np.r_[np.eye(3)[MODES.index(mode)], d]


def state(c, s, *, terminal=False):
    """Only information available at the observation cutoff is exposed to the learner."""
    image = c['schema']==visual.SCHEMA
    depth = image and 'depth' in c['visual']
    keys(s, ('time_s', 'received_s', 'feedback_s', 'seq', 'ref', 'target', 'opening',
             'remaining_s', 'timing_score', 'options') + (('visual','joints_deg','endpoint') if image else ('error','base')) + (('depth',) if depth else ()))
    require(s['target'] == 'pull_out_lu', 'unconfirmed target')
    name(s['ref'], 'observation reference')
    t = number(s['time_s'], 'time')
    number(s['received_s'], 'freshness', max(0., t-c['age_s']), t)
    number(s['feedback_s'], 'measured feedback', s['received_s'], t)
    require(type(s['seq']) is int and s['seq'] > 0, 'feedback sequence')
    remaining = number(s['remaining_s'], 'remaining', 0, c['horizon_s'])
    opening = number(s['opening'], 'opening', 0, 1000)
    score = s['timing_score']
    require(score is None or (c['timing_version'] is not None and opening > 20 and not terminal),
            'missing or unexpected demo feature')
    if score is not None:
        number(score, 'auxiliary demo score', 0, 1)
    # Terminal grasp can occlude the target. No terminal state is bootstrapped.
    if terminal:
        require(not s['options'], 'terminal state still has actions')
        return np.zeros(visual.FEATURES + 17 + (visual.rgbd.DIM if depth else 0) if image else 12)
    require(isinstance(s['options'], list) and remaining > 0, 'missing options or deadline')
    require(s['options'], 'no available action')
    opts = [tuple(vector(c, a)) for a in s['options']]
    require(len(opts) == len(set(opts)), 'duplicate action')
    if image:
        return np.r_[visual.features(c,s), opening/1000, remaining/c['horizon_s']]
    error = array(s['error'], (4,), 'target missing or pose error invalid')
    base = array(s['base'], (4,), 'reference missing')
    require((abs(error) <= c['near']).all(), 'outside local region')
    return np.r_[error / c['scale'], base / c['scale'], opening/1000, remaining/c['horizon_s'],
                 0 if score is None else score, float(score is not None)]


def _reward(c, s, end, a, *, outcome):
    """Terminal reward is paid once. No post-contact outcome or time-reset credit."""
    r = c['reward']
    dt = end['time_s'] - s['time_s']
    discount = c['gamma'] ** dt
    values = {'held': r['first'], 'empty': -r['miss'], None: 0.}
    def cost(f):
        return float(np.linalg.norm(np.asarray(f['error']) / c['scale']))
    # Potential is negative distance with zero potential at the terminal state.
    progress = 0. if c['schema']==visual.SCHEMA else cost(s) - (discount*cost(end) if outcome is None else 0.)
    effort = float(np.sum(vector(c, a)[3:]**2))
    return (values[outcome] + r['potential']*progress - dt*r['time'] - effort*r['effort'],
            discount if outcome is None else 0.)


def transitions(c, ep, *, previous=None):
    """All or none for the first grasp. Later retries cannot change this reward."""
    keys(ep, ('schema', 'episode_id', 'batch', 'split', 'synthetic', 'config_hash',
              'source', 'collector', 'deadline_s', 'steps', 'review', 'initial'))
    require(ep['schema'] == c['schema'] and ep['config_hash'] == digest(c), 'changed protocol')
    require(ep['synthetic'] is c['synthetic'], 'wrong data origin')
    eid = name(ep['episode_id'], 'episode')
    require(ep['split'] == 'train' and ep['batch'] in c['batches']['train'], 'not training')
    require(ep['source'] == 'autonomous', 'not autonomous')
    require(ep['collector'] == (previous['version'] if previous else START), 'wrong collector')
    review = ep['review']
    keys(review, ('first', 'independent', 'ref', 'complete', 'assisted', 'protected'))
    require(review['independent'] is True and review['complete'] is True and
            review['assisted'] is False and review['protected'] is False, 'interrupted or unverified')
    require(review['first'] in ('held', 'empty'), 'unknown first grasp')
    name(review['ref'], 'review reference')
    require(isinstance(ep['steps'], list) and ep['steps'], 'missing execution')
    end_t = number(ep['deadline_s'], 'deadline')
    s = ep['initial']
    used = {review['ref'], s['ref']}
    rows = []
    for i, step in enumerate(ep['steps']):
        keys(step, ('proposal', 'propensity', 'receipt', 'after'))
        terminal = i == len(ep['steps'])-1
        x = state(c, s)
        options = s['options']
        a = step['proposal']
        require(a in options and digest(a) in [digest(v) for v in options], 'not offered')
        p = number(step['propensity'], 'choice probability', 1e-12, 1)
        if previous is None:
            require(math.isclose(p, 1/len(options), rel_tol=1e-12), 'incorrect initial probability')
        else:
            expected = choose(previous, s, checked=True)
            require(expected['action'] == a and p == 1, 'policy replay failed')
        r = step['receipt']
        keys(r, ('id', 'dispatch_s', 'ack_s', 'accepted', 'actual', 'command_ref',
                 'feedback_ref', 'first_seq', 'last_seq', 'start_s', 'end_s', 'settled',
                 'closed', 'protected', 'assisted'))
        require(r['id'] == f'{eid}/{i}' and r['accepted'] is True and r['settled'] is True and
                r['protected'] is False and r['assisted'] is False, 'dispatch or feedback incomplete')
        require(digest(a) == digest(r['actual']), 'action substituted or clipped')
        require((a['mode'] == 'close') == terminal and r['closed'] is terminal, 'first closure mismatch')
        dispatch = number(r['dispatch_s'], 'dispatch', s['time_s'], min(end_t, s['received_s']+c['age_s']))
        ack = number(r['ack_s'], 'ack', dispatch, end_t)
        start = number(r['start_s'], 'start', dispatch, end_t)
        finish = number(r['end_s'], 'feedback end', max(start, ack), end_t)
        require(finish > start, 'zero duration')
        after = step['after']
        y = state(c, after, terminal=terminal)
        require(all(type(r[k]) is int for k in ('first_seq', 'last_seq')) and
                s['seq'] < r['first_seq'] < r['last_seq'] <= after['seq'] and
                finish <= after['feedback_s'] <= after['time_s'] <= end_t and after['received_s'] >= ack, 'feedback sequence or time')
        for f in (s, after):
            require(abs(f['time_s']+f['remaining_s']-end_t) < 1e-6, 'deadline changed')
        for ref in (r['command_ref'], r['feedback_ref'], after['ref']):
            require(name(ref, 'evidence') not in used, 'reused evidence')
            used.add(ref)
        payoff, discount = _reward(c, s, after, r['actual'],
                                   outcome=review['first'] if terminal else None)
        rows.append(dict(episode_id=eid, batch=ep['batch'], step=i, x=x.tolist(), y=y.tolist(),
                         action=r['actual'], next=after['options'], reward=payoff, discount=discount,
                         done=terminal, evidence=digest(step)))
        s = after
    return rows


def _kernel(c, rows, x, a, *, continuous=False):
    """Local support. Split each batch vote among its equally close records."""
    closest = {}
    for i, row in enumerate(rows):
        actual = row['action']
        if actual['mode'] != a['mode']:
            continue
        da = 0.
        if actual != a:
            if not continuous:
                continue
            da = float(np.linalg.norm((np.array(actual['delta'])-a['delta'])/c['limit']))
            if da > c['action_radius']:
                continue
        d = float(np.linalg.norm(x-row['x']))
        batch = row['batch']
        joint_distance = math.hypot(d, da)
        if d > c['radius']:
            continue
        if batch not in closest or joint_distance < closest[batch][0]:
            closest[batch] = (joint_distance, [i])
        elif joint_distance == closest[batch][0]:
            closest[batch][1].append(i)
    if len(closest) < c['neighbors']:
        return None
    ordered = sorted(closest.values(), key=lambda item:item[0])
    cutoff = ordered[c['neighbors']-1][0]
    idx, votes = [], []
    for distance, indices in ordered:
        if distance > cutoff:
            break
        idx.extend(indices)
        votes.extend([1/(1e-6+distance)/len(indices)]*len(indices))
    weights = np.asarray(votes)
    return idx, weights/weights.sum()


def _value(kernel, q):
    idx, w = kernel
    return float(w @ q[idx])


def _fqi(c, rows, iterations):
    """Fitted Q iteration with action masks. Missing off-policy support uses the
    logged continuation only (multi-step return), never an invented zero."""
    supports = []
    for i, row in enumerate(rows):
        opts = [_kernel(c, rows, np.asarray(row['y']), a) for a in row['next']]
        ks = [k for k in opts if k is not None]
        if not row['done'] and not ks:
            require(rows[i+1]['episode_id'] == row['episode_id'], 'broken continuation')
            ks = [([i+1], np.ones(1))]
        supports.append(ks)
    q = np.zeros(len(rows))
    for _ in range(iterations):
        q = np.array([row['reward'] + row['discount'] *
                      max((_value(k, q) for k in ks), default=0.)
                      for ks, row in zip(supports, rows)])
    require(np.isfinite(q).all(), 'non-finite fit')
    return dict(algorithm='masked-fqi', iterations=iterations, q=q.tolist())


def verify(snapshot):
    require(snapshot['schema'] == snapshot['config']['schema'] and snapshot['version'] ==
            digest({k:v for k,v in snapshot.items() if k != 'version'}), 'front snapshot modified')
    config(snapshot['config'])
    require(snapshot['rows'] and snapshot['model']['algorithm'] in ('masked-fqi', 'hybrid-iql'),
            'empty or unknown model')
    return snapshot


def choose(snapshot, s, *, checked=False):
    """A proposal only. Restrict to offered, empirically supported actions."""
    if not checked:
        verify(snapshot)
    c, rows, model = snapshot['config'], snapshot['rows'], snapshot['model']
    x = state(c, s)
    options = s['options']
    kernels = [_kernel(c, rows, x, a, continuous=c['schema']==SCHEMA and model['algorithm']=='hybrid-iql') for a in options]
    if model['algorithm'] == 'hybrid-iql':
        from .iql import scores
        raw = scores(model, x, [vector(c, a) for a in options])
    else:
        q = np.asarray(model['q'])
        raw = [_value(k, q) if k else None for k in kernels]
    values = [float(v) if k else None for v, k in zip(raw, kernels)]
    choices = [i for i, v in enumerate(values) if v is not None]
    best = max(choices, key=values.__getitem__) if choices else None
    ambiguous = (c['schema']==visual.SCHEMA and best is not None and
                 any(i!=best and math.isclose(values[i],values[best],rel_tol=1e-12,abs_tol=1e-12)
                     for i in choices))
    if ambiguous:
        best = None
    reason = 'ambiguous' if ambiguous else 'no_support' if best is None else 'proposal_only'
    return dict(version=snapshot['version'], action=None if best is None else deepcopy(options[best]),
                values=values, support_used=[len({rows[i]['batch'] for i in k[0]}) if k else 0 for k in kernels], reason=reason)


def update(c, episodes, *, previous=None, algorithm='masked-fqi', iterations=32, seed=75):
    """Append a reviewed round, reserve rejected IDs and batches, refit all valid rows."""
    config(c)
    require(type(iterations) is int and iterations > 0 and type(seed) is int, 'training parameters')
    require(algorithm in ('masked-fqi', 'hybrid-iql'), 'algorithm')
    require(isinstance(episodes, list), 'expected submitted starts')
    rows, old_ids, old_batches = [], set(), set()
    if previous is not None:
        verify(previous)
        require(digest(previous['config']) == digest(c) and previous['model']['algorithm'] == algorithm,
                'cannot combine protocols')
        old_ids, old_batches = set(previous['episodes']), set(previous['batches'])
        rows = deepcopy(previous['rows'])
    ids = Counter(e['episode_id'] for e in episodes if isinstance(e, dict)
                  and isinstance(e.get('episode_id'), str))
    batches = {e['batch'] for e in episodes if isinstance(e, dict) and isinstance(e.get('batch'), str)}
    wrong = {e['batch'] for e in episodes if isinstance(e, dict) and
             isinstance(e.get('batch'), str) and e.get('split') != 'train'}
    audit = []
    n = len(rows)
    for e in episodes:
        item = dict(episode_id=None, count=0)
        try:
            require(isinstance(e, dict), 'invalid start')
            item['episode_id'] = eid = name(e['episode_id'], 'episode_id')
            batch = name(e['batch'], 'batch')
            require(ids[eid] == 1 and eid not in old_ids, 'reused start')
            require(batch not in wrong | old_batches, 'split or round collision')
            part = transitions(c, e, previous=previous)
            rows.extend(part)
            item.update(count=len(part), status='accepted', evidence=digest(e))
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            item.update(status='excluded', reason=str(exc))
        audit.append(item)
    report = dict(audit=audit, new_steps=len(rows)-n, snapshot=None)
    if len(rows) == n:
        return report
    if algorithm == 'masked-fqi':
        model = _fqi(c, rows, iterations)
    else:
        from .iql import train
        model = train(c, rows, iterations, seed)
    obj = dict(schema=c['schema'], config=deepcopy(c), round=previous['round']+1 if previous else 0,
               parent=previous['version'] if previous else None, model=model,
               episodes=sorted(old_ids | set(ids)), batches=sorted(old_batches | batches),
               rows=deepcopy(rows))
    report['snapshot'] = dict(obj, version=digest(obj))
    return report
