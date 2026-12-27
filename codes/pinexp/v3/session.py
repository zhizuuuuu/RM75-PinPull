"""Write-once local alignment evidence. No device dependencies.

The owner supplies raw observations, receipt and measured post-dispatch state.
A partial folder is a retained interrupted start, never a retry authorization.
"""
from __future__ import annotations
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
from zipfile import BadZipFile
import secrets
import os
import numpy as np

from ..design import require, keys, digest, canonical, load_json, number, name
from . import front, visual, rgbd
from .geometry import array, relative, offset, frame

VIEWS = ('hand', 'left', 'right')


def save(path, data):
    text = canonical(data)
    with Path(path).open('x', encoding='utf-8') as f:
        f.write(text + '\n')
        f.flush()
        os.fsync(f.fileno())


def _ref(path):
    return path.name + '#' + sha256(path.read_bytes()).hexdigest()


def _store(path, raw):
    with path.open('xb') as f:
        np.savez(f, **raw)
    return _ref(path)


def _read(path, ref):
    require(_ref(path) == ref, 'original data changed')
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def observation(folder, i, packet, deadline_s, *, terminal=False, config=None):
    """Freeze an already synchronized input using the registered observation schema."""
    image_mode = config is not None and config['schema']==visual.SCHEMA
    depth = image_mode and 'depth' in config['visual']
    keys(packet, ('time_s','feedback_s','frame_s','frames','state56','seq','target',
                  'reference','timing_score','options','timing_version') +
         (('profile',) if image_mode else ('error','base_tcp','actual_tcp','calibration')) + (rgbd.FIELDS if depth else ()))
    keys(packet['frames'], VIEWS)
    keys(packet['frame_s'], VIEWS)
    number(packet['time_s'], 'time')
    raw = {k: packet[k] for k in ('time_s','feedback_s','state56','seq','target')}
    field = 'profile' if image_mode else 'calibration'
    raw[field] = packet[field]
    if depth:
        raw.update({k:packet[k] for k in rgbd.FIELDS})
    for role in VIEWS:
        image = np.asarray(packet['frames'][role])
        require(image.ndim == 3 and image.dtype == np.uint8 and image.shape[-1] == 3 and
                image.size > 0, 'RGB input')
        raw[role] = image
        raw[role+'_s'] = packet['frame_s'][role]
    raw['timing_version'] = packet['timing_version'] or ''
    raw['reference'] = packet['reference']
    raw['timing_score'] = -1 if packet['timing_score'] is None else number(
        packet['timing_score'], 'demo score', 0, 1)
    if not terminal and not image_mode:
        for k in ('base_tcp','actual_tcp','error'):
            raw[k] = packet[k]
    ref = _store(Path(folder)/f'{i:04d}-input.npz', raw)
    return _decode(raw, ref, deadline_s, packet['options'], terminal, config)


def _decode(raw, ref, deadline, options, terminal, config):
    t = number(float(raw['time_s']), 'cutoff')
    times = [number(float(raw[k+'_s']), k, 0, t) for k in (*VIEWS, 'feedback')]
    seq = np.asarray(raw['seq'])
    require(seq.ndim == 0 and seq.dtype.kind in 'iu', 'sequence')
    fb = array(raw['state56'], (56,), 'measured state')
    reference = np.asarray(raw['reference'])
    require(reference.ndim == 2 and reference.shape[1] == 13 and
            int(not terminal) <= len(reference) <= 50 and np.isfinite(reference).all()
            and not reference[:, 8:].any(), 'VLA reference')
    score = float(raw['timing_score'])
    if config is not None and config['schema']==visual.SCHEMA:
        require(str(raw['profile'])==config['versions']['perception'], 'visual protocol changed')
        features = (dict(visual=None,joints_deg=None,endpoint=None) if terminal else visual.describe(config,raw))
        p=config['visual']
        if 'depth' in p:
            cells=rgbd.extract(p['depth'],p['views']['hand'],raw,cutoff=t,hand_s=times[0])
            features['depth']=None if terminal else cells
    else:
        features = dict(error=None if terminal else array(raw['error'], (4,), 'error').tolist(),
                        base=None if terminal else relative(raw['actual_tcp'], raw['base_tcp']).tolist())
    return dict(time_s=t, received_s=min(times), feedback_s=times[-1], seq=int(seq), ref=ref, target=str(raw['target']),
                **features,
                opening=float(fb[7]), remaining_s=deadline-t,
                timing_score=None if score == -1 else score, options=deepcopy(options))


def _reconcile(step, commands, feedback, before, after, receipt, raw):
    """Match the retained command interval, readbacks and observation to one step."""
    r = step['receipt']
    rgbd.new_pair(raw, after)
    keys(commands, ('id','mode','delta','joints_deg','returned_s','gripper','gripper_s'),
         ('planned_tcp','planned_joints_deg'))
    keys(feedback, ('seq','received_s','state56'))
    require(str(commands['id']) == r['id'] and str(commands['mode']) == r['actual']['mode'] and
            np.array_equal(commands['delta'], r['actual']['delta']), 'command mismatch')
    require(digest(receipt) == digest({k:v for k,v in r.items()
                                       if k not in ('command_ref','feedback_ref')}), 'receipt changed')
    seq = np.asarray(feedback['seq'])
    require(seq.ndim == 1 and seq.dtype.kind in 'iu' and len(seq) >= 2 and
            seq[0] == r['first_seq'] and seq[-1] == r['last_seq'] and
            (np.diff(seq.astype('int64')) == 1).all(), 'discontinuous feedback')
    times = array(feedback['received_s'], seq.shape, 'times')
    trace = array(feedback['state56'], (len(seq), 56), 'states')
    require(times[0] == r['start_s'] and times[-1] == r['end_s'] and
            (np.diff(times) > 0).all() and (trace[:,7] >= 0).all() and (trace[:,7] <= 1000).all(),
            'bad feedback timing or opening')
    require(seq[-1] == after['seq'] and np.array_equal(trace[-1], after['state56']) and
            times[-1] == after['feedback_s'], 'next state not measured endpoint')
    for k, key, size in (('returned_s','joints_deg',7), ('gripper_s','gripper',None)):
        stamp = np.asarray(commands[k])
        require(stamp.ndim == 1 and np.isfinite(stamp).all() and
                (np.diff(stamp) > 0).all() and (stamp >= r['dispatch_s']).all()
                and (stamp < r['end_s']).all(), 'SDK return outside execution')
        array(commands[key], (len(stamp), size) if size else stamp.shape, key)
    mode = r['actual']['mode']
    if mode == 'observe':
        require(not len(commands['gripper_s']) and not len(commands['returned_s']), 'motion while observing')
    if 'profile' in raw:
        visual.check_plan(commands, raw, r['actual'])
    if mode == 'refine':
        require(len(commands['returned_s']) and not len(commands['gripper_s']), 'invalid refinement commands')
    if mode == 'refine' and 'profile' not in raw:
        require(np.array_equal(commands['joints_deg'][-1], commands['planned_joints_deg']) and
                np.allclose(frame(commands['planned_tcp']), offset(raw['base_tcp'], r['actual']['delta']),
                            atol=1e-8, rtol=0), 'planned endpoint and residual disagree')
    if mode == 'close':
        require(len(commands['gripper_s']) and commands['gripper_s'][-1] == r['ack_s'] and
                np.any((times > r['ack_s']) & (trace[:,7] < before['opening'])) and commands['gripper'][-1] < before['opening'] and
                trace[-1,7] < before['opening'], 'no measured inward closure')


class Session:
    """No automatic dispatch. The execution owner must enforce its original interlocks."""
    def __init__(self, folder, config, *, episode_id, batch, split, deadline_s,
                 source, initial, snapshot=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.c = deepcopy(front.config(config))
        self.snapshot = snapshot
        name(episode_id, 'episode')
        require(batch in self.c['batches'][split], 'split not registered')
        if snapshot is not None:
            front.verify(snapshot)
            require(digest(snapshot['config']) == digest(self.c), 'different policy domain')
        header = dict(schema=self.c['schema'], episode_id=episode_id, batch=batch, split=split,
                      deadline_s=deadline_s, synthetic=self.c['synthetic'], config_hash=digest(self.c),
                      source=source, collector=snapshot['version'] if snapshot else front.START)
        save(self.folder/'start.json', header)
        self.ep = dict(header, steps=[])
        self.current = self._input(initial, False)
        self.ep['initial'] = self.current
        self.phase = 'ready'

    def _input(self, packet, terminal):
        require(packet['timing_version'] == self.c['timing_version'], 'timing version mismatch')
        if self.c['schema'] != visual.SCHEMA:
            require(packet['calibration'] == self.c['versions']['tool'], 'tool frame mismatch')
        s = observation(self.folder, len(self.ep['steps']) + int('initial' in self.ep),
                        packet, self.ep['deadline_s'], terminal=terminal, config=self.c)
        front.state(self.c, s, terminal=terminal)
        return s

    def propose(self, *, draw=None):
        require(self.phase == 'ready', 'not ready')
        self.phase = 'pending'
        if self.snapshot is None:
            opts = self.current['options']
            require(draw is None or self.c['synthetic'] is True, 'fixed draw for simulation only')
            i = secrets.randbelow(len(opts)) if draw is None else draw
            require(type(i) is int and 0 <= i < len(opts), 'invalid draw')
            a, p = opts[i], 1/len(opts)
        else:
            a, p = front.choose(self.snapshot, self.current)['action'], 1.
        self.intent = dict(id=self.ep['episode_id']+'/'+str(len(self.ep['steps'])),
                           input_ref=self.current['ref'], proposal=deepcopy(a), propensity=p,
                           expires_s=min(self.ep['deadline_s'], self.current['received_s']+self.c['age_s']))
        save(self.folder/f"{len(self.ep['steps']):04d}-proposal.json", self.intent)
        if a is None:
            self.phase = 'unsupported'
        return deepcopy(self.intent)

    def record(self, receipt, commands, feedback, after):
        require(self.phase == 'pending', 'unexpected receipt')
        self.phase = 'recording'
        i = len(self.ep['steps'])
        save(self.folder/f'{i:04d}-receipt.json', receipt)
        cr = _store(self.folder/f'{i:04d}-commands.npz', commands)
        fr = _store(self.folder/f'{i:04d}-feedback.npz', feedback)
        r = dict(receipt, command_ref=cr, feedback_ref=fr)
        s = self._input(after, receipt['closed'] is True)
        step = dict(proposal=self.intent['proposal'], propensity=self.intent['propensity'],
                    receipt=r, after=s)
        _reconcile(step, commands, feedback, self.current, after, receipt,
                   _read(self.folder/f'{i:04d}-input.npz', self.current['ref']))
        require(r['id'] == self.intent['id'] and r['accepted'] is True and
                r['protected'] is False and r['assisted'] is False and r['settled'] is True and
                digest(r['actual']) == digest(self.intent['proposal']) and
                (r['actual']['mode']=='close') is r['closed'] and
                self.current['time_s'] <= r['dispatch_s'] <= self.intent['expires_s'] and
                self.current['seq'] < r['first_seq'] and
                r['dispatch_s'] <= r['start_s'] < r['end_s'] <= s['time_s'] and
                r['dispatch_s'] <= r['ack_s'] <= r['end_s'], 'unconfirmed execution')
        self.ep['steps'].append(step)
        self.current = s
        self.phase = 'closed' if r['closed'] else 'ready'
        if self.phase == 'closed':
            save(self.folder/'front.json', dict(self.ep, seal=digest(self.ep)))

    def interrupt(self, reason):
        self.phase = 'interrupted'
        save(self.folder/'interrupted.json', dict(reason=name(reason, 'reason'), count=len(self.ep['steps'])))


def read(folder, config):
    path = Path(folder)
    require(not (path/'interrupted.json').exists(), 'interrupted')
    data = load_json(path/'front.json')
    seal = data.pop('seal')
    require(seal == digest(data) and data['config_hash'] == digest(config), 'changed front record')
    start = load_json(path/'start.json')
    require(digest(start) == digest({k:v for k,v in data.items() if k not in ('initial','steps')}),
            'start disagreement')
    require(data['schema']==config['schema'], 'wrong schema')
    before = data['initial']
    def check_input(s, i, terminal):
        raw = _read(path/f'{i:04d}-input.npz', s['ref'])
        require(str(raw['timing_version']) == (config['timing_version'] or ''), 'timing version')
        if config['schema'] != visual.SCHEMA:
            require('profile' not in raw and str(raw['calibration']) == config['versions']['tool'], 'tool mismatch')
        expected = _decode(raw, s['ref'], data['deadline_s'], s['options'], terminal, config)
        require(digest(s) == digest(expected), 'observation mismatch')
        front.state(config, expected, terminal=terminal)
        return raw
    prior = check_input(before, 0, False)
    for i, step in enumerate(data['steps']):
        intent = load_json(path/f'{i:04d}-proposal.json')
        r = step['receipt']
        require(intent == dict(id=r['id'], input_ref=before['ref'], proposal=step['proposal'],
                               propensity=step['propensity'], expires_s=min(
                                   data['deadline_s'], before['received_s']+config['age_s'])),
                'proposal changed')
        raw = check_input(step['after'], i+1, r['closed'] is True)
        _reconcile(step, _read(path/f'{i:04d}-commands.npz', r['command_ref']),
                   _read(path/f'{i:04d}-feedback.npz', r['feedback_ref']), before,
                   raw, load_json(path/f'{i:04d}-receipt.json'), prior)
        prior = raw
        before = step['after']
    return data


def reviewed(folder, config):
    ep = read(folder, config)
    r = load_json(Path(folder)/'review.json')
    keys(r, ('seal', 'provenance', 'review'))
    require(r['seal'] == digest(ep), 'label for different execution')
    expected = 'synthetic_oracle' if ep['synthetic'] else 'independent_evidence'
    require(r['provenance'] == expected, 'inadmissible witness')
    return dict(ep, review=r['review'])


def fit(c, folders, **kwargs):
    """Audit all attempts including failures before reading labels."""
    starts, paths = [], list(map(Path, folders))
    errors = {}
    for i, path in enumerate(paths):
        try:
            starts.append(reviewed(path, c))
        except (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, BadZipFile) as exc:
            errors[i] = str(exc)
            try:
                header = load_json(path/'start.json')
                starts.append({k:header[k] for k in ('episode_id','batch','split') if k in header}
                              if isinstance(header, dict) else None)
            except (ValueError, OSError):
                starts.append(None)
    result = front.update(c, starts, **kwargs)
    for i, (row, path) in enumerate(zip(result['audit'], paths)):
        row['path'] = str(path)
        if i in errors:
            require(row['status'] == 'excluded', 'unverified start')
            row.update(reason=errors[i])
    return result
