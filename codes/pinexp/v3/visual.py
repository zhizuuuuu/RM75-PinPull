"""Offline, non-metric alternative to calibrated 3D residuals.

All three crops are fixed for a run. Values are visual cues, never distance
measurements. Corrections are drawn from a finite external catalogue of joint
endpoint offsets in degrees. This module cannot produce or dispatch a trajectory.
"""
from __future__ import annotations
import numpy as np
from PIL import Image

from ..design import digest, require, keys, number
from .geometry import array
from . import rgbd

SCHEMA = 'rm75-visual-joint-v1'
VIEWS = ('hand', 'left', 'right')
WIDTH = 16
HEIGHT = 9
FEATURES = WIDTH*HEIGHT*len(VIEWS)


def config(c):
    p = c['visual']
    keys(p, ('views','segment_length','pose_scale_deg','reference_scale_deg','catalog_deg'), ('depth',))
    keys(p['views'], VIEWS)
    for view in p['views'].values():
        keys(view, ('size_wh','crop_xyxy'))
        w,h = view['size_wh']
        x,y,u,v = view['crop_xyxy']
        require(all(type(i) is int for i in (x,y,u,v,w,h)) and
                0 <= x < u <= w and 0 <= y < v <= h, 'fixed image bounds')
    if 'depth' in p:
        rgbd.validate(p['depth'],p['views']['hand'])
    require(type(p['segment_length']) is int and 1 <= p['segment_length'] <= 50,
            'fixed reference length')
    for k in ('pose_scale_deg','reference_scale_deg'):
        require((array(p[k],(7,), k)>0).all(), k)
    choices = p['catalog_deg']
    require(isinstance(choices, list) and choices, 'missing registered alternatives')
    candidates = [tuple(array(d,(7,),'joint option')) for d in choices]
    require(len(set(candidates))==len(choices) and
            (np.abs(candidates) <= c['limit']).all(), 'invalid joint alternatives')
    require(c['reward']['potential']==0 and c['timing_version'] is None and
            c['action_radius']==0, 'no metric reward, timing model or action extrapolation')
    require(c['versions']['perception']==digest(p), 'unmatched image protocol')


def choice(mode, delta_deg=None):
    return dict(mode=mode, delta=[0.]*7 if delta_deg is None else list(delta_deg))


def describe(c, raw):
    """Recompute from retained raw RGB and simultaneous measured joints only."""
    p = c['visual']
    cues = []
    for k in VIEWS:
        a = np.asarray(raw[k])
        spec = p['views'][k]
        require(a.dtype == np.uint8 and a.shape == (*reversed(spec['size_wh']),3),
                'unexpected native image')
        region = Image.fromarray(a).crop(tuple(spec['crop_xyxy'])).convert('L')
        cues.extend(np.asarray(region.resize((WIDTH, HEIGHT), Image.Resampling.BOX)).ravel().tolist())
    ref = array(raw['reference'], (p['segment_length'],13),'short VLA reference')
    return dict(visual=cues,joints_deg=list(map(float,raw['state56'][:7])),
                endpoint=ref[-1,:8].tolist())


def features(c,s):
    p = c['visual']
    rgb = array(s['visual'],(FEATURES,),'RGB summary')
    require((rgb >= 0).all() and (rgb <= 255).all(), 'pixel range')
    q = array(s['joints_deg'],(7,),'joint degrees')
    ref = array(s['endpoint'],(8,),'reference endpoint')
    extra=rgbd.features(p['depth'],s['depth']) if 'depth' in p else []
    return np.r_[extra,rgb/(255*np.sqrt(WIDTH*HEIGHT)), q/p['pose_scale_deg'],
                 (ref[:7]-q)/p['reference_scale_deg'], ref[7]/1000]


def packet(candidate, c, options):
    """Accept only a fresh preclose candidate from the archived handoff reader."""
    from . import front
    front.config(c)
    r = candidate['record']
    require(c['schema']==SCHEMA and r['phase']=='preclose' and r['stage']=='captured' and
            c['synthetic'] is candidate['synthetic'], 'unmatched preclose candidate')
    require('depth' not in c['visual'], 'RGB-only candidate lacks paired wrist depth')
    require(candidate['synthetic'] or r.get('at_target') is True,
            'missing reviewed local target for a physical preclose view')
    n = c['visual']['segment_length']
    require(len(candidate['remaining'])>=n, 'missing VLA reference')
    return dict(time_s=candidate['cutoff_s'], feedback_s=candidate['feedback_time_s'],
                frame_s=candidate['frame_times_s'], frames=candidate['frames'],
                state56=candidate['state56'], seq=r['feedback_seq'], target='pull_out_lu',
                reference=candidate['remaining'][:n], timing_score=None, options=options,
                profile=c['versions']['perception'], timing_version=None)


def check_plan(commands, raw, actual):
    """Verify actual commands against the recorded reference and committed plan."""
    if actual['mode'] != 'refine':
        require(not len(commands['returned_s']), 'unexpected arm commands')
        return
    q = np.asarray(commands['joints_deg'])
    require(len(q)>0 and 'planned_tcp' not in commands, 'missing joint plan or unexpected TCP')
    plan = array(commands['planned_joints_deg'], q.shape, 'prior joint plan')
    endpoint = np.asarray(raw['reference'])[-1,:7] + actual['delta']
    require(np.array_equal(q, plan) and np.allclose(plan[-1],endpoint,atol=1e-7,rtol=0),
            'joint endpoint disagrees with VLA residual')


def preview(folder, snapshot, *, options, deadline_s, out):
    from . import session, front, transition
    from pathlib import Path
    c = front.verify(snapshot)['config']
    candidate = transition.load_candidate(folder,phase='preclose')
    packet_data = packet(candidate,c,options)
    folder = Path(out)
    folder.mkdir(parents=True,exist_ok=False)
    s = session.observation(folder,0,packet_data,number(deadline_s,'deadline'),config=c)
    result = dict(decision=front.choose(snapshot,s), episode=candidate['episode_id'],
                  observation=s, synthetic=c['synthetic'], unit='joint_deg',
                  metric_depth=False, dispatched=False, eligible_for_rl=False)
    session.save(folder/'preview.json', result)
    return result
