"""Read-only BC comparison against an already frozen local v3 observation.

No SDK, policy selection, actuator commands, output files or trajectory generation.
The candidate and reference use the *nominal* model clock. Actual dispatch timing,
controller retiming, achieved motion and progress toward the pin are unknown.
"""
from __future__ import annotations

from bisect import bisect_right
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .. import asof
from ..design import digest, load_json, name, number, require
from . import front, rgbd, visual
from .geometry import array, _dh_values, _standard_fk

ROOT = Path(__file__).resolve().parents[2]
DH_PATH = ROOT/'work/bench/20261225-22-coordinate-read/raw/frames-125149.json'
BASE = ROOT / 'work/offline/20261226-01-five-demos'
WEIGHTS = BASE / 'results/history/parameters.npz'
DEPLOY = ROOT.parent / 'pi05_deploy/configs/deployment.json'
# Keep the field import independent of the PyAV video decoder on the training host.
# The parity checks cover all five demos against pendant_bc.model.
LAGS = (.05, .2, .4)
HORIZON = LAGS[1]
OPEN, END_AGE = 20, .020
DEMO_OPENINGS = (162,198,199,221,228)  # checked against the frozen observation tensors
VIEW = (4, 4, 12, 9)
MODEL_HZ = 30
POINT = round(MODEL_HZ * HORIZON)
DIMS = {'history': 18, 'history_gray': 58, 'history_gray_depth': 138}


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _flange(before, after, dh):
    """Change in base-frame flange position and rotation vector, as in align_training."""
    a, b = _standard_fk(before,dh), _standard_fk(after,dh)
    r = b[:3,:3] @ a[:3,:3].T
    v = .5*np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])
    s = np.linalg.norm(v)
    theta = np.arctan2(s,(np.trace(r)-1)/2)
    require(theta < np.pi-1e-6, 'ambiguous rotation')
    return np.r_[1000*(b[:3,3]-a[:3,3]),np.rad2deg(v*(theta/s if s else 1.))]


def _summary(path):
    data = load_json(path)
    version = digest({k:v for k,v in data.items() if k != 'version'})
    require(data.get('version') == version, 'changed diagnostic summary')
    return data


def _load(path, variant, feature):
    """Match the selected coefficients to their diagnostic manifest before use."""
    require(feature in DIMS and variant in ('A', 'B', 'C'), 'unknown feature or variant')
    original = _summary(BASE/'results/history/summary.json')
    summary = _summary(path.with_name('summary.json'))
    require(path.name == 'parameters.npz' and
            ((summary.get('variant') == variant and summary['schema'] == 'rm75-open-sampling-v1'
              and summary['input_bundle'] == original['version'] and feature in summary['features'])
             or (variant == 'A' and summary == original)) and
            summary['lags_s'] == list(LAGS) and summary['grid_view_xyxy'] == list(VIEW) and
            summary['synthetic'] is summary['motion_authorized'] is summary['eligible_for_rl'] is False and
            summary['target'] == original['target'] and
            summary['trials'] == original['trials'] and summary['n'] == original['n'],
            'wrong weights, source, scope or target')
    raw = path.read_bytes()
    sha = sha256(raw).hexdigest()
    require(sha == summary['outputs'][path.name], 'weights digest mismatch')
    dim = DIMS[feature]
    shapes = dict(mean=(dim,), scale=(dim,), weight=(dim, 6), bias=(6,))
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        fit = {key: array(arrays[feature+'_'+key], shape, key) for key, shape in shapes.items()}
    require((fit['scale'] > 0).all(), 'invalid scaling')
    for v in fit.values():
        v.flags.writeable = False
    return fit, sha, digest(summary)


def _project(snapshot, synthetic):
    """Consume only same-run callbacks. A teleop archive has no paired SFT request."""
    if isinstance(snapshot, dict):
        require(synthetic and set(snapshot) == {'seq','time_s','state','ok','arm_mode','dof_state'},
                'fixture projection only, no teleop pairing')
        row = dict(snapshot)
    else:
        p = snapshot.plus_status
        row = dict(seq=snapshot.sequence, time_s=snapshot.received_at_s,
                   state=snapshot.raw_state, arm_mode=snapshot.arm_mode, dof_state=p.dof_state,
                   ok=p.system == p.dof_error == p.online_code == 0)
    row['state'] = array(row['state'], (56,), 'malformed feedback')
    require(0 <= row['state'][7] <= 1000, 'opening outside range')
    return row


def _history(feedback, packet, synthetic, hand_s, dh):
    """Freeze at the wrist arrival, including the last packet at or before it."""
    rows = []
    seq = packet['seq']
    require(type(seq) is int and seq > 0, 'missing frozen sequence')
    for sample in feedback:
        # Nothing after the frozen packet contributes, even to clock validation.
        row = _project(sample, synthetic)
        rows.append(row)
        if row['seq'] == seq:
            break
    asof.check_order(rows, 'seq')
    require(rows and rows[-1]['seq'] == seq and rows[-1]['time_s'] == packet['feedback_s']
            and np.array_equal(rows[-1]['state'], packet['state56']), 'unmatched frozen feedback')
    times = [r['time_s'] for r in rows]
    i = bisect_right(times, hand_s)-1
    require(i >= 0, 'no feedback before wrist receipt')
    origin = rows[i]['state'][:8]
    def valid(k):
        r = rows[k]
        return (r['ok'] and r['arm_mode'] in (0,1,14) and r['dof_state'] == 2
                and r['state'][7] == origin[7] > OPEN)
    def consecutive(k):
        return (valid(k) and rows[k]['seq'] == rows[k-1]['seq']+1
                and times[k]-times[k-1] <= asof.AGE_S)
    require(valid(i) and hand_s-times[i] <= asof.AGE_S, 'invalid or stale BC origin')
    changes = np.zeros((len(LAGS),6))
    starts = np.full(len(LAGS),-1,dtype=np.int64)
    for idx,lag in enumerate(LAGS):
        k = bisect_right(times, hand_s-lag)-1
        if (0 <= k < i and hand_s-lag-times[k] <= END_AGE and valid(k)
                and all(consecutive(m) for m in range(k+1,i+1))):
            changes[idx] = _flange(rows[k]['state'][:7],origin[:7],dh)
            starts[idx] = rows[k]['seq']
    require(starts[LAGS.index(HORIZON)] >= 0, 'missing uninterrupted 200ms history')
    # The SFT snapshot can be newer than the wrist observation. Do not compare
    # absolute joint endpoints against an old BC origin after any intervening change.
    for j in range(i+1, len(rows)):
        require(consecutive(j) and np.array_equal(rows[j]['state'][:8],origin),
                'changed origin after wrist receipt')
    missing = [round(lag*1000) for lag,s in zip(LAGS,starts) if s<0]
    return origin, changes, dict(cutoff_s=hand_s, bc_seq=rows[i]['seq'], snapshot_seq=seq,
                                 bc_feedback_s=times[i], lag_sequences=starts.tolist(),
                                 missing_lags_ms=missing)


def _encode(past, gray, depth, feature):
    """Batch version to cross-check training tensors without replaying a camera stream."""
    n = len(past)
    x = (past*(HORIZON/np.array(LAGS))[None,:,None]).reshape(n,-1)
    if feature == 'history':
        return x
    x0,y0,x1,y1 = VIEW
    def block(grid):
        return grid[:,y0:y1,x0:x1].reshape(n,-1)/np.sqrt((x1-x0)*(y1-y0))
    gray = gray.astype(float).reshape(n,rgbd.ROWS,rgbd.COLS)/255
    x = np.column_stack([x,block(gray)])
    if feature == 'history_gray':
        return x
    cells = depth.reshape(n,rgbd.ROWS,rgbd.COLS,2)
    return np.column_stack([x,block(np.minimum(cells[:,:,:,0],2.)/2.),block(cells[:,:,:,1])])


def _features(past, config, packet, feature, hand_s, profile_sha):
    """Use the same full wrist grid as the demonstrations, never a policy crop."""
    gray = np.zeros((1, rgbd.COLS*rgbd.ROWS), dtype=np.uint8)
    depth = np.zeros((1, rgbd.DIM))
    if feature != 'history':
        p = config['visual']
        wh = p['views']['hand']['size_wh']
        img = np.asarray(packet['frames']['hand'])
        require(img.dtype == np.uint8 and img.shape == (*reversed(wh), 3), 'invalid wrist image')
        if not config['synthetic']:
            require(digest(p['depth']) == profile_sha, 'different wrist profile from demos')
        image = Image.fromarray(img).convert('L').resize((rgbd.COLS,rgbd.ROWS), Image.Resampling.BOX)
        gray[0] = np.asarray(image).ravel()
        if feature == 'history_gray_depth':
            view = dict(size_wh=wh, crop_xyxy=[0,0,*wh])
            depth[0] = rgbd.extract(p['depth'], view, packet, cutoff=hand_s, hand_s=hand_s)
            rgbd.features(p['depth'], depth[0].tolist())
    return _encode(past[None,:,:], gray, depth, feature)[0]


def _motion(change):
    return dict(translation_mm=change[:3].tolist(), rotation_vector_deg=change[3:].tolist())


def _cos(a,b):
    u,v = np.linalg.norm(a), np.linalg.norm(b)
    # Numerical zero has no direction. Cosines are geometric, not decisions.
    return None if min(u,v) <= 1e-9 else float(np.clip((a@b)/(u*v),-1,1))


def _compare(change, prediction):
    diff = change - prediction
    return dict(motion=_motion(change), minus_bc=_motion(diff),
                translation_error_mm=float(np.linalg.norm(diff[:3])),
                rotation_vector_error_deg=float(np.linalg.norm(diff[3:])),
                translation_cosine=_cos(change[:3], prediction[:3]),
                rotation_cosine=_cos(change[3:], prediction[3:]))


def _compare_options(config, packet, q, dh, pred):
    p = config['visual']
    n = p['segment_length']
    action_ids = [tuple(front.vector(config,a)) for a in packet['options']]
    require(len(set(action_ids)) == len(action_ids), 'duplicate candidate')
    require(n >= POINT, 'shorter than 200ms, no extrapolation')
    ref = array(packet['reference'], (n,13), 'invalid reference')
    require(not ref[:,8:].any(), 'nonzero reserved channel')
    origin = q[:7]
    node = ref[POINT-1,:7]
    base = _flange(origin,node,dh)
    reference = _compare(base,pred)
    candidates = []
    for i,opt in enumerate(packet['options']):
        if opt['mode'] != 'refine':
            continue
        # Only evaluate the single node corresponding to the prediction horizon.
        # The same linear fraction appears in field_controller.local_chunk.
        target = node + (POINT/n)*np.asarray(opt['delta'], dtype=float)
        value = _flange(origin,target,dh)
        scores = _compare(value,pred)
        candidates.append(dict(option_index=i, catalog_index=p['catalog_deg'].index(opt['delta']),
                               candidate_sha256=digest(opt), minus_sft=_motion(value-base),
                               translation_cosine_sft=_cos(value[:3],base[:3]),
                               rotation_cosine_sft=_cos(value[3:],base[3:]), **scores))
    # Never add degrees to millimetres. Rank per unit and retain ties.
    ranking = {}
    if not candidates:
        return reference, candidates, ranking
    for key in ('translation_error_mm','rotation_vector_error_deg'):
        order = sorted(candidates, key=lambda x:x[key])
        groups = []
        for c in order:
            if not groups or abs(c[key]-groups[-1]['error']) > 1e-9:
                groups.append(dict(error=c[key],option_indices=[]))
            groups[-1]['option_indices'].append(c['option_index'])
        ranking[key] = groups
    return reference, candidates, ranking


class Advisor:
    """Preload coefficients once. evaluate returns JSON data only, never a chosen action."""

    def __init__(self, weights=WEIGHTS, *, variant='A', feature='history'):
        self._feature = feature
        self._fit, sha, manifest = _load(Path(weights), variant, feature)
        baseline = _summary(BASE/'results/base/summary.json')
        self._profile = baseline['profile_sha256']
        original = _summary(WEIGHTS.with_name('summary.json'))
        require(list(LAGS) == original['lags_s'] and list(VIEW) == original['grid_view_xyxy']
                and END_AGE == baseline['parameters']['endpoint_max_age_s']
                and OPEN == baseline['parameters']['opening_gt']
                and HORIZON == baseline['parameters']['horizon_s'], 'feature protocol mismatch')
        plan = load_json(BASE/'checks/plan.json')
        require(digest(plan) == baseline['plan_sha256'] and original['input_bundle'] == baseline['version']
                and original['sources']['model.py'] == _sha(ROOT/'pinexp/pendant_bc/model.py'),
                'changed training basis')
        self._trials = {s['trial'] for s in plan['trials']}
        dh_sha = _sha(DH_PATH)
        rc, dh = load_json(DH_PATH)['queries']['rm_get_DH_data']
        require(rc == 0 and dh_sha == plan['dh_sha256'],
                'unverified RM75 DH source')
        self._dh = _dh_values(dh)
        require(load_json(DEPLOY)['execution']['model_hz'] == MODEL_HZ and
                POINT/MODEL_HZ == HORIZON, 'changed nominal model clock')
        self._meta = dict(variant=variant, feature=feature, weights_sha256=sha, dh_sha256=dh_sha,
                          summary_sha256=manifest, source_sha256=_sha(Path(__file__)),
                          training_model_sha256=_sha(ROOT/'pinexp/pendant_bc/model.py'),
                          horizon_s=HORIZON, nominal_model_hz=MODEL_HZ, point_one_based=POINT,
                          training='five_pendant_demos', clock='nominal_model_not_execution')

    def evaluate(self, config, packet, feedback, *, synthetic, episode_id):
        require(type(synthetic) is bool and config['synthetic'] is synthetic, 'wrong stream origin')
        out = dict(schema='rm75-bc-advice-v1', episode_id=name(episode_id,'episode'),
                   synthetic=synthetic, metadata=deepcopy(self._meta), status='unavailable',
                   reasons=[], prediction=None, reference=None, candidates=[], ranking={},
                   dispatched=False, motion_authorized=False, eligible_for_rl=False)
        try:
            front.config(config)
            require(config['schema'] == visual.SCHEMA and packet['target']=='pull_out_lu'
                    and packet['profile'] == config['versions']['perception'], 'wrong local protocol')
            require(episode_id not in self._trials,
                    'no simultaneous SFT reference for pendant demos')
            decision = number(packet['time_s'],'decision time')
            lower = max(0., decision-config['age_s'])
            hand_s = number(packet['frame_s']['hand'],'wrist time',lower,decision)
            number(packet['feedback_s'],'snapshot time',lower,decision)
            opening = float(array(packet['state56'],(56,),'invalid snapshot')[7])
            out['opening'] = dict(counts=opening, above_open_cutoff=opening>OPEN,
                                  demo_counts=list(DEMO_OPENINGS), seen=opening in DEMO_OPENINGS,
                                  outside_demo_range=not DEMO_OPENINGS[0]<=opening<=DEMO_OPENINGS[-1])
            require(packet['options'], 'terminal packet')
            require(opening > OPEN, 'outside open-gripper BC scope')
            q, past, audit = _history(feedback,packet,synthetic,hand_s,self._dh)
            x = _features(past,config,packet,self._feature,hand_s,self._profile)
            w = self._fit
            pred = ((x-w['mean'])/w['scale']) @ w['weight'] + w['bias']
            require(np.isfinite(pred).all(), 'invalid prediction')
            out.update(prediction=_motion(pred), history=audit, config_sha256=digest(config),
                       feature_sha256=digest(x.tolist()), options_sha256=digest(packet['options']),
                       reference_sha256=digest(np.asarray(packet['reference']).tolist()))
            ref, candidates, ranking = _compare_options(config,packet,q,self._dh,pred)
            out.update(reference=ref,candidates=candidates,ranking=ranking)
            require(candidates, 'no registered refine in frozen options')
            out['status'] = 'compared'
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
            out['reasons'].append(str(exc))
        return out
