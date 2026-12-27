"""Candidate observation adapter, pre/post join and whole-start evaluation."""
from __future__ import annotations

import numpy as np
from pathlib import Path

from ..design import digest, require, keys, name, number, load_json
from ..rl_bridge import closure, journal
from . import front, contact, session, cycle
from .geometry import alignment, offset, relative


def local_input(candidate, *, tool, views, options, history_model, config, length):
    """Use a calibrated visual correspondence and current measured joint feedback.

    views are supplied by a versioned detector. Require the detector to bind the
    exact candidate. The unused VLA tail is a reference only. Nothing is sent.
    """
    from .history import predict
    front.config(config)
    require(config['schema']==front.SCHEMA,'expected metric front protocol')
    r = candidate['record']
    keys(views, ('episode_id', 'seq', 'perception', 'tool', 'target', 'projection',
                 'centers', 'axes', 'min_angle_rad', 'max_reprojection_px', 'history_version'))
    require(views['episode_id'] == candidate['episode_id'] and views['seq'] == r['feedback_seq']
            and candidate['synthetic'] is config['synthetic'] and r['phase'] == 'preclose'
            and r['stage'] == 'captured', 'not the frozen preclosure candidate')
    require(views['target'] == 'pull_out_lu' and views['perception'] == config['versions']['perception']
            and views['tool'] == config['versions']['tool'], 'unmatched detector, frame or target')
    require(type(length) is int and 1 <= length <= len(candidate['remaining']), 'missing reference')
    raw = candidate['state56']
    ref = candidate['remaining'][:length]
    current, endpoint = tool.fk(raw[:7]), tool.fk(ref[-1,:7])
    channels = session.VIEWS
    result = alignment(current, *[[views[k][role] for role in channels]
                                 for k in ('projection','centers','axes')],
                       min_angle_rad=views['min_angle_rad'],
                       max_reprojection_px=views['max_reprojection_px'])
    require(views['history_version'] == config['timing_version'], 'timing version not locked')
    score = None
    if history_model is not None:
        hist = predict(history_model, candidate['frames']['hand'], raw)
        require(hist['version'] == views['history_version'], 'unmatched timing model')
        score = hist['timing_score']
    else:
        require(views['history_version'] is None, 'missing timing model')
    return dict(time_s=candidate['cutoff_s'], feedback_s=candidate['feedback_time_s'],
                frame_s=candidate['frame_times_s'], frames=candidate['frames'], state56=raw,
                seq=r['feedback_seq'], target=views['target'], reference=ref, error=result['error'],
                actual_tcp=current, base_tcp=endpoint, timing_score=score, options=options,
                calibration=views['tool'], timing_version=views['history_version'])


def preview(folder, snapshot, *, deadline_s, tool, views, options, history_model, length, audit_dir):
    """No dispatch. Recheck externally calibrated frames before any physical use."""
    from .transition import load_candidate
    c = front.verify(snapshot)['config']
    packet = local_input(load_candidate(folder, phase='preclose'), tool=tool, views=views,
                         options=options, history_model=history_model, config=c, length=length)
    out = Path(audit_dir)
    out.mkdir(parents=True, exist_ok=False)
    s = session.observation(out, 0, packet, deadline_s)
    choice = front.choose(snapshot, s)
    a = choice['action']
    pose = None
    if a and a['mode'] == 'refine':
        pose = offset(packet['base_tcp'], a['delta']).tolist()
    report = dict(observation=s, detector_input=views, decision=choice, tcp_preview=pose,
                  dispatched=False, eligible_for_rl=False, original_reference_retired=True)
    session.save(out/'preview.json', report)
    return report


def join(front_folder, snapshot, contact_folder, protocol, *, parent=None):
    """Verify provenance and the same physical closure across both journals.

    A bridge row without a matching front may be a useful standalone pilot;
    it cannot establish end-to-end v3 execution.
    """
    c = front.verify(snapshot)['config']
    ep = session.read(front_folder, c)
    row = journal.read(Path(contact_folder)/'bridge.jsonl', snapshot=parent)
    tr = row['trace']
    proof = tr['input']['proof']
    point = closure.verify_handoff(proof)
    require(ep['source']=='autonomous' and ep['collector']==snapshot['version'] and
            all(row[k] == ep[k] for k in ('episode_id','batch','split','synthetic')) and
            ep['batch'] in c['batches'][ep['split']] and ep['synthetic'] is c['synthetic'],
            'different starts, provenance or policies')
    require(ep['episode_id'] not in snapshot['episodes'] and ep['batch'] not in snapshot['batches'],
            'front training overlap')
    versions = tr['config']['versions']
    require(versions['protocol'] == contact.protocol_id(snapshot['version'], protocol) and
            versions['base'] == c['versions']['base'], 'unbound front')
    require(ep['deadline_s'] == tr['deadline_s'], 'time budget was reset')
    s = ep['initial']
    require(ep['steps'], 'no local execution')
    for i, step in enumerate(ep['steps']):
        r = step['receipt']
        a = front.choose(snapshot, s, checked=True)['action']
        require(a and a == step['proposal'] == r['actual'] and step['propensity'] == 1 and
                r['id'] == ep['episode_id']+'/'+str(i) and r['closed'] is (i == len(ep['steps'])-1)
                and r['accepted'] is True and r['settled'] is True and r['protected'] is False
                and r['assisted'] is False and s['time_s'] <= r['dispatch_s'] <= s['received_s']+c['age_s']
                and r['dispatch_s'] <= r['ack_s'] <= r['end_s'] and
                r['dispatch_s'] <= r['start_s'] < r['end_s'] <= step['after']['time_s'],
                'unmatched front policy or dispatch')
        s = step['after']
    cycle.verify_closure(front_folder, i, step, proof)
    return dict(episode_id=ep['episode_id'], batch=ep['batch'], synthetic=ep['synthetic'],
                front=snapshot['version'], front_seal=digest(ep), posterior_seal=tr['seal'],
                deadline_s=ep['deadline_s'], **point, remaining_s=row['decision']['remaining_s'],
                actual=[leg['receipt']['actual'] for leg in tr['legs']])


def freeze(snapshot, bundle, *, protocol, horizon_s, hold_s, retries):
    """Bind the actual experiment versions and task criteria before evaluation."""
    c = front.verify(snapshot)['config']
    posterior = contact.verify(bundle)
    require(posterior and bundle['front_version'] == snapshot['version'] and
            bundle['protocol'] == protocol and bundle['config']['synthetic'] is c['synthetic'] and
            bundle['config']['versions']['base'] == c['versions']['base'], 'incompatible policies')
    require(number(horizon_s, 'total horizon', 1e-9) == c['horizon_s'] and
            bundle['config']['horizon_s'] <= horizon_s and
            0 < number(hold_s, 'hold duration') < horizon_s and
            type(retries) is int and retries >= 0, 'invalid budget')
    held = sorted(set(c['batches']['eval']) & set(bundle['config']['held_out_batches']))
    require(held and not set(held).intersection(snapshot['batches']), 'no uncontaminated evaluation split')
    result = dict(front=snapshot['version'], contact=posterior['version'], protocol=protocol,
                  synthetic=c['synthetic'], horizon_s=horizon_s, hold_s=hold_s, retries=retries,
                  target='pull_out_lu', batches=held, motion_authorized=False)
    return dict(result, version=digest(result))


def evaluate(frozen, starts):
    """All declared eligible starts stay in the denominator. Outcome can be unknown."""
    require(frozen['version']==digest({k:v for k,v in frozen.items() if k!='version'}), 'freeze changed')
    require(isinstance(starts, list), 'expected starts')
    seen, totals = set(), dict(starts=0, eligible=0, front=0, first_held=0, handoff=0,
                               posterior=0, success=0, failure=0, unknown=0, assisted=0)
    audit = []
    for e in starts:
        keys(e, ('episode_id','batch','synthetic','freeze','eligible','reason','front','first',
                 'handoff','posterior','assisted','correct','out','held_s','elapsed_s','retries','ref'))
        eid = name(e['episode_id'], 'start')
        require(eid not in seen and e['freeze']==frozen['version'] and
                e['synthetic'] is frozen['synthetic'] and e['batch'] in frozen['batches'],
                'duplicate, unregistered batch or mixed versions')
        seen.add(eid)
        totals['starts'] += 1
        name(e['ref'], 'evidence')
        require(all(type(e[k]) is bool for k in ('eligible','front','handoff','posterior')) and
                (not e['posterior'] or e['handoff']), 'execution flags')
        if not e['eligible']:
            audit.append(dict(episode_id=eid, status='excluded', reason=name(e['reason'],'reason')))
            continue
        totals['eligible'] += 1
        require(e['first'] in ('held','empty','not_closed','unknown'), 'first result')
        totals['first_held'] += int(e['first']=='held')
        for k in ('front','handoff','posterior'):
            totals[k] += int(e[k])
        for k in ('correct','out','assisted'):
            require(e[k] is None or type(e[k]) is bool, 'bad result')
        totals['assisted'] += int(e['assisted'] is True)
        limits = []
        for k in ('held_s','elapsed_s','retries'):
            x = e[k]
            if x is not None:
                number(x, k)
                if k == 'retries':
                    require(type(x) is int, 'retry count')
                limits.append(x>=frozen['hold_s'] if k=='held_s' else x<=frozen['horizon_s' if k=='elapsed_s' else k])
            else:
                limits.append(None)
        require(e['held_s'] is None or e['elapsed_s'] is None or e['held_s'] <= e['elapsed_s'],
                'hold longer than episode')
        flags = [None if e['assisted'] is None else not e['assisted'], e['correct'], e['out'], *limits]
        status = 'failure' if False in flags else 'unknown' if None in flags else 'success'
        totals[status] += 1
        audit.append(dict(episode_id=eid, status=status))
    n, ok = totals['eligible'], totals['success']
    return dict(totals=totals, audit=audit, synthetic=frozen['synthetic'], freeze=frozen['version'],
                success_bounds=[ok/n, (ok+totals['unknown'])/n] if n else None)
