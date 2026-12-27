"""One local rollout and one optional transfer. No SDK or field release.

The owner is responsible for its own stop latch, expiry at dispatch, controller
mapping and exclusivity. A local session never starts or resumes an SFT queue.
"""
from __future__ import annotations
from copy import deepcopy

from ..design import digest, require
from ..rl_bridge import runtime, closure
from . import session, front, contact


def run(folder, *, owner, config, episode_id, batch, split, deadline_s, snapshot=None):
    """Consume new causal inputs until first closure, unsupported choice, or interruption.

    Recording a stop is separate from physically stopping. Owner.execute must
    return the actual request receipt, commands, callback interval and new packet.
    Before the next step the owner must independently validate the new state.
    """
    c = front.config(config)
    require(owner.synthetic is c['synthetic'] and owner.episode == episode_id and
            digest(owner.config) == digest(c), 'unmatched executor identity')
    if not c['synthetic']:
        require(digest(owner.release) in runtime.FIELD_RELEASES, 'no accepted field release')
    require(split == 'train' or snapshot is not None, 'no initial collection on held-out starts')
    if snapshot:
        front.verify(snapshot)
        require(episode_id not in snapshot['episodes'] and batch not in snapshot['batches'],
                'reused batch or episode')
    trace = None
    try:
        packet = owner.capture()
        trace = session.Session(folder, c, episode_id=episode_id, batch=batch, split=split,
                                deadline_s=deadline_s, source='autonomous',
                                initial=packet, snapshot=snapshot)
        while trace.phase == 'ready':
            item = trace.propose()
            require(item['proposal'] is not None, 'no supported action')
            owner.check_latch()
            require(trace.current['time_s'] <= owner.clock() <= item['expires_s'], 'stale local input')
            actual = owner.execute(deepcopy(item))
            trace.record(*actual)
            owner.check_latch()
        require(trace.phase == 'closed', 'no first closure')
        owner.retire()
        owner.check_latch()
        return trace
    except BaseException as exc:
        try:
            owner.abort()
        finally:
            if trace is not None:
                trace.interrupt(type(exc).__name__)
        raise


def transfer(trace, *, protocol, capture, posterior_config):
    """Wrap the original SkillPort capture hook. Check before first skill dispatch.

    A session can surrender control once. Never substitute a retrospective label for
    the independent at-decision sensor evidence checked by runtime.run.
    """
    require(trace.phase=='closed' and trace.snapshot is not None, 'no transferable local policy')
    local = trace.ep
    s = front.verify(trace.snapshot)
    v = posterior_config['versions']
    require(v['protocol']==contact.protocol_id(s['version'], protocol) and
            v['base']==trace.c['versions']['base'] and
            posterior_config['synthetic'] is local['synthetic'], 'unbound contact policy')
    trace.phase='retired'
    used = False

    def one_capture():
        nonlocal used
        require(not used, 'handoff consumed')
        used = True
        opening = capture()
        proof = opening['proof']
        require(proof['origin']==dict(episode_id=local['episode_id'],synthetic=local['synthetic']),
                'different episode')
        status = closure.verify_handoff(proof)
        last = local['steps'][-1]
        verify_closure(trace.folder, len(local['steps'])-1, last, proof)
        require(status['ready_s'] <= opening['cutoff_s'] < local['deadline_s'], 'no remaining budget')
        return opening
    return dict(capture=one_capture, deadline_s=local['deadline_s'], episode_id=local['episode_id'],
                split=local['split'], batch=local['batch'])


def verify_closure(folder, i, step, proof):
    from pathlib import Path
    point = closure.verify_handoff(proof)
    r, s = step['receipt'], step['after']
    require(r['actual']['mode']=='close' and r['ack_s'] <= point['closure_s'] <= r['end_s']
            and s['time_s'] <= point['ready_s'], 'incompatible handoff time')
    acks = [e for e in proof['events'] if 'ack_s' in e]
    command = session._read(Path(folder)/f'{i:04d}-commands.npz', r['command_ref'])
    require(acks and acks[-1]['target'] == command['gripper'][-1] and
            acks[-1]['ack_s']==r['ack_s'], 'closure target or ack mismatch')
    byseq = {e['seq']:e for e in proof['events'] if 'seq' in e}
    fb = session._read(Path(folder)/f'{i:04d}-feedback.npz', r['feedback_ref'])
    for seq, at, x in zip(fb['seq'], fb['received_s'], fb['state56']):
        require(seq in byseq and byseq[seq]['time_s'] == at and byseq[seq]['opening'] == x[7],
                'closure trajectory mismatch')
    require(s['seq']==int(fb['seq'][-1]) and s['opening']==float(fb['state56'][-1,7]),
            'handoff callback mismatch')
    return point
