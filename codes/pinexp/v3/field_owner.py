"""Local RGB-D execution/evidence owner. Never opens devices or starts a worker.

Use with cycle.run only after the separate synchronized approach reaches a
verified idle endpoint. The owner's folder must be the exact new Session path.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ..design import digest, load_json, name, require
from ..rl_bridge import runtime
from . import session
from .field_controller import LocalChannel, local_chunk, expected_tick
from .field_handoff import HandoffBuffer
from .field_input import FieldInput, verify_input


class FieldOwner:
    def __init__(self, folder, *, channel, source, rig, availability):
        require(type(channel) is LocalChannel and type(source) is FieldInput
                and channel.controller is not None, 'unbound local candidate')
        self.folder = Path(folder)
        self.episode, self.synthetic = channel.episode, channel.synthetic
        self.config, self.release = deepcopy(channel.config), deepcopy(channel.release)
        require(not self.folder.exists() and source.episode == self.episode and
                digest(self.config) == digest(source.config) and
                (not self.synthetic or ('bench' not in self.folder.resolve().parts and
                                         getattr(rig, 'synthetic', None) is True)),
                'unmatched sensor, folder or protocol')
        self.channel, self.source, self.rig = channel, source, rig
        self._availability = availability
        self.phase = 'new'
        self._i = self._last_ack = 0
        self._last_seq = self._active = self._packet = None
        self._buffer = HandoffBuffer(episode_id=self.episode, synthetic=self.synthetic,
                                     config=channel.thresholds)

    clock = staticmethod(perf_counter)

    def check_latch(self):
        self.channel.check()
        require(self.phase != 'aborted', 'aborted local owner')

    def _history(self, end):
        """Recover every callback, including time spent saving and predicting."""
        ch = self.channel
        first = ch.first_seq if self._last_seq is None else self._last_seq+1
        rows = [s for s in ch.controller.robot.state_buffer.history() if first <= s.sequence <= end]
        require(rows and rows[0].sequence == first and rows[-1].sequence == end,
                'missing feedback history')
        acks = [dict(target=g['sent'], ack_s=g['returned_s'], final=i >= ch.first_grip)
                for i, g in enumerate(ch.grips) if i >= self._last_ack]
        self._buffer.extend(rows, acks)
        if self._last_seq is None:
            require(float(rows[-1].raw_state[7]-rows[0].raw_state[7]) >=
                    ch.thresholds['min_open_counts'], 'no verified approach opening')
        self._last_ack, self._last_seq = len(ch.grips), end
        return rows

    def _observe(self, earliest=0., *, terminal=False):
        self.check_latch()
        ch = self.channel
        ch.idle()
        frames = self.rig.read_frames(timeout_s=max(0., ch.deadline-self.clock()))
        self.check_latch()
        snap = ch.controller.freeze_for_observation()
        ch._idle_sample(snap)
        if self._active is not None and ch.action['mode'] != 'refine':
            ch.stationary_since(self._sample, snap, check_opening=not terminal)
        rows = self._history(snap.sequence)
        require(np.array_equal(rows[-1].raw_state, snap.raw_state) and
                rows[-1].received_at_s == snap.received_at_s, 'changed callback')
        if terminal:
            options = []
        else:
            decision = self._availability(frames, snap)
            require(decision['at_target'] is True and decision['seq'] == snap.sequence,
                    'no local target evidence')
            self._target = name(decision['ref'], 'target evidence')
            options = decision['options']
        packet = self.source.build(frames, snap, wrist=self.rig.wrist_tap, options=options,
                                   deadline_s=ch.deadline, terminal=terminal, not_before_s=earliest)
        self.check_latch()
        self._sample, self._packet = snap, packet
        return packet, rows

    def capture(self):
        require(self.phase == 'new', 'local start consumed')
        self.phase = 'capturing'
        self.channel.claim()
        packet, _ = self._observe()
        self.phase = 'ready'
        return packet

    def _file(self, suffix):
        return self.folder/f'{self._i:04d}-{suffix}'

    def _native(self):
        ch = self.channel
        return dict(id=self._active, proposal=ch.action, synthetic=self.synthetic,
                    joints=deepcopy(ch.joints), gripper=deepcopy(ch.grips[ch.first_grip:]),
                    waypoint_ticks=ch.nodes, schedule=None if ch.plan is None else ch.plan.tolist())

    def _authorize(self, item):
        packet = self._packet
        p = self._file('input.npz')
        start = load_json(self.folder/'start.json')
        require(start['episode_id'] == self.episode and start['config_hash'] == digest(self.config)
                and start['deadline_s'] == self.channel.deadline and start['synthetic'] is self.synthetic
                and start['source'] == 'autonomous', 'wrong local session')
        require(item['id'] == f'{self.episode}/{self._i}' and
                digest(load_json(self._file('proposal.json'))) == digest(item) and
                session._ref(p) == item['input_ref'] and
                item['proposal'] in packet['options'], 'proposal, input or candidate changed')
        expires = min(self.channel.deadline,
                      min(packet['feedback_s'], *packet['frame_s'].values())+self.config['age_s'])
        require(item['expires_s'] == expires and packet['time_s'] <= self.clock() <= expires,
                'invalid dispatch window')
        raw = session._read(p, item['input_ref'])
        require(int(raw['seq']) == self._sample.sequence and
                np.array_equal(raw['state56'], self._sample.raw_state) and
                np.array_equal(raw['reference'], packet['reference']), 'changed frozen reference')
        session.save(self._file('binding.json'), dict(intent=digest(item), release=digest(self.release),
                     source=session._ref(self.source.last_evidence), target=self._target,
                     close_target=self.channel.close_target if item['proposal']['mode']=='close' else None))

    def execute(self, item):
        require(self.phase == 'ready', 'no pending local observation')
        self.phase = 'executing'
        self._authorize(item)
        self._active = item['id']
        ch = self.channel
        a = item['proposal']
        closed = a['mode'] == 'close'
        dispatch, ack = ch.begin(item, self._sample, self._packet['reference'], self.source.last_response_s)
        # Preserve the returned targets even when a later camera or callback fails.
        native = self._native()
        session.save(self._file('native.json'), native)
        ch.settle(ack)
        after, rows = self._observe(ack, terminal=closed)
        interval = [r for r in rows if r.received_at_s >= dispatch]
        require(len(interval) >= 2 and interval[-1].received_at_s > ack, 'no measured interval')
        fb = dict(seq=np.array([r.sequence for r in interval], dtype=np.int64),
                  received_s=np.array([r.received_at_s for r in interval]),
                  state56=np.stack([r.raw_state for r in interval]))
        commands = _commands(native)
        receipt = dict(id=item['id'], dispatch_s=dispatch, ack_s=ack, actual=deepcopy(ch.action),
                       first_seq=interval[0].sequence, last_seq=interval[-1].sequence,
                       start_s=interval[0].received_at_s, end_s=interval[-1].received_at_s,
                       accepted=True, settled=True, protected=False, assisted=False, closed=closed)
        self._i += 1
        self._active = None
        self.phase = 'closed' if closed else 'ready'
        return receipt, commands, fb, after

    def retire(self):
        require(self.phase == 'closed', 'no first closure')
        self.channel.retire(self._sample)
        self.phase = 'retired'
        session.save(self.folder/'retired.json', dict(episode_id=self.episode, release=self.release,
                     controller_profile=self.channel.profile,
                     approach_cut=self.channel.cut, first_seq=self.channel.first_seq,
                     approach_gripper=self.channel.grips[:self.channel.first_grip],
                     native_refs=[session._ref(self.folder/f'{i:04d}-native.json') for i in range(self._i)],
                     binding_refs=[session._ref(self.folder/f'{i:04d}-binding.json') for i in range(self._i)],
                     terminal_input=session._ref(self.source.last_evidence),
                     front=session._ref(self.folder/'front.json')))

    def handoff(self, *, visual_s, closure_ref, at_target):
        """Claim the verified endpoint once. Caller supplies independent visual evidence."""
        require(self.phase == 'retired' and self.channel.mode == 'retired', 'no unused endpoint')
        self.phase = 'claimed'
        ch = self.channel
        c = ch.controller
        try:
            self.check_latch()
            with c._submit_lock, c._condition:
                ch.idle()
                require(c._observation is None and c._playback is None, 'controller not retired')
                last = c._read_state()
                ch._idle_sample(last, self._sample.raw_state[7])
                ready = self.clock()
            ch.stationary_since(self._sample, last)
            if last.sequence != self._last_seq:
                self._history(last.sequence)
            gate = dict(ready_s=ready, controller_ready_ref=session._ref(self.folder/'retired.json'),
                        closure_ref=closure_ref, visual_s=visual_s, ready=True, pending=False,
                        protected=False, assisted=False, at_target=at_target)
            self.check_latch()
            return self._buffer, gate
        except BaseException:
            self.abort()
            raise

    def abort(self):
        if self.phase == 'aborted':
            return
        self.phase = 'aborted'
        self.channel.abort()
        self._buffer.stop('interrupted')
        if self._active is not None:
            session.save(self._file('interrupted-native.json'), self._native())
        # The immediate record may contain a pending call. Preserve it and
        # append a separate result only after the original workers have joined.
        self.finish_abort()

    def finish_abort(self):
        require(self.phase == 'aborted', 'no interrupted execution')
        c = self.channel.controller
        status = c.stop()
        require(c.shutdown_complete, 'controller worker still in flight')
        if self.folder.is_dir() and (self.folder/'start.json').exists():
            session.save(self.folder/'shutdown.json', dict(
                status=status, physical_stop_confirmed=False,
                final_native=self._native() if self._active else None))


def _commands(native):
    a, joints, grips = native['proposal'], native['joints'], native['gripper']
    out = dict(id=native['id'], mode=a['mode'], delta=a['delta'],
               joints_deg=np.array([j['target'] for j in joints], dtype=float).reshape(-1,7),
               returned_s=np.array([j['returned_s'] for j in joints], dtype=float),
               gripper=np.array([g['sent'] for g in grips], dtype=int),
               gripper_s=np.array([g['returned_s'] for g in grips], dtype=float))
    if joints:
        out['planned_joints_deg'] = np.array([j['planned_deg'] for j in joints])
    return out


def verify_run(folder, evidence_dir, config):
    """Offline check, including all linked native calls. Does not label a grasp."""
    root = Path(folder)
    ep = session.read(root, config)
    retired = load_json(root/'retired.json')
    release = retired['release']
    require(retired['front'] == session._ref(root/'front.json') and
            release['config'] == digest(config) and release['synthetic'] is config['synthetic']
            and retired['episode_id'] == ep['episode_id'], 'changed retirement')
    require(config['synthetic'] or (digest(release) in runtime.FIELD_RELEASES and
            config['versions']['controller']==digest(dict(
                implementation=release['implementation'],profile=retired['controller_profile']))),
            'unreleased candidate')
    states = [ep['initial']] + [s['after'] for s in ep['steps']]
    for i, state in enumerate(states):
        sidecar = Path(evidence_dir)/f'{i:04d}.json'
        p = root/f'{i:04d}-input.npz'
        require(digest(verify_input(sidecar, p, config, episode_id=ep['episode_id'])) == digest(state),
                'changed sensor or VLA record')
        if i == len(ep['steps']):
            require(retired['terminal_input'] == session._ref(sidecar), 'terminal provenance')
            break
        require(retired['native_refs'][i] == session._ref(root/f'{i:04d}-native.json') and
                retired['binding_refs'][i] == session._ref(root/f'{i:04d}-binding.json'),
                'native record changed')
        binding = load_json(root/f'{i:04d}-binding.json')
        item = load_json(root/f'{i:04d}-proposal.json')
        require(binding['release'] == digest(release) and binding['intent'] == digest(item)
                and binding['source'] == session._ref(sidecar), 'changed local binding')
        native = load_json(root/f'{i:04d}-native.json')
        r = ep['steps'][i]['receipt']
        cmd = session._read(root/f'{i:04d}-commands.npz', r['command_ref'])
        check = _commands(native)
        require(native['synthetic'] is config['synthetic'] and set(check) == set(cmd) and
                all(np.array_equal(cmd[k], v) for k,v in check.items()), 'native trace mismatch')
        calls = native['joints']+native['gripper']
        if calls:
            require(calls[0]['entered_s'] == r['dispatch_s'] and calls[-1]['returned_s'] == r['ack_s']
                    and all(r['dispatch_s'] <= row['entered_s'] <= row['returned_s'] <= r['ack_s']
                            for row in calls), 'unmatched SDK times')
        if native['joints']:
            raw = session._read(p, state['ref'])
            n = len(raw['reference'])
            expected = local_chunk(raw['reference'], item['proposal']['delta'], state['opening'])[:n,:7]
            waypoint = np.asarray(native['waypoint_ticks'])
            require(waypoint.shape==(n,) and waypoint.dtype.kind in 'iu' and waypoint[0]>0
                    and (np.diff(waypoint)>0).all() and waypoint[-1] == len(native['schedule'])-1
                    and np.array_equal(np.asarray(native['schedule'])[waypoint], expected),
                    'native plan does not implement committed reference')
            schedule = np.asarray(native['schedule'])
            cfg = SimpleNamespace(**retired['controller_profile'])
            fb = session._read(root/f'{i:04d}-feedback.npz',r['feedback_ref'])
            prev = None
            for j in native['joints']:
                seq = j['input_seq']
                require(state['seq'] <= seq < r['last_seq'] and
                        state['feedback_s'] <= j['feedback_s'] <= j['entered_s'] and
                        np.array_equal(j['planned_deg'], expected_tick(schedule, prev, j, cfg)),
                        'pre-call feedback or plan mismatch')
                if seq >= r['first_seq']:
                    ix = seq-r['first_seq']
                    require(fb['received_s'][ix] == j['feedback_s'] and
                            np.array_equal(j['measured_deg'],fb['state56'][ix,:7]),
                            'foreign joint feedback')
                prev = j
            ticks = [j['tick'] for j in native['joints']]
            require(ticks[0]==0 and ticks[-1]==len(native['schedule'])-1 and
                    all(b-a in (0,1) for a,b in zip(ticks,ticks[1:])) and
                    all(np.array_equal(j['adapter_float32_deg'], np.float32(j['target']))
                        for j in native['joints']), 'changed arm trace')
        if native['gripper']:
            g, = native['gripper']
            require(g['requested'] == g['mapped'] == g['sent'] ==
                    binding['close_target'] == release['close_target'], 'changed close')
    return ep
