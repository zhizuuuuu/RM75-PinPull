"""Bind one local first-close execution to the existing contact transaction.

No controller calls. The owner supplies *all* feedback from the verified idle
baseline, actual gripper ACKs, and a live gate under its own ownership lock.
Use one host monotonic clock throughout. Never sort a regressed stream, fill
missing samples, infer a send from a proposal, or infer a grip from closing.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from threading import RLock

import numpy as np

from ..design import digest, keys, load_json, name, number, require
from ..rl_bridge import closure, journal
from . import cycle, front, session


class HandoffBuffer:
    """Single start. It is also possible to replay two ordered histories once.

    A background reader need not run any of this code on a callback thread.
    The separate owner stop latch and SkillPort dispatch lock remain required.
    """

    def __init__(self, *, episode_id, synthetic, config, first_seq=None):
        require(type(synthetic) is bool, 'missing handoff source')
        require(first_seq is None or type(first_seq) is int and first_seq >= 0, 'invalid baseline')
        self._first_seq = first_seq
        self._origin = dict(episode_id=name(episode_id, 'episode'), synthetic=synthetic)
        self._tracker = closure.ClosureTracker(**config)
        self._packets, self._states, self._acks = {}, {}, []
        self._lock = RLock()
        self._blocked = None
        self._claimed = False

    def stop(self, reason):
        """Latch an interrupted or incomplete start. This does not stop hardware."""
        with self._lock:
            if self._blocked is None:
                self._blocked = str(reason) or 'stopped'
                self._tracker.stop(self._blocked)

    def _check(self):
        require(self._blocked is None, f'handoff blocked: {self._blocked}')

    def _collecting(self):
        self._check()
        require(not self._claimed, 'handoff already claimed')

    def feed(self, snapshot):
        """Accept a RobotSnapshot or a closure.packet projection."""
        with self._lock:
            try:
                self._collecting()
                projected = isinstance(snapshot, dict)
                p = dict(snapshot) if projected else closure.packet(snapshot)
                if not self._packets and self._first_seq is not None:
                    require(p['seq'] == self._first_seq, 'missing verified baseline')
                self._tracker.feed(p)
                self._packets[p['seq']] = p
                if not projected:
                    state = np.array(snapshot.raw_state, copy=True)
                    require(state.shape == (56,) and state.dtype.kind in 'iuf', 'invalid state56')
                    self._states[p['seq']] = state
            except BaseException as exc:
                self.stop(exc)
                raise

    def ack(self, target, ack_s, *, final=False):
        """Record a returned position request. final is explicit, never inferred."""
        with self._lock:
            try:
                self._collecting()
                self._tracker.ack(target, ack_s, final=final)
                self._acks.append((target, ack_s, final))
            except BaseException as exc:
                self.stop(exc)
                raise

    def extend(self, snapshots, acks):
        """Merge two new, nonoverlapping ordered ranges without repair or sorting."""
        with self._lock:
            try:
                self._collecting()
                commands = iter(acks)
                end = object()
                command = next(commands, end)
                for sample in snapshots:
                    stamp = sample['time_s'] if isinstance(sample, dict) else sample.received_at_s
                    while command is not end and command['ack_s'] < stamp:
                        keys(command, ('target', 'ack_s'), ('final',))
                        self.ack(**command)
                        command = next(commands, end)
                    self.feed(sample)
                if command is not end:
                    keys(command, ('target', 'ack_s'), ('final',))
                    self.ack(**command)
                    require(next(commands, end) is end, 'multiple ACKs without feedback')
            except BaseException as exc:
                self.stop(exc)
                raise

    @classmethod
    def from_history(cls, *, episode_id, synthetic, config, snapshots, acks, first_seq=None):
        """Read one complete history, including the opening before local alignment."""
        result = cls(episode_id=episode_id, synthetic=synthetic, config=config, first_seq=first_seq)
        result.extend(snapshots, acks)
        require(result._packets, 'missing feedback history')
        return result

    def _match(self, seq, stamp, x):
        p = self._packets.get(seq)
        require(p and p['time_s'] == stamp and p['opening'] == x[7] and p['speed'] == x[32]
                and p['joint_still'] == bool((x[19:26] == 0).all()),
                'feedback disagrees with handoff history')
        if seq in self._states:
            require(np.array_equal(self._states[seq], x), 'state56 disagrees with handoff history')

    def _front(self, trace):
        """Reconcile the sealed front and each actual command and feedback interval."""
        ep, root = trace.ep, Path(trace.folder)
        collector = front.START if trace.snapshot is None else trace.snapshot['version']
        require(trace.phase == 'closed' and ep['steps']
                and ep['episode_id'] == self._origin['episode_id']
                and ep['synthetic'] is self._origin['synthetic']
                and ep['source'] == 'autonomous' and ep['collector'] == collector,
                'wrong or incomplete front')
        seal = digest(ep)
        saved = load_json(root/'front.json')
        require(not (root/'interrupted.json').exists() and saved.pop('seal') == seal
                and digest(saved) == seal, 'front changed or interrupted')
        first = ep['initial']
        raw = session._read(root/'0000-input.npz', first['ref'])
        self._match(first['seq'], first['feedback_s'], raw['state56'])
        expected = []
        for i, step in enumerate(ep['steps']):
            r = step['receipt']
            require(r['accepted'] is True and r['settled'] is True and r['protected'] is False
                    and r['assisted'] is False and r['closed'] is (i == len(ep['steps'])-1),
                    'unconfirmed front action')
            cmd = session._read(root/f'{i:04d}-commands.npz', r['command_ref'])
            for target, stamp in zip(cmd['gripper'], cmd['gripper_s'], strict=True):
                expected.append((target, stamp, r['closed'] and stamp == r['ack_s']))
            feedback = session._read(root/f'{i:04d}-feedback.npz', r['feedback_ref'])
            for triple in zip(feedback['seq'], feedback['received_s'], feedback['state56'], strict=True):
                self._match(*triple)
        # ACKs before the initial feedback belong to the preceding approach.
        actual = [ack for ack in self._acks if ack[1] >= first['feedback_s']]
        require(expected and actual == expected and actual[-1][-1] is True,
                'unmatched gripper ACK history')
        return seal

    def _rear(self, folder, opening):
        """Check frozen inputs before the bridge can use them, including state identity."""
        obs = opening['observation']
        require(obs['episode_id'] == self._origin['episode_id']
                and obs['synthetic'] is self._origin['synthetic'], 'wrong observation source')
        cutoff = number(opening['cutoff_s'], 'cutoff')
        signals = opening['signals']
        journal._inputs(folder, dict(**self._origin, decision=dict(signals=signals, cutoff_s=cutoff)))
        path = folder/signals['hand']['ref'].split('#')[0]
        with np.load(path, allow_pickle=False) as raw:
            for triple in zip(raw['sequence'], raw['received_at_s'], raw['state56'], strict=True):
                self._match(*triple)

    def _claim(self, trace, folder):
        with self._lock:
            self._collecting()
            self._claimed = True
        require(folder.is_dir() and not (folder/'handoff.json').exists(), 'missing or reused handoff folder')
        return self._front(trace)

    def _retirement(self, trace, proof):
        """Bind the approach ACKs that precede the first local observation."""
        root, ep = Path(trace.folder), trace.ep
        path = root/'retired.json'
        if self._origin['synthetic'] and not path.exists():
            return  # The original synthetic ReplayOwner has no native sidecar.
        retired = load_json(path)
        release = retired['release']
        first = next(iter(self._packets))
        require(session._ref(path) == proof['gate']['controller_ready_ref']
                and retired['front'] == session._ref(root/'front.json')
                and retired['episode_id'] == ep['episode_id'] and retired['first_seq'] == first
                and release['synthetic'] is ep['synthetic'] and release['config'] == ep['config_hash']
                and release['close_target'] == self._acks[-1][0]
                and release['thresholds'] == proof['config'], 'retirement or release mismatch')
        expected = []
        earliest = self._packets[first]['time_s']
        for call in retired['approach_gripper']:
            entered = number(call['entered_s'], 'opening entry', low=earliest)
            earliest = number(call['returned_s'], 'opening ACK', low=entered)
            require(type(call['sent']) is int and call['sent'] == call['mapped'],
                    'incomplete opening return')
            expected.append((call['sent'], earliest, False))
        actual = [ack for ack in self._acks if ack[1] < ep['initial']['feedback_s']]
        require(expected and actual == expected, 'unmatched opening ACK history')

    def _archive(self, trace, seal, folder, proof):
        self._check()
        require(trace.phase == 'retired' and digest(trace.ep) == seal and
                not (Path(trace.folder)/'interrupted.json').exists(), 'front changed or interrupted')
        self._retirement(trace, proof)
        session.save(folder/'handoff.json', proof)
        self._check()

    def archive_only(self, trace, *, folder, gate):
        """For a first pilot without a fitted policy. No skill hook is returned."""
        folder = Path(folder)
        seal = self._claim(trace, folder)
        trace.phase = 'retired'
        with self._lock:
            self._check()
            proof = dict(self._tracker.handoff(**gate), origin=self._origin.copy())
        steps = trace.ep['steps']
        point = cycle.verify_closure(trace.folder, len(steps)-1, steps[-1], proof)
        self._archive(trace, seal, folder, proof)
        return dict(**self._origin, **point, rear_dispatched=False, rear_eligible=False)

    def transfer(self, trace, *, protocol, posterior_config, folder, capture, gate=None):
        """Return cycle.transfer arguments for one SkillPort and runtime.run.

        capture() returns gate, signals, observation, cutoff_s, guard. If the
        estimator itself needs the proof, pass gate explicitly and implement
        capture(proof) returning the other four fields. Use capture.freeze in
        the same existing rear folder. This consumes the buffer even on error.
        """
        folder = Path(folder)
        seal = self._claim(trace, folder)
        provided = deepcopy(gate)

        def opening():
            self._check()
            if provided is None:
                data = deepcopy(capture())
                keys(data, ('gate', 'signals', 'observation', 'cutoff_s', 'guard'))
                evidence = data.pop('gate')
            else:
                evidence = provided
            with self._lock:
                self._check()
                proof = dict(self._tracker.handoff(**evidence), origin=self._origin.copy())
            if provided is not None:
                data = deepcopy(capture(deepcopy(proof)))
            keys(data, ('signals', 'observation', 'cutoff_s', 'guard'))
            self._rear(folder, data)
            return dict(data, proof=proof)

        options = cycle.transfer(trace, protocol=protocol, posterior_config=posterior_config,
                                 capture=opening)
        consume = options['capture']
        used = False

        def once():
            nonlocal used
            with self._lock:
                self._check()
                require(not used, 'handoff consumed')
                used = True
            data = consume()
            self._archive(trace, seal, folder, data['proof'])
            return data

        return dict(options, capture=once)
