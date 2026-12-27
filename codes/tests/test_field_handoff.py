"""All local fixtures. No hardware imports, field releases or acquired episodes."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from pinexp.design import load_json
from pinexp.rl_bridge import closure, runtime
from pinexp.v3 import cycle, flow, session
from pinexp.v3.field_handoff import HandoffBuffer
from tests import test_v3_front as local
from tests.test_bridge_capture import capture as freeze_toy, packets
from tests.test_bridge_closure import synthetic_proof
from tests.test_bridge_port import bind
from tests.test_bridge_runtime import ToyPort, inputs
from tests.test_v3_contact import make_config
from tests.test_v3_flow import PROTOCOL, ReplayOwner


def history(toy):
    """Use one synthetic feedback stream for the tracker and both archives."""
    events = toy.opening['proof']['events']
    states = packets(toy)[1]
    for s, e in zip(states, (e for e in events if 'seq' in e), strict=True):
        s.arm_mode = e['arm_mode']
        s.plus_status = SimpleNamespace(**{k: e[k] for k in
                                          ('system', 'online_code', 'dof_error', 'dof_state')})
    return states, [e for e in events if 'ack_s' in e]


class Tape(ReplayOwner):
    """Match this fixture's measured wrench and gripper speed to the toy bridge."""
    def _input(self, s):
        packet = super()._input(s)
        packet['state56'][13] = 1
        return packet

    def execute(self, item):
        receipt, commands, fb, packet = super().execute(item)
        fb['state56'][:, 13] = 1
        if receipt['closed']:
            fb['state56'][:2, 32] = 1
        return receipt, commands, fb, packet


def fixture(root, c, snap, tape):
    toy = ToyPort('handoff', .8)
    owner = Tape(tape, c, toy.episode)
    trace = cycle.run(root/'front', owner=owner, config=c, episode_id=toy.episode,
                      batch='train-0', split='train', deadline_s=6.25, snapshot=snap)
    assert owner.retired and not owner.aborted
    cfg = make_config(snap['version'], PROTOCOL)
    rear = root/'rear'
    rear.mkdir()
    proof = toy.opening['proof']
    kwargs = dict(episode_id=toy.episode, synthetic=True, config=proof['config'])
    return toy, trace, rear, cfg, kwargs


class BufferTests(unittest.TestCase):
    def setUp(self):
        self.proof = synthetic_proof()
        self.kw = dict(episode_id='one', synthetic=True, config=self.proof['config'])
        self.rows = [e for e in self.proof['events'] if 'seq' in e]
        self.acks = [e for e in self.proof['events'] if 'ack_s' in e]

    def test_stop_or_discontinuous_history_latches(self):
        for what in ('dropped', 'regression', 'tie', 'ack-regression', 'missing',
                     'mode', 'status', 'malformed', 'reopened', 'bad-type'):
            b = HandoffBuffer(**self.kw)
            rows, acks = deepcopy((self.rows, self.acks))
            if what == 'dropped':
                del rows[4]
            if what == 'regression':
                rows[9], rows[10] = rows[10], rows[9]
            if what == 'tie':
                acks[1]['ack_s'] = rows[6]['time_s']
            if what == 'ack-regression':
                acks.reverse()
            if what == 'missing':
                del acks[0]
            if what == 'mode':
                rows[6]['arm_mode'] = 9
            if what == 'status':
                rows[8]['dof_error'] = 1
            if what == 'malformed':
                del rows[11]['speed']
            if what == 'reopened':
                rows[-1]['opening'] = 9
            if what == 'bad-type':
                rows[1]['time_s'] = None
            with self.subTest(what=what):
                with self.assertRaises((TypeError, ValueError)):
                    b.extend(rows, acks)
                with self.assertRaisesRegex(ValueError, 'blocked'):
                    b.feed(self.rows[0])
        b = HandoffBuffer(**self.kw)
        b.stop('takeover')
        with self.assertRaisesRegex(ValueError, 'takeover'):
            b.ack(1, .1)

    def test_invalid_source_and_empty_history(self):
        with self.assertRaises(ValueError):
            HandoffBuffer(**dict(self.kw, synthetic=1))
        with self.assertRaises(ValueError):
            HandoffBuffer.from_history(**self.kw, snapshots=[], acks=[])
        with self.assertRaisesRegex(ValueError, 'baseline'):
            HandoffBuffer.from_history(**self.kw, snapshots=self.rows, acks=self.acks, first_seq=2)


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        td = TemporaryDirectory()
        cls.addClassCleanup(td.cleanup)
        cls.c = local.config()
        paths = local.batch(Path(td.name), cls.c)
        cls.snap = session.fit(cls.c, paths)['snapshot']
        cls.tape = paths[5]

    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.toy, self.trace, self.rear, self.cfg, self.kw = fixture(
            self.root, self.c, self.snap, self.tape)
        self.rows, self.acks = history(self.toy)
        self.proof = deepcopy(self.toy.opening['proof'])

    def buffer(self, **overrides):
        args = dict(self.kw, snapshots=iter(self.rows), acks=iter(self.acks))
        return HandoffBuffer.from_history(**(args | overrides))

    def capture(self, proof=None):
        _, self.toy.opening['signals'] = freeze_toy(self.toy, self.rear)
        out = deepcopy(self.toy.opening)
        evidence = out.pop('proof')
        if proof is None:
            out['gate'] = evidence['gate']
        else:
            self.assertEqual(proof, self.proof)
            proof['origin']['episode_id'] = 'mutated-by-caller'
        return out

    def transfer(self, b, **overrides):
        options = dict(protocol=PROTOCOL, posterior_config=self.cfg, folder=self.rear,
                       capture=self.capture)
        return b.transfer(self.trace, **(options | overrides))

    def test_full_history_to_skill_and_replay(self):
        b = self.buffer()
        self.rows[8].raw_state[7] = 400
        opts = inputs(self.toy)
        transfer = self.transfer(b)
        self.toy.capture = transfer.pop('capture')
        opts.update(transfer, config=self.cfg)
        opts['release']['versions'] = self.cfg['versions']
        aborts = bind(self.toy, opts)
        raw = runtime.run(self.rear/'bridge.jsonl', **opts)
        proof = load_json(self.rear/'handoff.json')
        self.assertEqual(proof, self.proof)
        self.assertEqual(proof, raw['trace']['input']['proof'])
        self.assertEqual(self.trace.phase, 'retired')
        joined = flow.join(self.trace.folder, self.snap, self.rear, PROTOCOL)
        self.assertEqual(joined['closure_s'], .18)
        self.assertEqual(joined['ready_s'], .32)
        self.assertEqual(joined['deadline_s'], 6.25)
        self.assertEqual(joined['actual'], [self.toy.commands[0]['action']])
        self.assertEqual(aborts, [])
        with self.assertRaises(ValueError):
            self.toy.capture()
        with self.assertRaises(ValueError):
            self.transfer(b)

    def test_incremental_projection_and_proof_based_capture(self):
        b = HandoffBuffer(**self.kw)
        b.feed(self.rows[0])
        b.ack(**self.acks[0])
        b.extend(map(closure.packet, self.rows[1:7]), self.acks[1:])
        b.extend(map(closure.packet, self.rows[7:]), ())
        take = self.transfer(b, gate=self.proof['gate'])['capture']
        self.assertEqual(take()['proof'], self.proof)

    def test_mismatched_ack_and_unconfirmed_final(self):
        for field, value in (('ack_s', .131), ('final', False)):
            with self.subTest(field=field):
                acks = deepcopy(self.acks)
                acks[1][field] = value
                b = self.buffer(acks=acks)
                with self.assertRaisesRegex(ValueError, 'ACK'):
                    self.transfer(b)
                with self.assertRaises(ValueError):
                    self.transfer(b)

    def test_unrecorded_intermediate_ack(self):
        # Even a no-op target that the closure tracker can settle must be recorded.
        self.acks[0]['ack_s'] = .001
        self.acks.insert(1, dict(target=101, ack_s=.065, final=False))
        self.rows[1].received_at_s, self.rows[2].received_at_s = .005, .02
        self.rows[6].received_at_s = .121
        for s in self.rows[1:3]:
            s.raw_state[7], s.raw_state[32], s.plus_status.dof_state = 101, 0, 2
        buffer = self.buffer()
        with self.assertRaisesRegex(ValueError, 'unmatched gripper ACK'):
            self.transfer(buffer)

    def test_pilot_can_archive_but_cannot_transfer(self):
        owner = Tape(self.tape, self.c, self.toy.episode)
        pilot = session.Session(self.root/'pilot', self.c, episode_id=owner.episode,
                                source='autonomous', batch='f0', split='train', deadline_s=6.25,
                                initial=owner.capture())
        for draw in (1, 0):
            pilot.record(*owner.execute(pilot.propose(draw=draw)))
        owner.retire()
        self.trace = pilot
        with self.assertRaisesRegex(ValueError, 'no transferable'):
            self.transfer(self.buffer())
        result = self.buffer().archive_only(pilot, gate=self.proof['gate'], folder=self.rear)
        self.assertFalse(result['rear_dispatched'] or result['rear_eligible'])
        self.assertEqual(result['closure_s'], .18)
        self.assertEqual(load_json(self.rear/'handoff.json'), self.proof)
        self.assertEqual(pilot.phase, 'retired')
        self.assertFalse((self.rear/'bridge.jsonl').exists())

    def retirement_gate(self, returned_s):
        path = self.trace.folder/'retired.json'
        release = dict(synthetic=True, thresholds=self.proof['config'],
                       close_target=1, config=self.trace.ep['config_hash'])
        call = dict(mapped=101, sent=101, entered_s=.002, returned_s=returned_s)
        session.save(path, dict(episode_id=self.toy.episode, first_seq=1,
                                release=release, approach_gripper=[call],
                                front=session._ref(self.trace.folder/'front.json')))
        return dict(self.proof['gate'], controller_ready_ref=session._ref(path))

    def test_opening_native_record(self):
        gate = self.retirement_gate(.01)
        point = self.buffer().archive_only(self.trace, gate=gate, folder=self.rear)
        self.assertEqual(point['controller_ready_ref'], gate['controller_ready_ref'])

    def test_unmatched_opening_native_record(self):
        gate = self.retirement_gate(.011)
        with self.assertRaisesRegex(ValueError, 'opening ACK history'):
            self.buffer().archive_only(self.trace, gate=gate, folder=self.rear)
        self.assertFalse((self.rear/'handoff.json').exists())

    def test_wrong_controller_ref(self):
        self.retirement_gate(.01)
        with self.assertRaisesRegex(ValueError, 'retirement'):
            self.buffer().archive_only(self.trace, gate=self.proof['gate'], folder=self.rear)
        self.assertFalse((self.rear/'handoff.json').exists())

    def test_mismatch_in_earlier_nonclosing_step(self):
        for field, value in ((32, -1), (19, .01), (13, 2)):
            states = deepcopy(self.rows)
            states[4].raw_state[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.transfer(self.buffer(snapshots=states))
        with self.assertRaisesRegex(ValueError, 'wrong or incomplete'):
            self.transfer(self.buffer(episode_id='another'))
        self.trace.interrupt('takeover')
        with self.assertRaises(ValueError):
            self.transfer(self.buffer())

    def test_missing_last_rest_packet(self):
        take = self.transfer(self.buffer(snapshots=self.rows[:-1]))['capture']
        with self.assertRaisesRegex(ValueError, 'idle'):
            take()
        self.assertFalse((self.rear/'handoff.json').exists())
        with self.assertRaises(ValueError):
            take()

    def test_stop_during_capture(self):
        b = self.buffer()

        def interrupted():
            b.stop('interrupted')
            return self.capture()

        take = self.transfer(b, capture=interrupted)['capture']
        with self.assertRaisesRegex(ValueError, 'interrupted'):
            take()
        self.assertFalse((self.rear/'handoff.json').exists())

    def test_frozen_but_wrong_postclose_state(self):
        b = self.buffer()
        self.toy.opening['proof']['events'][-1]['opening'] = 3
        with self.assertRaisesRegex(ValueError, 'feedback disagrees'):
            self.transfer(b)['capture']()
        self.assertFalse((self.rear/'handoff.json').exists())

    def test_unsupported_gate_and_reuse(self):
        self.toy.opening['proof']['gate']['at_target'] = False
        take = self.transfer(self.buffer())['capture']
        with self.assertRaisesRegex(ValueError, 'visual'):
            take()
        with self.assertRaises(ValueError):
            take()
        self.assertFalse((self.rear/'handoff.json').exists())

    def test_no_replacement_and_deadline(self):
        folder = self.root/'old'
        folder.mkdir()
        session.save(folder/'handoff.json', dict(old=True))
        with self.assertRaises(ValueError):
            self.transfer(self.buffer(), folder=folder)
        self.assertEqual(load_json(folder/'handoff.json'), dict(old=True))
        self.toy.opening['cutoff_s'] = 6.25
        with self.assertRaisesRegex(ValueError, 'budget'):
            self.transfer(self.buffer())['capture']()
        self.assertFalse((self.rear/'handoff.json').exists())

    def test_failed_capture_does_not_retry(self):
        def fail():
            raise TimeoutError('capture lost')
        b = self.buffer()
        take = self.transfer(b, capture=fail)['capture']
        with self.assertRaises(TimeoutError):
            take()
        with self.assertRaises(ValueError):
            take()
        with self.assertRaises(ValueError):
            self.transfer(b)
        self.assertEqual(self.toy.commands, [])


if __name__ == '__main__':
    unittest.main()
