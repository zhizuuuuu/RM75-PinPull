"""Deterministic tests of the opt-in camera/feedback gate. No device access."""
from types import SimpleNamespace as NS
from unittest import TestCase, mock
import numpy as np
from client import feedback_window as gate
from client.execution import ExecutionFault
from shared.contract import IMAGE_KEYS


def sample(i):
    return NS(sequence=i, received_at_s=i / 100, raw_state=np.zeros(56))


class FeedbackWindowTests(TestCase):
    def test_first_capture_requires_new_feedback_after_async_stop_ack(self):
        t = [0]
        events = []
        class Controller:
            gripper_inflight = False
            def check_health(self):
                pass
            @property
            def between_chunks_ready(self):
                return t[0] >= 3
            def ready_for_capture(self, after_s):
                packet = 1 if t[0] < 8 else 8
                return packet > after_s
        def read(timeout_s):
            self.assertGreaterEqual(t[0], 8)
            return {k: NS(captured_at_s=t[0]) for k in IMAGE_KEYS}
        def advance(_):
            t[0] += 1
        with mock.patch.object(gate.clock, 'monotonic', side_effect=lambda: t[0]), \
                mock.patch.object(gate.time, 'sleep', side_effect=advance):
            gate.frames_after_ack(Controller(), NS(read_frames=read),
                                  dict(startup_timeout_s=20), events.append, index=0)
        self.assertEqual(events[0]['feedback_after_s'], 3)
        self.assertEqual(events[0]['ready_s'], 8)
        self.assertEqual(min(events[0]['frame_received_s'].values()), 9)

    def setUp(self):
        self.rows = [sample(i) for i in range(1, 101)]

    def read(self, **kwargs):
        return gate.quiet_window(self.rows, after_s=0.0, now=1.0, **kwargs)

    def test_counts_only_the_window_after_ack(self):
        self.assertEqual(self.read()['first_sequence'], 75)
        self.assertIsNone(gate.quiet_window(self.rows, after_s=.75, now=1))
        self.assertIsNone(gate.quiet_window(self.rows, after_s=0, now=1.1))
        self.assertIsNone(gate.quiet_window(self.rows, after_s=0, now=.99))
        self.assertIsNone(gate.quiet_window(self.rows[1::2], after_s=0, now=1))
        self.assertIsNone(gate.quiet_window(self.rows[-12:], after_s=0, now=1))

    def test_orders_gaps_and_state(self):
        for field, value in [('sequence',88), ('received_at_s',.88),
                             ('received_at_s',.80), ('received_at_s',np.nan)]:
            previous = getattr(self.rows[88],field)
            setattr(self.rows[88],field,value)
            self.assertIsNone(self.read())
            setattr(self.rows[88],field,previous)
        for i, val in [(6,.011), (7,1), (19,.001), (25,-.001), (32,1), (14,np.nan)]:
            self.rows[81].raw_state[i]=val
            self.assertIsNone(self.read())
            self.rows[81].raw_state[i]=0
        for row in self.rows[:88]:
            row.received_at_s-=.05
        self.assertIsNone(self.read())

    def test_motion_in_earlier_evidence_cannot_be_hidden(self):
        self.rows[49].raw_state[5] = .02
        self.assertIsNotNone(self.read())
        self.assertIsNone(self.read(include_s=.5))

    def test_extended_window_rejects_a_short_drift_and_sparse_data(self):
        rows = [sample(i) for i in range(1, 151)]
        def extended():
            return gate.quiet_window(rows, after_s=0.0, now=1.50, duration_s=1.25)
        self.assertIsNotNone(extended())
        rows[50].raw_state[3] = .013
        self.assertIsNone(extended())
        self.assertIsNotNone(gate.quiet_window(rows, after_s=0.0, now=1.5))
        rows = [sample(i) for i in range(2, 151, 2)]
        for n,r in enumerate(rows):
            r.sequence = n+1
        self.assertIsNone(extended())

    def simulate(self, bad_camera=False, final=False, all_busy=False, index=2, interblock_s=.25):
        t=[0.0]
        rows=[]
        def sleep(_):
            rows.append(sample(len(rows)+1))
            t[0]=rows[-1].received_at_s
        class Ready:
            between_chunks_ready=True
            def check_health(self):
                pass

            @property
            def gripper_inflight(self):
                return all_busy or .22 <= t[0] < .4
        def read(timeout_s):
            return {k:NS(captured_at_s=0 if bad_camera and i==1 else t[0])
                    for i,k in enumerate(IMAGE_KEYS)}
        limits=dict(max_frame_age_s=.15,max_image_skew_s=.1,max_state_image_skew_s=.1)
        events=[]
        with mock.patch.object(gate.time,'sleep',side_effect=sleep), \
                mock.patch.object(gate.clock,'monotonic',side_effect=lambda: t[0]):
            frames, event=gate.wait_for_frames(Ready(), NS(history=lambda:rows[:]),
                        NS(read_frames=read), limits, events.append, index=index, final=final,
                        interblock_window_s=interblock_s)
        self.assertEqual(events,[event])
        self.assertFalse(event['physical_stop_confirmed'])
        self.assertGreater(event['start_s'],.4)
        expected = .25 if final or index==0 else interblock_s
        self.assertEqual(event['required_duration_s'],expected)
        self.assertGreaterEqual(event['end_s']-event['start_s'],expected)
        for frame in frames.values():
            self.assertGreater(frame.captured_at_s,event['end_s'] + (.2 if final else 0))

    def test_gripper_call_resets_evidence_and_tail_uses_newer_frames(self):
        self.simulate()
        self.simulate(final=True)

    def test_later_blocks_keep_the_same_settling_gate(self):
        for i in (0,1,2,40,99,100):
            with self.subTest(index=i):
                self.simulate(index=i, interblock_s=1.25, final=i==100)

    def test_timeout_on_one_old_camera_or_busy_gripper(self):
        with self.assertRaises(ExecutionFault):
            self.simulate(bad_camera=True)
        with self.assertRaises(ExecutionFault):
            self.simulate(all_busy=True)
