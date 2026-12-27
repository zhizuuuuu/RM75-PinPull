"""No live SDK, network or device. Exercise actual arrival bookkeeping."""
import unittest
from dataclasses import replace

from client.coordinated import CoordinatedBlock
from client.execution import ExecutionConfig, ExecutionFault
from client.robot_io import PlusStatus
from tests.test_joint_feedback import sample
from tests.test_coordinated import actions, profile


def packet(i, grip, mode=2, speed=0):
    p = replace(sample(i, i/100.), arm_mode=0, plus_status=PlusStatus(0, mode, 0, 0))
    raw = p.raw_state.copy()
    raw[7], raw[32] = grip, speed
    return replace(p, raw_state=raw, grip_idle_since=1 if mode == 2 and not speed else None)


def block(start=40, target=42, previous=None, *, anchored=True, merge=True, following=None):
    cfg = ExecutionConfig.from_mapping(profile())
    a = actions()
    a[:, :7] = 10.
    a[:, 7] = target
    if following is not None:
        a[1:, 7] = following
    live = packet(31, start)
    return CoordinatedBlock(a, packet(10, start), live, cfg, .31, merge_one_count=merge,
                            anchor=live if anchored else None, settled_grip=previous)


def waypoint(b, start=40, first=32):
    for i in range(first, first+15):
        p = packet(i, start)
        q, g = b.next_target(p, p.received_at_s)
        b.joint_returned(p.received_at_s+.001, p)
        if g is not None:
            return g, i
    raise AssertionError('expected waypoint')


class SettledGrip(unittest.TestCase):
    def test_reuse_only_after_motion_then_unchanged_reading(self):
        prior = block(29, 42.085)
        g, i = waypoint(prior, 29)
        self.assertTrue(g.send)
        prior.acknowledged(42, i/100.+.005)
        self.assertIsNone(prior.settled_grip)
        for p in (packet(i+1, 31, 0, 8), packet(i+2, 40), packet(i+7, 40)):
            prior.next_target(p, p.received_at_s)
        self.assertEqual(prior.settled_grip, (42, 40, 1))
        b = block(previous=prior.settled_grip, target=41.912, following=42.61)
        skipped, i = waypoint(b)
        self.assertFalse(skipped.send)
        self.assertEqual(b.merged_gripper_steps[0]['reason'], 'settled_repeat')
        self.assertEqual((b.grip_replies, b.grip_requests, b.grip_results, b.grip_actual), (0, 0, [], 40))
        fresh, _ = waypoint(b, first=i+1)
        self.assertTrue(fresh.send)
        self.assertEqual(fresh.target, 43)
        self.assertIsNone(b.settled_grip)

    def test_new_request_and_unlinked_observations_cannot_use_old_reading(self):
        for b in (block(), block(previous=(43, 40, 1)), block(anchored=False),
                  block(previous=(42, 40, 1), merge=False)):
            g, i = waypoint(b)
            self.assertTrue(g.send)
            b.acknowledged(42, i/100.+.001)
            for j in (i+1, i+10):
                b.next_target(packet(j, 40), j/100.)
            self.assertIsNone(b.settled_grip)
            with self.assertRaisesRegex(ExecutionFault, 'position not reached'):
                b.next_target(packet(i+205, 40), (i+205)/100.)

    def test_mismatch_motion_or_force_stop_cannot_skip(self):
        with self.assertRaisesRegex(ExecutionFault, 'changed since'):
            block(start=39, previous=(42, 40, 1))
        for p in (packet(32, 39), packet(32, 40, 3), packet(32, 40, 0, 1)):
            with self.assertRaises(ExecutionFault):
                block(previous=(42, 40, 1)).next_target(p, .32)

    def test_motion_or_changed_position_breaks_the_continuous_reading(self):
        from client.robot_io import RM75StateBuffer
        from tests.test_sync_trial import sample as feedback
        buf = RM75StateBuffer(verify_plus=True)
        got = []
        for mode, pos, speed in [(2,40,0),(2,40,0),(0,40,0),(2,40,0),(2,41,0),
                                 (2,40,0),(2,40,1),(2,40,0)]:
            data = feedback(mode)
            data['plus_state_info']['pos'][0] = pos
            data['plus_state_info']['speed'][0] = speed
            buf.callback(data)
            got.append(buf.recent()[-1].grip_idle_since)
        self.assertEqual(got, [1,1,None,4,5,6,None,8])
        b = block(previous=(42,40,1))
        with self.assertRaisesRegex(ExecutionFault, 'Unrequested gripper movement'):
            b.next_target(replace(packet(32,40), grip_idle_since=8), .32)
        # Fresh camera input after a verified endpoint retains continuous feedback.
        b = block(previous=(42,40,1), anchored=False)
        self.assertFalse(waypoint(b)[0].send)
