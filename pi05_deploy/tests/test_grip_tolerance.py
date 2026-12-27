"""Attended ZX feedback tolerance. No device, socket or recorded media."""
import unittest

from client.coordinated import CoordinatedBlock
from client.execution import ExecutionConfig, ExecutionFault
from tests.test_coordinated import actions, profile
from tests.test_settled_grip import block, packet, waypoint


def trajectory(start, targets, *, merge=True):
    a = actions()
    a[:, :7] = 10.
    a[:, 7] = targets[-1]
    a[:len(targets), 7] = targets
    anchor = packet(31, start)
    return CoordinatedBlock(a, packet(10, start), anchor, ExecutionConfig.from_mapping(profile()),
                            .31, merge_one_count=merge, anchor=anchor)


class GripTolerance(unittest.TestCase):
    def test_optional_plateau_both_directions_no_fake_arrival_or_advance(self):
        for start, direction in [(1, 1), (19, -1)]:
            with self.subTest(direction=direction):
                targets = [start + direction*d for d in (1, 2, 2, 3, 5, 6, 6, 10, 15)]
                b = trajectory(start, targets)
                first = 32
                for index in range(4):
                    step, i = waypoint(b, start, first)
                    first = i+1
                    self.assertEqual((step.index, step.target, step.send),
                                     (index, targets[index], index == 3))
                self.assertEqual([m['reason'] for m in b.merged_gripper_steps],
                                 ['one_count', 'small_intermediate'])
                self.assertEqual((b.grip_actual, b.grip_requests, b.grip_replies, b.grip_results),
                                 (start, 1, 0, []))
                self.assertEqual(b.summary()['gripper_tolerance_counts'], 2)

    def test_final_turn_and_required_spacing_are_retained(self):
        for targets in ([2,3], [2,3,3,2], [2,3,4]):
            with self.subTest(targets=targets):
                b = trajectory(1, targets)
                _, i = waypoint(b, 1)
                step, _ = waypoint(b, 1, i+1)
                self.assertTrue(step.key and step.send)
                self.assertEqual(step.target, 3)

    def test_larger_optional_request_and_strict_probe_still_send(self):
        b = trajectory(1, [2,4,5,10,20])
        _, i = waypoint(b, 1)
        step, _ = waypoint(b, 1, i+1)
        self.assertFalse(step.key)
        self.assertTrue(step.send)
        b = trajectory(1, [2,3,3,4,6,11], merge=False)
        self.assertTrue(waypoint(b, 1)[0].send)

    def test_symmetric_after_motion_and_stable_stop_only(self):
        for start in (10, 50):
            for error in (-3, -2, -1, 1, 2, 3):
                with self.subTest(start=start, error=error):
                    b = block(start, 30)
                    step, i = waypoint(b, start)
                    b.acknowledged(step.target, i/100.+.001)
                    for p in (packet(i+1, (start+30)//2, 0, 3), packet(i+2, 30+error),
                              packet(i+5, 30+error)):
                        b.next_target(p, p.received_at_s)
                        self.assertFalse(b.grip_results)
                    p = packet(i+8, 30+error)
                    b.next_target(p, p.received_at_s)
                    self.assertEqual(bool(b.grip_results), abs(error) <= 2)
                    if b.grip_results:
                        self.assertEqual((b.grip_actual,b.grip_results[0]['error']), (30+error,error))

    def test_speed_without_displacement_never_confirms_a_required_target(self):
        for start, target in [(1,3),(40,38)]:
            b = block(start, target)
            step, i = waypoint(b, start)
            b.acknowledged(step.target, i/100.+.001)
            for p in (packet(i+1, start, 0, 3),packet(i+3, start),packet(i+10, start)):
                b.next_target(p,p.received_at_s)
            with self.assertRaisesRegex(ExecutionFault,'position not reached'):
                b.next_target(packet(i+210, start),(i+210)/100.)
            self.assertFalse(b.grip_results)

    def test_force_stop_rejects_intermediate_merge_and_pending_arrival(self):
        b = trajectory(1, [2,3,3,4,6,11])
        _, i = waypoint(b, 1)
        with self.assertRaisesRegex(ExecutionFault, 'force stop'):
            b.next_target(packet(i+1,1,3),(i+1)/100.)
        b = block(20, 30)
        step, i = waypoint(b, 20)
        b.acknowledged(step.target, i/100.+.001)
        b.next_target(packet(i+1, 24, 0, 2), (i+1)/100.)
        with self.assertRaisesRegex(ExecutionFault, 'force stop'):
            b.next_target(packet(i+2,28,3),(i+2)/100.)
        self.assertFalse(b.grip_results)
