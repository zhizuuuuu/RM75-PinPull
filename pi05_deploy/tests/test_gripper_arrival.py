"""The gripper position decision is tested without a controller or SDK."""
import unittest
from unittest.mock import Mock,call

from client.coordinated import CoordinatedBlock, verify_probe_tool
from client.execution import ExecutionConfig, ExecutionFault
from client.robot_io import PlusStatus, RM75Robot, RobotSnapshot
from tests.test_coordinated import IDLE, ProbeIO, prediction, profile


class GripperTests(unittest.TestCase):
    def begin(self, start=6, target=29):
        raw = ProbeIO().raw.copy()
        raw[7] = start
        self.pose = RobotSnapshot(raw, 10., 1, IDLE)
        rows = prediction()
        rows[:, 7] = target
        block = CoordinatedBlock(rows, self.pose, self.pose, ExecutionConfig.from_mapping(profile()), 10.)
        for _ in range(block.plan.waypoint_ticks[0] + 1):
            _, step = block.next_target(self.pose, 10.)
        self.assertTrue(step.send)
        block.acknowledged(target, 10.01)
        self.block = block

    def observe(self, position, ms, seq, code=2, speed=0, online=0):
        raw = self.pose.raw_state.copy()
        raw[7], raw[32] = position, speed
        stamp = 10. + ms/1000.
        self.block.next_target(RobotSnapshot(raw, stamp, seq, PlusStatus(0,code,0,online)), stamp)
        return self.block.grip_requested is None

    def test_low_opening_records_actual_and_signed_error(self):
        self.begin()
        self.assertFalse(self.observe(6, 50, 2))
        self.assertFalse(self.observe(13, 210, 3, 0, 10))
        self.assertFalse(self.observe(27, 404, 4, 0))
        self.assertFalse(self.observe(27, 434, 5))
        self.assertTrue(self.observe(27, 477, 6))
        summary = self.block.summary()
        self.assertEqual(summary['last_gripper_feedback'], 27)
        trace, = summary['gripper_results']
        self.assertEqual((trace['start'], trace['target'], trace['actual'], trace['error']),
                         (6, 29, 27, -2))

    def test_first_exact_stop_can_still_change(self):
        self.begin(250, 228)
        self.assertFalse(self.observe(234, 290, 2, 0, 8))
        self.assertFalse(self.observe(228, 413, 3))
        self.assertFalse(self.observe(227, 433, 4))
        self.assertFalse(self.observe(227, 459, 5))
        self.assertTrue(self.observe(227, 479, 6))
        self.assertEqual(self.block.grip_actual, 227)

    def test_repeated_unchanged_position_after_small_command_is_not_success(self):
        for start, target in [(28,29), (27,29), (0,2), (6,29)]:
            with self.subTest(start=start, target=target):
                self.begin(start,target)
                self.assertFalse(self.observe(start, 51, 2, 0))
                self.assertFalse(self.observe(start, 105, 3))
                self.assertFalse(self.observe(start, 200, 4))
                with self.assertRaisesRegex(ExecutionFault, "position not reached"):
                    self.observe(start, 2200, 5)

    def test_motion_must_be_post_ack_and_in_the_commanded_direction(self):
        self.begin()
        self.assertFalse(self.observe(12, 8, 2, 0, 6))
        self.assertFalse(self.observe(5, 80, 3, 0, 5))
        self.assertFalse(self.observe(27, 104, 4))
        self.assertFalse(self.observe(27, 204, 5))

    def test_bad_or_unmeasured_offsets_do_not_pass(self):
        for start,target,middle,final in [(6,29,15,26),(6,29,15,30),(50,28,39,26),
                                           (50,28,39,29),(10,2,5,0)]:
            with self.subTest(target=target,final=final):
                self.begin(start,target)
                self.assertFalse(self.observe(middle, 100, 2, 0, 9))
                self.assertFalse(self.observe(final, 300, 3))
                self.assertFalse(self.observe(final, 400, 4))

    def test_same_sequence_or_timestamp_does_not_confirm_arrival(self):
        self.begin(228,251)
        self.assertFalse(self.observe(236, 180, 2, 0, 6))
        self.assertFalse(self.observe(250, 440, 3))
        self.assertFalse(self.observe(250, 490, 3))
        self.assertFalse(self.observe(250, 440, 4))
        self.assertFalse(self.observe(250, 500, 5, 0))
        self.assertFalse(self.observe(250, 510, 6))
        self.assertTrue(self.observe(250, 560, 7))

    def test_force_stop_or_disconnection_during_confirmation(self):
        for code,online in [(3,0),(4,0),(5,0),(6,0),(2,1),(2,2)]:
            self.begin()
            self.assertFalse(self.observe(18, 150, 2, 0, 4))
            self.assertFalse(self.observe(27, 440, 3))
            with self.assertRaisesRegex(ExecutionFault, 'RM\\+ status'):
                self.observe(27, 510, 4, code, online=online)

    def test_hardware_zero_only_for_minimum_target(self):
        self.begin(6,1)
        self.assertFalse(self.observe(0, 140, 2))
        self.assertTrue(self.observe(0, 190, 3))
        self.assertEqual(self.block.grip_actual,0)

    def test_identity_is_read_only_and_checks_the_expected_tool(self):
        robot=RM75Robot({})
        device=robot.robot=Mock()
        device.rm_get_rm_plus_mode.return_value=(0,115200)
        device.rm_get_rm_plus_base_info.return_value=(0,dict(manu='ZX',sv='V1.154',type=1,id=1,dof=1))
        ident=robot.read_gripper_identity()
        verify_probe_tool(ident)
        self.assertEqual(device.mock_calls,[call.rm_get_rm_plus_mode(),call.rm_get_rm_plus_base_info()])
        for changed in [dict(manu='other'),dict(id=2),dict(dof=2),dict(sv='other'),dict(mode=9600)]:
            with self.assertRaises(ExecutionFault):
                verify_probe_tool({**ident,**changed})
        device.reset_mock()
        device.rm_get_rm_plus_mode.return_value=(0,0)
        with self.assertRaisesRegex(ExecutionFault,'protocol is off'):
            verify_probe_tool(robot.read_gripper_identity())
        self.assertEqual(device.mock_calls,[call.rm_get_rm_plus_mode()])


if __name__ == '__main__':
    unittest.main()
