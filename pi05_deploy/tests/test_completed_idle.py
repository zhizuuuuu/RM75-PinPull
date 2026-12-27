"""Offline regression for feedback collection between acknowledged blocks."""
import threading
import time
import unittest

from client.execution import ExecutionController, ExecutionFault
from shared import clock
from tests.test_execution import FakeRobot, actions, configuration


class CompletedIdleTests(unittest.TestCase):
    def new_controller(self, *, robot=None, gripper=None, **limits):
        limits.setdefault('execute_steps', 2)
        limits.setdefault('max_observation_age_s', 2.)
        ctl = ExecutionController(robot or FakeRobot(), gripper or FakeRobot(),
                                  configuration(stop_between_chunks=True, **limits),
                                  retire_stopped_observation=True)
        ctl.start()
        self.addCleanup(ctl.stop)
        return ctl

    def wait_for_fault(self, ctl, expected):
        end = clock.monotonic() + 1.
        with self.assertRaisesRegex(ExecutionFault, expected):
            while clock.monotonic() < end:
                ctl.check_health()
                time.sleep(.005)

    def test_ready_after_startup_ack_only_and_separate_from_gripper(self):
        robot, gripper = FakeRobot(), FakeRobot()
        waiting, resume = threading.Event(), threading.Event()
        gripper.block_gripper = threading.Event()
        def slow_stop(mode):
            robot.stops.append(mode)
            waiting.set()
            resume.wait(1.)
        robot.stop_arm = slow_stop
        ctl = self.new_controller(robot=robot, gripper=gripper)
        self.addCleanup(gripper.block_gripper.set)
        self.addCleanup(resume.set)
        self.assertTrue(waiting.wait(.5))
        self.assertFalse(ctl.between_chunks_ready)
        resume.set()
        end = clock.monotonic() + 1.
        while not ctl.between_chunks_ready and clock.monotonic() < end:
            time.sleep(.005)
        self.assertTrue(ctl.between_chunks_ready)
        snapshot = ctl.freeze_for_observation()
        ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        self.assertTrue(ctl.between_chunks_ready)
        self.assertTrue(ctl.gripper_inflight)
        gripper.block_gripper.set()
        ctl.stop()
        self.assertFalse(ctl.between_chunks_ready)

    def test_two_blocks_no_commands_during_long_wait_then_fresh_deadline(self):
        ctl = self.new_controller()
        robot, gripper = ctl.robot, ctl.gripper_robot
        first = ctl.freeze_for_observation()
        self.assertTrue(ctl.execute_chunk(actions(), first, clock.monotonic())['stop_acknowledged'])
        self.assertTrue(gripper.gripper_entered.wait(.5))
        count, seq = len(robot.commands), robot.sequence
        self.assertGreater(count, 0)
        time.sleep(2.05)
        ctl.check_health()
        self.assertGreater(robot.sequence, seq)
        self.assertEqual(len(robot.commands), count)
        self.assertEqual(gripper.gripper_commands, [100.])
        self.assertIsNone(ctl._observation)
        self.assertIsNone(ctl._observation_expires_s)
        second = ctl.freeze_for_observation()
        self.assertGreater(second.received_at_s - first.received_at_s, 2.)
        self.assertEqual(ctl._observation_expires_s, second.received_at_s + 2.)
        self.assertTrue(ctl.execute_chunk(actions(), second, clock.monotonic())['stop_acknowledged'])
        self.assertGreater(len(robot.commands), count)
        self.assertEqual(robot.stops, ['slow_stop'] * 3)

    def test_cannot_replay_consumed_response(self):
        ctl = self.new_controller()
        snapshot = ctl.freeze_for_observation()
        ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        count = len(ctl.robot.commands)
        with self.assertRaisesRegex(ExecutionFault, 'currently frozen'):
            ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        self.assertEqual(len(ctl.robot.commands), count)

    def test_new_targets_still_checked_against_previous_command(self):
        ctl = self.new_controller()
        first = ctl.freeze_for_observation()
        ctl.execute_chunk(actions(), first, clock.monotonic())
        count = len(ctl.robot.commands)
        ctl.robot.tracking_offset = .8
        second = ctl.freeze_for_observation()
        target = actions()
        target[:, :7] = second.raw_state[:7] + .6
        with self.assertRaisesRegex(ExecutionFault, 'per-step'):
            ctl.execute_chunk(target, second, clock.monotonic())
        self.assertEqual(len(ctl.robot.commands), count)

    def test_idle_feedback_watchdog_remains_live(self):
        ctl = self.new_controller()
        snapshot = ctl.freeze_for_observation()
        ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        ctl.robot.stale = True
        self.wait_for_fault(ctl, 'stale')
        self.assertFalse(ctl.between_chunks_ready)

    def test_inference_expiry_unchanged(self):
        ctl = self.new_controller(max_observation_age_s=.12)
        ctl.freeze_for_observation()
        self.wait_for_fault(ctl, 'expired')
        self.assertEqual(ctl.robot.commands, [])

    def test_playback_expiry_unchanged(self):
        ctl = self.new_controller(execute_steps=20, max_observation_age_s=.15)
        snapshot = ctl.freeze_for_observation()
        with self.assertRaisesRegex(ExecutionFault, 'expired'):
            ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        self.assertTrue(ctl.robot.commands)
        self.assertFalse(ctl._playback.completed)
        self.assertIsNotNone(ctl._observation_expires_s)
        self.assertFalse(ctl.between_chunks_ready)

    def test_failed_stop_does_not_retire_consumed_observation(self):
        robot = FakeRobot()
        def failed_stop(mode):
            robot.stops.append(mode)
            if len(robot.stops) == 2:
                raise RuntimeError('fake stop failure')
        robot.stop_arm = failed_stop
        ctl = ExecutionController(robot, FakeRobot(), configuration(stop_between_chunks=True, execute_steps=1),
                                  retire_stopped_observation=True)
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            with self.assertRaisesRegex(ExecutionFault, 'fake stop failure'):
                ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            self.assertFalse(ctl.between_chunks_ready)
            self.assertIsNotNone(ctl._observation_expires_s)
            self.assertFalse(ctl._playback.completed)
        finally:
            with self.assertRaisesRegex(ExecutionFault, 'fake stop failure'):
                ctl.stop()

    def test_opt_in_requires_stop_mode_and_default_retains_old_deadline(self):
        with self.assertRaisesRegex(ValueError, 'stop_between_chunks'):
            ExecutionController(FakeRobot(), FakeRobot(), configuration(), retire_stopped_observation=True)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            ExecutionController(FakeRobot(), FakeRobot(), configuration(), retire_stopped_observation='False')
        ctl = ExecutionController(FakeRobot(), FakeRobot(), configuration(
            stop_between_chunks=True, execute_steps=1, max_observation_age_s=.2))
        ctl.start()
        self.addCleanup(ctl.stop)
        snapshot = ctl.freeze_for_observation()
        ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        self.wait_for_fault(ctl, 'expired')
