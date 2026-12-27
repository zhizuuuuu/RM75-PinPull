"""Stop-between-chunk regressions use fake devices; no hardware is imported."""
import threading
import time
import unittest

import numpy as np

from client.execution import ExecutionConfig, ExecutionController, ExecutionFault
from shared import clock
from tests.test_execution import FakeRobot, actions, configuration


def stopped_configuration(**changes):
    values = configuration(motion_thresholds_enabled=False, stop_between_chunks=True,
                           execute_steps=40, thread_join_timeout_s=1.)
    values.update(changes)
    return values


class StopBetweenChunksTests(unittest.TestCase):
    def test_stop_mode_requires_bool_and_prefix_accepts_only_integers_one_to_fifty(self):
        self.assertFalse(ExecutionConfig.from_mapping(configuration()).stop_between_chunks)
        for value in (None, 0, 1, 'true'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ExecutionConfig.from_mapping(stopped_configuration(stop_between_chunks=value))
        for value in (None, True, 0, 51, 40., '40'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ExecutionConfig.from_mapping(stopped_configuration(execute_steps=value))
        for value in (1, 20, 40, 50):
            self.assertEqual(ExecutionConfig.from_mapping(stopped_configuration(execute_steps=value)).execute_steps,
                             value)

    def test_two_forty_step_chunks_have_no_writes_while_observing_or_waiting(self):
        robot, gripper = FakeRobot(), FakeRobot()
        def lagging_command(target):
            with robot.lock:
                robot.commands.append(np.asarray(target).copy())
                robot.joints = np.asarray(target).copy() - .5
        robot.command_joints = lagging_command
        logs = []
        ctl = ExecutionController(robot, gripper, stopped_configuration(), logs.append)
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            self.assertEqual(robot.stops, ['slow_stop'])
            time.sleep(.04)
            self.assertEqual(robot.commands, [])
            for block in range(2):
                command = actions()
                command[:, :7] += block * 10
                result = ctl.execute_chunk(command, snapshot, clock.monotonic())
                self.assertEqual(result['executed_steps'], 40)
                self.assertTrue(result['stop_acknowledged'])
                self.assertFalse(result['physical_stop_confirmed'])
                self.assertEqual(len(robot.stops), block + 2)
                emitted = [entry for entry in logs if entry['event'] == 'model_action'][block * 40:]
                self.assertEqual([entry['model_step'] for entry in emitted], list(range(40)))
                np.testing.assert_array_equal([entry['target_joints_deg'] for entry in emitted], command[:40, :7])
                count = len(robot.commands)
                last_target = robot.commands[-1].copy()
                snapshot = ctl.freeze_for_observation()
                np.testing.assert_allclose(snapshot.raw_state[:7], last_target - .5)
                np.testing.assert_array_equal(ctl._target, last_target)
                time.sleep(.06)
                ctl.check_health()
                self.assertEqual(len(robot.commands), count)
        finally:
            ctl.stop()
            ctl.stop()
        self.assertEqual(robot.stops, ['slow_stop'] * 3)

    def test_slow_stop_ack_is_awaited_without_command_timing_fault(self):
        robot = FakeRobot()
        stop_returns = []
        def slow_stop(mode):
            robot.stops.append(mode)
            time.sleep(.08)
            stop_returns.append(clock.monotonic())
        robot.stop_arm = slow_stop
        logs = []
        ctl = ExecutionController(robot, FakeRobot(),
                                  stopped_configuration(execute_steps=3, max_command_lag_s=.03), logs.append)
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            self.assertGreaterEqual(snapshot.received_at_s, stop_returns[0])
            self.assertEqual(robot.commands, [])
            result = ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            self.assertGreaterEqual(clock.monotonic(), stop_returns[1])
            self.assertGreaterEqual(result['duration_s'], .18)
            ctl.check_health()
            count = len(robot.commands)
            time.sleep(.04)
            self.assertEqual(len(robot.commands), count)
        finally:
            ctl.stop()
        self.assertEqual(len(robot.stops), 2)
        returns = [entry for entry in logs if entry['event'] == 'arm_stop']
        self.assertTrue(all(entry['sdk_call_duration_s'] >= .08 for entry in returns))
        self.assertTrue(all(not entry['physical_stop_confirmed'] for entry in returns))

    def test_new_block_sdk_failure_gets_new_stop_after_prior_success(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), stopped_configuration(execute_steps=1))
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            snapshot = ctl.freeze_for_observation()
            def fail_command(target):
                raise RuntimeError('fake write failed after new epoch started')
            robot.command_joints = fail_command
            with self.assertRaisesRegex(ExecutionFault, 'fake write failed'):
                ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        finally:
            ctl.stop()
        self.assertEqual(robot.stops, ['slow_stop'] * 3)

    def test_failed_chunk_stop_does_not_report_completion_or_keep_sending(self):
        robot = FakeRobot()
        def fail_second_stop(mode):
            robot.stops.append(mode)
            if len(robot.stops) == 2:
                raise RuntimeError('fake stop acknowledgement failed')
        robot.stop_arm = fail_second_stop
        ctl = ExecutionController(robot, FakeRobot(), stopped_configuration(execute_steps=1))
        ctl.start()
        snapshot = ctl.freeze_for_observation()
        with self.assertRaisesRegex(ExecutionFault, 'fake stop acknowledgement failed'):
            ctl.execute_chunk(actions(), snapshot, clock.monotonic())
        count = len(robot.commands)
        time.sleep(.03)
        self.assertEqual(len(robot.commands), count)
        self.assertFalse(ctl._playback.completed)
        with self.assertRaisesRegex(ExecutionFault, 'fake stop acknowledgement failed'):
            ctl.stop()
        self.assertTrue(ctl.shutdown_complete)
        self.assertEqual(len(robot.stops), 2)

    def test_failed_stop_logging_still_sends_stop_and_prevents_next_observation(self):
        robot = FakeRobot()
        requests = []
        def fail_log(event):
            if event['event'] == 'arm_stop_requested':
                requests.append(event)
                if len(requests) == 2:
                    raise RuntimeError('fake stop log failure')
        ctl = ExecutionController(robot, FakeRobot(), stopped_configuration(execute_steps=1), fail_log)
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            with self.assertRaisesRegex(ExecutionFault, 'fake stop log failure'):
                ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            with self.assertRaisesRegex(ExecutionFault, 'fake stop log failure'):
                ctl.freeze_for_observation()
        finally:
            ctl.stop()
        self.assertEqual(len(robot.stops), 2)

    def test_stop_during_chunk_stop_waits_for_inflight_ack_without_duplicate(self):
        robot = FakeRobot()
        entered, release = threading.Event(), threading.Event()
        def blocking_second_stop(mode):
            robot.stops.append(mode)
            if len(robot.stops) == 2:
                entered.set()
                release.wait(2.)
        robot.stop_arm = blocking_second_stop
        ctl = ExecutionController(robot, FakeRobot(), stopped_configuration(execute_steps=1))
        ctl.start()
        snapshot = ctl.freeze_for_observation()
        playback_errors, stop_results = [], []
        def play():
            try:
                ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            except ExecutionFault as exc:
                playback_errors.append(str(exc))
        player = threading.Thread(target=play)
        stopper = threading.Thread(target=lambda: stop_results.append(ctl.stop()))
        try:
            player.start()
            self.assertTrue(entered.wait(1.))
            count = len(robot.commands)
            stopper.start()
            time.sleep(.03)
            self.assertTrue(stopper.is_alive())
            self.assertEqual(len(robot.commands), count)
            release.set()
            stopper.join(1.)
            player.join(1.)
            self.assertFalse(player.is_alive())
            self.assertFalse(stopper.is_alive())
            self.assertTrue(playback_errors)
            self.assertTrue(stop_results[0]['arm_stop_succeeded'])
            self.assertFalse(ctl._playback.completed)
        finally:
            release.set()
            if player.ident is not None:
                player.join(1.)
            if stopper.ident is not None:
                stopper.join(1.)
            ctl.stop()
        self.assertEqual(len(robot.stops), 2)

    def test_blocked_gripper_does_not_delay_chunk_stop(self):
        robot, gripper = FakeRobot(), FakeRobot()
        release = threading.Event()
        gripper.block_gripper = release
        ctl = ExecutionController(robot, gripper, stopped_configuration(execute_steps=3))
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            result = ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            self.assertTrue(gripper.gripper_entered.is_set())
            self.assertTrue(ctl.gripper_inflight)
            self.assertTrue(result['stop_acknowledged'])
            self.assertEqual(len(robot.stops), 2)
        finally:
            release.set()
            ctl.stop()

    def test_stale_feedback_while_waiting_is_not_ignored(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), stopped_configuration())
        ctl.start()
        try:
            ctl.freeze_for_observation()
            robot.stale = True
            deadline = clock.monotonic() + 1.
            while clock.monotonic() < deadline:
                try:
                    ctl.check_health()
                except ExecutionFault as exc:
                    self.assertIn('stale', str(exc))
                    break
                time.sleep(.005)
            else:
                self.fail('Expected stale-feedback fault during zero-write wait')
        finally:
            ctl.stop()
        self.assertEqual(robot.commands, [])


if __name__ == '__main__':
    unittest.main()
