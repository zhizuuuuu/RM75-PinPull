"""Execution tests use fake connections only; no hardware imports or access."""
from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import clock
from client.execution import (ExecutionConfig, ExecutionController, ExecutionFault,
                              ShutdownIncomplete, validate_action_chunk)


def configuration(**changes):
    # Artificial test limits, explicitly not a proposed real-robot configuration.
    config = dict(model_hz=30, command_hz=100, execute_steps=20, max_state_age_s=.1,
                  max_observation_age_s=4, max_tracking_error_deg=5,
                  max_first_step_delta_deg=2, max_joint_step_deg=1,
                  max_joint_speed_deg_s=30, joint_min_deg=[-180] * 7,
                  joint_max_deg=[180] * 7, gripper_min=1, gripper_max=1000,
                  gripper_clip_to_range=False,
                  max_command_lag_s=.2, stop_mode="slow_stop", thread_join_timeout_s=.5)
    config.update(changes)
    return config


@dataclass
class Snapshot:
    raw_state: np.ndarray
    received_at_s: float
    sequence: int


class FakeRobot:
    def __init__(self):
        self.joints = np.full(7, 10., dtype=np.float64)
        self.commands = []
        self.stops = []
        self.sequence = 0
        self.stale = False
        self.tracking_offset = 0.
        self.block_gripper = None
        self.gripper_entered = threading.Event()
        self.gripper_commands = []
        self.lock = threading.Lock()

    def get_state(self, timeout_s=0, max_age_s=None):
        with self.lock:
            raw = np.zeros(56)
            raw[:7] = self.joints + self.tracking_offset
            raw[7] = 100
            self.sequence += 1
            return Snapshot(raw, clock.monotonic() - (1 if self.stale else 0), self.sequence)

    def command_joints(self, target):
        with self.lock:
            self.commands.append(np.asarray(target).copy())
            self.joints = np.asarray(target).copy()

    def command_gripper(self, target):
        self.gripper_entered.set()
        if self.block_gripper is not None:
            self.block_gripper.wait()
        self.gripper_commands.append(target)
        return int(round(target))

    def stop_arm(self, mode):
        self.stops.append(mode)


def actions():
    values = np.zeros((50, 13))
    values[:, :7] = (10.01 + np.arange(50) * .01)[:, None]
    values[:, 7] = 100
    return values


class ExecutionTests(unittest.TestCase):
    def test_fifty_full_block_after_network_delay_and_expiration_before_next_start(self):
        robot = FakeRobot()
        config = configuration(stop_between_chunks=True, execute_steps=50, max_observation_age_s=.4)
        events = []
        ctl = ExecutionController(robot, robot, config, events.append,
                                  retire_stopped_observation=True, fresh_until_first_command=True)
        ctl.start()
        try:
            observation = ctl.freeze_for_observation()
            time.sleep(.08)
            result = ctl.execute_chunk(actions(), observation, clock.monotonic())
            self.assertEqual(result['executed_steps'], 50)
            self.assertTrue(result['stop_acknowledged'])
            self.assertGreater(result['duration_s'], 1.6)
            number = len(robot.commands)
            ctl.freeze_for_observation()
            self.assertIn('expired before first command', self.wait_for_fault(ctl))
            self.assertEqual(len(robot.commands), number)
        finally:
            ctl.stop()
        self.assertEqual([e['model_step'] for e in events if e['event']=='model_action'], list(range(50)))
        np.testing.assert_allclose(robot.commands[-1],actions()[-1,:7])

    def test_fifty_mode_rejects_unguarded_settings_and_late_step_jump(self):
        for changes in [dict(execute_steps=20),dict(motion_thresholds_enabled=False)]:
            cfg=configuration(**{'stop_between_chunks':True,'execute_steps':50,**changes})
            with self.assertRaises(ValueError):
                ExecutionController(FakeRobot(),FakeRobot(),cfg,
                                    retire_stopped_observation=True, fresh_until_first_command=True)
        bad = actions()
        bad[-1,3] += 1.98
        with self.assertRaises(ExecutionFault):
            validate_action_chunk(bad, np.full(7,10.), ExecutionConfig.from_mapping(configuration(execute_steps=50)))

    def wait_for_fault(self, controller, timeout=1):
        end = clock.monotonic() + timeout
        while clock.monotonic() < end:
            try:
                controller.check_health()
            except ExecutionFault as exc:
                return str(exc)
            time.sleep(.005)
        self.fail("Expected the control thread to fault without caller polling feedback")

    def test_limits_must_be_explicit(self):
        for name in ("max_tracking_error_deg", "joint_min_deg", "stop_mode", "gripper_clip_to_range"):
            conf = configuration()
            conf[name] = None
            with self.subTest(name=name), self.assertRaises(ValueError):
                ExecutionConfig.from_mapping(conf)

    def test_motion_threshold_switch_defaults_to_enabled_and_requires_bool(self):
        self.assertTrue(ExecutionConfig.from_mapping(configuration()).motion_thresholds_enabled)
        self.assertTrue(ExecutionConfig.from_mapping(configuration(motion_thresholds_enabled=True)).motion_thresholds_enabled)
        self.assertFalse(ExecutionConfig.from_mapping(configuration(motion_thresholds_enabled=False)).motion_thresholds_enabled)
        for value in (None, 0, 1, 'false'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'must be a boolean'):
                ExecutionConfig.from_mapping(configuration(motion_thresholds_enabled=value))

    def test_disabled_thresholds_play_twenty_large_targets_without_modification(self):
        robot = FakeRobot()
        logs = []
        command = actions()
        command[:, :7] = (30. + np.arange(50) * 2.5)[:, None]
        with self.assertRaisesRegex(ExecutionFault, 'First-step delta'):
            validate_action_chunk(command, robot.joints,
                                  ExecutionConfig.from_mapping(configuration(motion_thresholds_enabled=True)))
        ctl = ExecutionController(robot, FakeRobot(), configuration(motion_thresholds_enabled=False), logs.append)
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            result = ctl.execute_chunk(command, snapshot, clock.monotonic())
        finally:
            ctl.stop()
        emitted = [entry for entry in logs if entry['event'] == 'model_action']
        self.assertEqual(result['executed_steps'], 20)
        self.assertEqual([entry['model_step'] for entry in emitted], list(range(20)))
        np.testing.assert_array_equal([entry['target_joints_deg'] for entry in emitted], command[:20, :7])
        self.assertTrue(all(any(np.array_equal(q, target) for q in robot.commands)
                            for target in command[:20, :7]))
        self.assertFalse(any(np.array_equal(q, command[20, :7]) for q in robot.commands))
        self.assertEqual(robot.stops, ['slow_stop'])

    def test_disabled_thresholds_allow_tracking_error_above_old_limit(self):
        robot = FakeRobot()
        logs = []
        ctl = ExecutionController(robot, FakeRobot(), configuration(motion_thresholds_enabled=False), logs.append)
        ctl.start()
        try:
            ctl.freeze_for_observation()
            robot.tracking_offset = 6.
            time.sleep(.05)
            ctl.check_health()
            self.assertAlmostEqual(ctl._check_tracking(robot.get_state()), 6.)
            ctl.freeze_for_observation()
            time.sleep(.03)
            ctl.check_health()
        finally:
            ctl.stop()
        self.assertFalse(any(entry['event'] == 'tracking_fault' for entry in logs))

    def test_disabled_thresholds_allow_observation_older_than_two_seconds(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(),
                                  configuration(motion_thresholds_enabled=False, max_observation_age_s=2.))
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            time.sleep(2.05)
            ctl.check_health()
            result = ctl.execute_chunk(actions(), snapshot, clock.monotonic())
            self.assertGreater(result['observation_age_at_start_s'], 2.)
            self.assertEqual(result['executed_steps'], 20)
        finally:
            ctl.stop()

    def test_disabled_thresholds_still_reject_invalid_action_contract_and_joint_limits(self):
        config = ExecutionConfig.from_mapping(configuration(motion_thresholds_enabled=False))
        nan_action = actions(); nan_action[0, 0] = np.nan
        reserved_action = actions(); reserved_action[0, 8] = 1
        joint_action = actions(); joint_action[0, 0] = 181
        for command in (nan_action, reserved_action, joint_action, actions()[:20]):
            with self.subTest(shape=command.shape), self.assertRaises(ExecutionFault):
                validate_action_chunk(command, np.full(7, 10.), config)

    def test_disabled_thresholds_still_stop_on_stale_feedback(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), configuration(motion_thresholds_enabled=False))
        ctl.start()
        try:
            ctl.freeze_for_observation()
            robot.stale = True
            self.assertIn('stale', self.wait_for_fault(ctl))
        finally:
            ctl.stop()
        self.assertEqual(robot.stops, ['slow_stop'])

    def test_disabled_thresholds_still_stop_on_sdk_exception(self):
        robot = FakeRobot()
        def failed_command(target):
            raise RuntimeError('fake SDK command failed')
        robot.command_joints = failed_command
        ctl = ExecutionController(robot, FakeRobot(), configuration(motion_thresholds_enabled=False))
        ctl.start()
        try:
            self.assertIn('fake SDK command failed', self.wait_for_fault(ctl))
        finally:
            ctl.stop()
        self.assertEqual(robot.stops, ['slow_stop'])

    def test_invalid_or_out_of_range_prediction_is_rejected(self):
        config = ExecutionConfig.from_mapping(configuration())
        cases = []
        bad = actions(); bad[0, 0] = np.nan; cases.append(bad)
        bad = actions(); bad[:, 8] = 1; cases.append(bad)
        bad = actions(); bad[0, 0] = 200; cases.append(bad)
        bad = actions(); bad[0, 7] = 0; cases.append(bad)
        bad = actions(); bad[2, 0] = 12; cases.append(bad)
        cases.append(actions()[:20])
        for bad in cases:
            with self.subTest(shape=bad.shape), self.assertRaises(ExecutionFault):
                validate_action_chunk(bad, np.full(7, 10.), config)

    def test_plays_only_twenty_absolute_targets(self):
        robot, gripper = FakeRobot(), FakeRobot()
        ctl = ExecutionController(robot, gripper, configuration())
        ctl.start()
        try:
            obs = ctl.freeze_for_observation()
            result = ctl.execute_chunk(actions(), obs, clock.monotonic())
            self.assertEqual(result["executed_steps"], 20)
            values = np.array(robot.commands)
            self.assertTrue(np.any(np.isclose(values[:, 0], 10.01)))
            self.assertTrue(np.any(np.isclose(values[:, 0], 10.20)))
            self.assertLessEqual(values[:, 0].max(), 10.200001)
            self.assertGreaterEqual(result["duration_s"], 20 / 30)
        finally:
            ctl.stop()
        self.assertEqual(robot.stops, ["slow_stop"])
        self.assertTrue(ctl.shutdown_complete)

    def test_confirmed_gripper_mapping_preserves_raw_and_logs_sent_value(self):
        robot, gripper = FakeRobot(), FakeRobot()
        def mapped_command(target):
            sent = min(1000, max(1, int(round(target))))
            gripper.gripper_commands.append(sent)
            return sent
        gripper.command_gripper = mapped_command
        logs = []
        ctl = ExecutionController(robot, gripper, configuration(gripper_clip_to_range=True), logs.append)
        command = actions()
        command[::2, 7] = 0
        command[1::2, 7] = 1001
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            ctl.execute_chunk(command, snapshot, clock.monotonic())
        finally:
            ctl.stop()
        sent = [entry for entry in logs if entry['event'] == 'gripper_command']
        self.assertTrue(any(entry['requested'] == 0 and entry['sent'] == 1 for entry in sent))
        self.assertTrue(any(entry['requested'] == 1001 and entry['sent'] == 1000 for entry in sent))
        self.assertTrue(all(1 <= value <= 1000 for value in gripper.gripper_commands))
        invalid_joint = command.copy()
        invalid_joint[0, 0] = 200
        with self.assertRaises(ExecutionFault):
            validate_action_chunk(invalid_joint, np.full(7, 10.), ctl.config)

    def test_gripper_deduplicates_mapped_target_and_sends_integer_changes(self):
        robot, gripper = FakeRobot(), FakeRobot()
        def mapped_command(target):
            sent = min(1000, max(1, int(round(target))))
            gripper.gripper_commands.append(sent)
            return sent
        gripper.command_gripper = mapped_command
        logs = []
        ctl = ExecutionController(robot, gripper, configuration(gripper_clip_to_range=True), logs.append)
        command = actions()
        command[:10, 7] = np.arange(10) * .01
        command[10:20, 7] = 1.6 + np.arange(10) * .01
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            ctl.execute_chunk(command, snapshot, clock.monotonic())
        finally:
            ctl.stop()
        self.assertEqual(gripper.gripper_commands, [1, 2])
        sent = [entry for entry in logs if entry['event'] == 'gripper_command']
        self.assertEqual([entry['sent'] for entry in sent], [1, 2])
        self.assertEqual([entry['requested'] for entry in sent], [0., 1.6])

    def test_failed_gripper_send_does_not_cache_unsent_integer(self):
        robot, gripper = FakeRobot(), FakeRobot()
        def mapped_command(target):
            sent = min(1000, max(1, int(round(target))))
            if sent == 2:
                raise RuntimeError('fake gripper send failed')
            gripper.gripper_commands.append(sent)
            return sent
        gripper.command_gripper = mapped_command
        logs = []
        ctl = ExecutionController(robot, gripper, configuration(gripper_clip_to_range=True), logs.append)
        command = actions()
        command[:10, 7] = np.arange(10) * .01
        command[10:20, 7] = 1.6
        ctl.start()
        try:
            snapshot = ctl.freeze_for_observation()
            with self.assertRaisesRegex(ExecutionFault, 'fake gripper send failed'):
                ctl.execute_chunk(command, snapshot, clock.monotonic())
        finally:
            ctl.stop()
        self.assertEqual(ctl._last_gripper_target, 1)
        self.assertEqual(gripper.gripper_commands, [1])
        self.assertEqual([entry['sent'] for entry in logs if entry['event'] == 'gripper_command'], [1])

    def test_tracking_fault_records_previous_target_and_exact_feedback(self):
        robot, gripper = FakeRobot(), FakeRobot()
        logs = []
        ctl = ExecutionController(robot, gripper, configuration(max_tracking_error_deg=2), logs.append)
        ctl.start()
        try:
            ctl.freeze_for_observation()
            robot.tracking_offset = np.array([0., 0., 0., 0., 0., 2.1, 0.])
            self.assertIn('tracking error', self.wait_for_fault(ctl).lower())
        finally:
            ctl.stop()
        fault = next(entry for entry in logs if entry['event'] == 'tracking_fault')
        self.assertEqual(fault['previous_sent_target_joints_deg'], [10.] * 7)
        self.assertEqual(fault['measured_joints_deg'], [10., 10., 10., 10., 10., 12.1, 10.])
        np.testing.assert_allclose(fault['joint_errors_deg'], [0., 0., 0., 0., 0., 2.1, 0.])
        self.assertEqual(fault['max_error_joint'], 6)
        self.assertAlmostEqual(fault['tracking_error_deg'], 2.1)
        self.assertEqual(fault['limit_deg'], 2)
        self.assertGreater(fault['feedback_sequence'], 0)
        self.assertGreaterEqual(fault['feedback_age_s'], 0)
        self.assertLessEqual(fault['feedback_received_at_s'], fault['monotonic_s'])
        request = next(entry for entry in logs if entry['event'] == 'arm_stop_requested')
        returned = next(entry for entry in logs if entry['event'] == 'arm_stop')
        self.assertLessEqual(request['monotonic_s'], returned['sdk_call_started_at_s'])
        self.assertGreaterEqual(returned['sdk_call_duration_s'], 0)
        self.assertFalse(returned['physical_stop_confirmed'])

    def test_stop_request_logging_failure_does_not_prevent_sdk_stop(self):
        robot = FakeRobot()
        def broken_log(entry):
            if entry['event'] == 'arm_stop_requested':
                raise RuntimeError('fake log failure')
        ctl = ExecutionController(robot, FakeRobot(), configuration(), broken_log)
        ctl.start()
        stopped = ctl.stop()
        self.assertEqual(robot.stops, ['slow_stop'])
        self.assertTrue(stopped['arm_stop_succeeded'])
        with self.assertRaisesRegex(ExecutionFault, 'fake log failure'):
            ctl.check_health()

    def test_stale_feedback_stops_during_inference_wait(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), configuration())
        ctl.start()
        try:
            ctl.freeze_for_observation()
            robot.stale = True
            self.assertIn("stale", self.wait_for_fault(ctl))
        finally:
            ctl.stop()
        self.assertEqual(robot.stops, ["slow_stop"])

    def test_observation_expires_without_network_return(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), configuration(max_observation_age_s=.08))
        ctl.start()
        try:
            ctl.freeze_for_observation()
            self.assertIn("expired", self.wait_for_fault(ctl))
        finally:
            ctl.stop()

    def test_hold_target_does_not_follow_measured_drift(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), configuration())
        ctl.start()
        try:
            ctl.freeze_for_observation()
            robot.tracking_offset = .2
            time.sleep(.05)
            ctl.check_health()
            self.assertTrue(all(np.array_equal(q, np.full(7, 10.)) for q in robot.commands))
        finally:
            ctl.stop()

    def test_freeze_waits_for_previously_dispatched_arm_command(self):
        robot = FakeRobot()
        original_command = robot.command_joints
        entered, release, frozen = threading.Event(), threading.Event(), threading.Event()
        first = [True]
        def blocked_first_command(target):
            if first[0]:
                first[0] = False
                entered.set()
                release.wait(.5)
            original_command(target)
        robot.command_joints = blocked_first_command
        ctl = ExecutionController(robot, FakeRobot(), configuration(max_command_lag_s=.3))
        ctl.start()
        snapshots, errors = [], []
        def observe():
            try:
                snapshots.append(ctl.freeze_for_observation())
            except BaseException as exc:
                errors.append(exc)
            finally:
                frozen.set()
        observer = threading.Thread(target=observe)
        try:
            self.assertTrue(entered.wait(.5))
            with robot.lock:
                robot.joints = np.full(7, 9.9)
            observer.start()
            self.assertFalse(frozen.wait(.03), "freeze must not race a previously dispatched target")
            release.set()
            self.assertTrue(frozen.wait(.5))
            self.assertFalse(errors)
            np.testing.assert_allclose(snapshots[0].raw_state[:7], 10.)
        finally:
            release.set()
            if observer.ident is not None:
                observer.join(1)
            ctl.stop()

    def test_different_observation_cannot_execute(self):
        robot = FakeRobot()
        ctl = ExecutionController(robot, FakeRobot(), configuration())
        ctl.start()
        try:
            ctl.freeze_for_observation()
            other = robot.get_state()
            with self.assertRaisesRegex(ExecutionFault, "currently frozen"):
                ctl.execute_chunk(actions(), other, clock.monotonic())
        finally:
            ctl.stop()

    def test_blocking_arm_write_is_detected_when_sdk_returns(self):
        robot = FakeRobot()
        original_command = robot.command_joints
        def slow_command(target):
            time.sleep(.06)
            original_command(target)
        robot.command_joints = slow_command
        ctl = ExecutionController(robot, FakeRobot(), configuration(max_command_lag_s=.03))
        ctl.start()
        try:
            self.assertIn("timing deadline", self.wait_for_fault(ctl))
        finally:
            ctl.stop()
        self.assertEqual(robot.stops, ["slow_stop"])

    def test_failed_robot_stop_is_reported(self):
        robot = FakeRobot()
        def failed_stop(mode):
            raise RuntimeError("fake SDK refused stop")
        robot.stop_arm = failed_stop
        ctl = ExecutionController(robot, FakeRobot(), configuration())
        ctl.start()
        with self.assertRaisesRegex(ExecutionFault, "refused stop"):
            ctl.stop()
        self.assertTrue(ctl.shutdown_complete)

    def test_blocked_gripper_does_not_block_feedback_watchdog(self):
        robot, gripper = FakeRobot(), FakeRobot()
        release = threading.Event()
        gripper.block_gripper = release
        ctl = ExecutionController(robot, gripper, configuration(thread_join_timeout_s=.08))
        ctl.start()
        errors = []
        obs = ctl.freeze_for_observation()
        def play():
            try:
                ctl.execute_chunk(actions(), obs, clock.monotonic())
            except ExecutionFault as exc:
                errors.append(str(exc))
        playback = threading.Thread(target=play)
        playback.start()
        try:
            self.assertTrue(gripper.gripper_entered.wait(.5))
            robot.stale = True
            self.assertIn("stale", self.wait_for_fault(ctl))
            with self.assertRaises(ShutdownIncomplete):
                ctl.stop()
            self.assertFalse(ctl.shutdown_complete)
            self.assertEqual(robot.stops, ["slow_stop"])
        finally:
            release.set()
            playback.join(1)
            ctl.stop()
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
