"""Exercise the real two-worker probe against synthetic state56 and RM+ packets.

No SDK, network, archived physical recordings or peripheral access.
"""
from pathlib import Path
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.coordinated import CoordinatedBlock
from client.execution import ExecutionConfig, ExecutionController, ExecutionFault
from client.robot_io import PlusStatus, RobotSnapshot
from shared import clock
from tests.test_execution import actions, configuration


IDLE = PlusStatus(system=0, dof_state=2, dof_error=0, online_code=0)


def profile(**changes):
    options = configuration(execute_steps=50, stop_between_chunks=True, motion_thresholds_enabled=False,
                            gripper_clip_to_range=True, max_first_step_delta_deg=1,
                            max_observation_age_s=2, thread_join_timeout_s=1.)
    options.update(changes)
    return options


def prediction():
    rows = actions()
    rows[:18, 7] = 101.
    rows[18:49, 7] = 100.
    rows[49, 7] = 117.23
    return rows


class ProbeIO:
    """Joint feedback follows writes. The independent gripper can lag or fail."""

    def __init__(self):
        self.raw = np.zeros(56)
        self.raw[:7] = 10.
        self.raw[7] = 100.
        self.status = IDLE
        self.lock = threading.Lock()
        self.sequence = 0
        self.frozen_time = None
        self.commands = []
        self.calls = []
        self.stops = []
        self.stop_after_start = threading.Event()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.holding = threading.Event()
        self.failure = None
        self.reject_joint_at = None

    def get_state(self, timeout_s, max_age_s):
        with self.lock:
            self.sequence += 1
            stamp = clock.monotonic() if self.frozen_time is None else self.frozen_time
            return RobotSnapshot(self.raw, stamp, self.sequence, self.status)

    def command_joints(self, target):
        with self.lock:
            if self.reject_joint_at == len(self.commands):
                raise RuntimeError("fake joint rejection")
            self.raw[:7] = target
            self.commands.append(target.copy())
            if self.calls and len(self.commands) >= self.calls[0][1] + 4:
                self.holding.set()

    def command_gripper(self, target):
        sent = min(1000, max(1, round(target)))
        with self.lock:
            self.calls.append((sent, len(self.commands), self.raw[:7].copy()))
        self.entered.set()
        if not self.release.wait(3.):
            raise RuntimeError("test did not release fake gripper")
        with self.lock:
            if self.failure != "no_arrival":
                self.raw[7] = sent
            if self.failure == "force_stop":
                self.status = PlusStatus(0, 3, 0, 0)
            if self.failure == "old_packet":
                self.frozen_time = clock.monotonic()
            if self.failure == "stale":
                self.frozen_time = clock.monotonic() - 1.
            return sent + 1 if self.failure == "wrong_ack" else sent

    def stop_arm(self, mode):
        with self.lock:
            self.stops.append(mode)
            if len(self.stops) > 1:
                self.stop_after_start.set()


class CoordinatedTests(unittest.TestCase):
    def setUp(self):
        self.io = ProbeIO()
        self.logs = []
        self.rows = prediction()

    def start(self, *, log=None, **options):
        self.controller = ExecutionController(
            self.io, self.io, profile(**options), log or self.logs.append,
            retire_stopped_observation=True, synchronized_probe=True,
        )
        self.controller.start()
        self.addCleanup(self.controller.stop)
        self.addCleanup(self.io.release.set)
        self.snapshot = self.controller.freeze_for_observation()

    def play(self):
        return self.controller.execute_chunk(self.rows, self.snapshot, clock.monotonic())

    def play_blocked(self):
        self.io.release.clear()
        self.results = []

        def run():
            try:
                self.results.append(self.play())
            except Exception as error:
                self.results.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.assertTrue(self.io.entered.wait(2.))
        self.assertTrue(self.io.holding.wait(1.))
        return thread

    def test_probe_is_explicit_and_limited_to_50_points_and_stop_mode(self):
        for enabled, retire, updates in [(1, True, {}), (True, False, {}),
                                         (True, True, {"execute_steps": 40}),
                                         (True, True, {"command_hz": 60}),
                                         (True, True, {"stop_between_chunks": False})]:
            with self.subTest(options=updates), self.assertRaises(ValueError):
                ExecutionController(self.io, self.io, profile(**updates),
                                    retire_stopped_observation=retire, synchronized_probe=enabled)

    def test_50_targets_and_final_opening_survive_delayed_gripper_and_log(self):
        # Simulate scheduling latency on the last ACK before the worker
        # publishes completion. The arm must never see a half-published ACK.
        at_final_log = threading.Event()
        release_log = threading.Event()

        def logger(event):
            self.logs.append(event)
            if event["event"] == "gripper_command" and event["sent"] == 117:
                at_final_log.set()
                release_log.wait(2.)

        self.start(log=logger)
        self.addCleanup(release_log.set)
        thread = self.play_blocked()
        self.assertTrue(self.controller.gripper_inflight)
        with self.io.lock:
            self.assertEqual(len(self.io.calls), 1)
            count = self.io.calls[0][1]
            holds = self.io.commands[count:].copy()
        self.assertGreaterEqual(len(holds), 4)
        for q in holds:
            np.testing.assert_array_equal(q, self.rows[0, :7])
        self.io.release.set()
        self.assertTrue(at_final_log.wait(4.))
        self.assertFalse(self.io.stop_after_start.wait(.06))
        release_log.set()
        thread.join(2.)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(self.results), 1)
        result = self.results[0]
        self.assertIsInstance(result, dict, repr(result))
        self.assertEqual(result["executed_steps"], 50)
        self.assertTrue(result["stop_acknowledged"])
        self.assertFalse(result["physical_stop_confirmed"])
        details = result["coordination"]
        self.assertEqual(details["gripper_requests"], 3)
        self.assertEqual(details["gripper_replies"], 3)
        self.assertEqual(details["last_gripper_feedback"], 117)
        self.assertGreaterEqual(details["held_ticks"], 4)
        self.assertEqual(len(self.io.commands), details["planned_arm_ticks"] + details["held_ticks"])
        self.assertEqual(self.io.stops, ["slow_stop", "slow_stop"])
        self.assertEqual([call[0] for call in self.io.calls], [101, 100, 117])
        for (_, _, pose), i in zip(self.io.calls, [0, 18, 49]):
            np.testing.assert_array_equal(pose, self.rows[i, :7])
        events = [e for e in self.logs if e["event"] == "model_action"]
        self.assertEqual([e["model_step"] for e in events], list(range(50)))
        self.assertEqual([e["model_step"] for e in events if e["gripper_planned"]], [0, 18, 49])
        np.testing.assert_array_equal([e["target_joints_deg"] for e in events], self.rows[:, :7])
        np.testing.assert_array_equal(self.io.commands[-1], self.rows[-1, :7])
        self.controller.stop()
        report = self.controller.timing_report()
        self.assertTrue(report["complete"])
        self.assertIsNone(report["execution_fault"])
        calls = [c for c in report["calls"] if c["operation"] == "command_gripper"]
        self.assertEqual([c["sent"] for c in calls], [101, 100, 117])
        self.assertTrue(any(calls[0]["entered_at_s"] < tick["joint_call_entered_at_s"]
                            < calls[0]["returned_at_s"]
                            for tick in report["ticks"] if "joint_call_entered_at_s" in tick))

    def test_user_stop_during_pending_ack_stops_arm_before_worker_returns(self):
        self.start()
        thread = self.play_blocked()
        self.controller.request_stop()
        self.assertTrue(self.io.stop_after_start.wait(1.))
        self.assertTrue(self.controller.gripper_inflight)
        thread.join(1.)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(self.results[0], ExecutionFault)
        count = len(self.io.commands)
        self.io.release.set()
        self.controller.stop()
        self.assertTrue(self.controller.shutdown_complete)
        self.assertEqual(len(self.io.commands), count)
        self.assertEqual(len(self.io.calls), 1)
        self.assertEqual(self.io.stops, ["slow_stop"] * 2)
        self.assertFalse(self.controller._playback.completed)

    def test_local_stop_after_dequeue_before_sdk_cancels_the_gripper_target(self):
        self.start()
        timing = self.controller._timing
        begin = timing.begin_call
        at_dispatch = threading.Event()

        def stop_on_gripper(operation, **fields):
            call_id = begin(operation, **fields)
            if operation == "command_gripper":
                at_dispatch.set()
                self.controller.request_stop()
            return call_id

        timing.begin_call = stop_on_gripper
        with self.assertRaises(ExecutionFault):
            self.play()
        self.controller.stop()
        self.assertTrue(at_dispatch.is_set())
        self.assertEqual(self.io.calls, [])
        self.assertFalse(self.io.entered.is_set())
        self.assertFalse(self.controller.gripper_inflight)
        self.assertEqual(self.io.stops, ["slow_stop", "slow_stop"])
        self.assertFalse(any(e["event"] == "gripper_command" for e in self.logs))
        report = self.controller.timing_report()
        self.assertTrue(report["complete"])
        attempt, = [row for row in report["calls"] if row["operation"] == "command_gripper"]
        self.assertTrue(attempt["cancelled_before_call"])
        self.assertFalse(attempt["succeeded"])
        self.assertNotIn("sent", attempt)

    def test_local_stop_at_joint_dispatch_cancels_both_parts_of_waypoint(self):
        self.start()
        timing = self.controller._timing
        mark = timing.mark_tick
        at_dispatch = threading.Event()

        def stop_at_first_waypoint(*args, **fields):
            mark(*args, **fields)
            if args and args[0] == "joint_call" and len(self.io.commands) == 4:
                at_dispatch.set()
                self.controller.request_stop()

        timing.mark_tick = stop_at_first_waypoint
        with self.assertRaises(ExecutionFault):
            self.play()
        self.controller.stop()
        self.assertTrue(at_dispatch.is_set())
        self.assertEqual(len(self.io.commands), 4)
        self.assertEqual(self.io.calls, [])
        self.assertFalse(any(e["event"] == "model_action" for e in self.logs))
        self.assertEqual(self.io.stops, ["slow_stop", "slow_stop"])
        report = self.controller.timing_report()
        self.assertTrue(report["complete"])
        tick, = [row for row in report["ticks"] if row.get("cancelled_before_call")]
        self.assertFalse(tick["command_attempted"])
        self.assertNotIn("joint_call_returned_at_s", tick)

    def assert_first_grip_failure(self, mode, message, **config):
        self.io.failure = mode
        self.start(**config)
        with self.assertRaisesRegex(ExecutionFault, message):
            self.play()
        self.controller.stop()
        self.assertEqual(len(self.io.calls), 1)
        self.assertFalse(self.controller._playback.completed)
        self.assertEqual(self.io.stops, ["slow_stop", "slow_stop"])
        self.assertEqual([e["model_step"] for e in self.logs if e["event"] == "model_action"], [0])
        np.testing.assert_array_equal(self.io.commands[-1], self.rows[0, :7])

    def test_wrong_acknowledged_target_not_accepted(self):
        self.assert_first_grip_failure("wrong_ack", "Unexpected gripper")

    def test_drive_status_three_cannot_be_mistaken_for_position_arrival(self):
        self.assert_first_grip_failure("force_stop", r"RM\+ status")

    def test_setting_reply_without_position_arrival_times_out(self):
        self.assert_first_grip_failure("no_arrival", "position not reached",
                                       max_observation_age_s=.2)

    def test_position_observed_before_ack_is_not_confirmation(self):
        self.assert_first_grip_failure("old_packet", "fresh feedback",
                                       max_state_age_s=1., max_observation_age_s=.2)

    def test_stale_feedback_still_faults_during_gripper_wait(self):
        self.assert_first_grip_failure("stale", "stale")

    def test_failure_of_corresponding_joint_command_forbids_gripper(self):
        self.io.reject_joint_at = 4  # t=0, 1, 2, 3 succeed. First waypoint at tick 4.
        self.start()
        with self.assertRaisesRegex(ExecutionFault, "fake joint rejection"):
            self.play()
        self.controller.stop()
        self.assertEqual(self.io.calls, [])
        self.assertEqual(len(self.io.commands), 4)
        self.assertFalse(any(e["event"] == "model_action" for e in self.logs))

    def test_position_drift_during_inference_fails_before_any_write(self):
        self.start()
        self.io.raw[7] = 99
        with self.assertRaisesRegex(ExecutionFault, "moved during inference"):
            self.play()
        self.assertEqual((self.io.calls, self.io.commands), ([], []))

    def test_invalid_or_missing_plus_fields_prevent_dispatch(self):
        self.start()
        for info in [PlusStatus(), PlusStatus(0, 2, None, 0), PlusStatus(1, 2, 0, 0),
                     PlusStatus(0, 2, 4, 0), PlusStatus(0, 2, 0, 1), PlusStatus(0, 3, 0, 0)]:
            self.io.status = info
            with self.subTest(status=info), self.assertRaises(ExecutionFault):
                self.controller.ready_for_capture(0.)
        self.io.status = PlusStatus(0, 1, 0, 0)
        self.assertFalse(self.controller.ready_for_capture(0.))
        self.io.status = PlusStatus()
        with self.assertRaises(ExecutionFault):
            self.play()
        self.assertEqual((self.io.calls, self.io.commands), ([], []))

    def test_first_tick_rechecks_live_pose_and_rejects_unrequested_movement(self):
        pose = self.io.get_state(0., 1.)
        block = CoordinatedBlock(self.rows, pose, pose, ExecutionConfig.from_mapping(profile()),
                                 clock.monotonic())
        self.io.raw[0] += .5
        with self.assertRaisesRegex(ExecutionFault, "Start changed"):
            block.next_target(self.io.get_state(0., 1.), clock.monotonic())
        self.io.raw[0] -= .5
        block.next_target(self.io.get_state(0., 1.), clock.monotonic())
        self.io.raw[7] += 10
        with self.assertRaisesRegex(ExecutionFault, "Unrequested gripper"):
            block.next_target(self.io.get_state(0., 1.), clock.monotonic())

    def test_negative_tick_never_falls_through_to_final_pose_as_a_hold(self):
        # The initial offset fits the first-cycle spacing but exceeds this
        # artificial tracking constraint. There is no previous target to hold.
        cfg = ExecutionConfig.from_mapping(profile(max_tracking_error_deg=.1))
        pose = self.io.get_state(0., 1.)
        block = CoordinatedBlock(self.rows, pose, pose, cfg, clock.monotonic())
        self.io.raw[0] += .2
        with self.assertRaises(ExecutionFault):
            block.next_target(self.io.get_state(0., 1.), clock.monotonic())
        self.assertEqual(block.tick, -1)

    def test_gripper_target_requires_new_packet_after_ack_and_idle_state(self):
        pose = self.io.get_state(0., 1.)
        now = pose.received_at_s
        cfg = ExecutionConfig.from_mapping(profile())
        block = CoordinatedBlock(self.rows, pose, pose, cfg, now)
        for _ in range(block.plan.waypoint_ticks[0]+1):
            _, step = block.next_target(pose, now)
        self.assertTrue(step.send)
        block.acknowledged(101, now+.1)
        raw = pose.raw_state.copy()
        raw[7] = 101
        for stamp, info, speed in [(now+.1, IDLE, 0), (now+.11, PlusStatus(0, 1, 0, 0), 0),
                                   (now+.12, IDLE, 1)]:
            raw[32] = speed
            target, step = block.next_target(RobotSnapshot(raw, stamp, 2, info), stamp)
            self.assertIsNone(step)
            np.testing.assert_array_equal(target, self.rows[0, :7])
            self.assertEqual(block.index, 0)
        raw[32] = 0
        block.next_target(RobotSnapshot(raw, now+.13, 3, IDLE), now+.13)
        self.assertIsNotNone(block.grip_requested)
        block.next_target(RobotSnapshot(raw, now+.18, 4, IDLE), now+.18)
        self.assertIsNone(block.grip_requested)
        self.assertEqual(block.tick, block.plan.waypoint_ticks[0]+1)

    def test_tracking_fault_prevents_subsequent_steps(self):
        self.start()
        thread = self.play_blocked()
        with self.io.lock:
            self.io.raw[5] -= 20
        self.assertTrue(self.io.stop_after_start.wait(1.))
        self.io.release.set()
        thread.join(1.)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(self.results[0], ExecutionFault)
        self.assertIn("Tracking lost", str(self.results[0]))
        self.assertEqual(len(self.io.calls), 1)


if __name__ == "__main__":
    unittest.main()
