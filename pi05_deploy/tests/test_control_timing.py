"""Timing diagnostics use fake devices; no network or hardware access."""
import threading
import time
import unittest

from client.control_timing import ControlTiming
from client.execution import ExecutionController, ExecutionFault
from shared import clock
from tests.test_execution import FakeRobot, actions, configuration


class RingTests(unittest.TestCase):
    def test_bounded_history_and_active_snapshot_are_independent(self):
        recorder = ControlTiming(tick_capacity=3, call_capacity=2)
        for index in range(8):
            recorder.begin_tick(index, index + .001)
            recorder.mark_tick("joint_call", joint_call_entered_at_s=float(index))
            recorder.mark_tick(joint_call_returned_at_s=index + .01)
            recorder.finish_tick()
            call = recorder.begin_call("gripper")
            recorder.finish_call(call)
        recorder.begin_tick(9., 9.001)
        recorder.mark_tick("feedback_read")
        active_call = recorder.begin_call("blocked_gripper")
        snapshot = recorder.snapshot()
        self.assertEqual(len(snapshot['ticks']), 3)
        self.assertEqual(len(snapshot['calls']), 2)
        self.assertEqual(snapshot['counters']['ticks_evicted'], 5)
        self.assertEqual(snapshot['counters']['calls_evicted'], 6)
        self.assertEqual(snapshot['active_tick']['phase'], 'feedback_read')
        self.assertNotIn('returned_at_s', snapshot['active_calls'][0])
        snapshot['active_tick']['phase'] = 'tampered'
        snapshot['ticks'][0]['tick_id'] = -1
        snapshot['active_calls'][0]['operation'] = 'tampered'
        fresh = recorder.snapshot()
        self.assertEqual(fresh['active_tick']['phase'], 'feedback_read')
        self.assertGreater(fresh['ticks'][0]['tick_id'], 0)
        self.assertEqual(fresh['active_calls'][0]['operation'], 'blocked_gripper')
        recorder.finish_call(active_call)
        recorder.finish_tick()

    def test_snapshot_during_other_thread_recording(self):
        recorder = ControlTiming(8, 8)
        started, release = threading.Event(), threading.Event()
        def record():
            call = recorder.begin_call("blocked_call")
            started.set()
            release.wait(1)
            recorder.finish_call(call)
            for index in range(100):
                recorder.begin_tick(index, index)
                recorder.finish_tick()
        worker = threading.Thread(target=record)
        worker.start()
        try:
            self.assertTrue(started.wait(.5))
            self.assertEqual(len(recorder.snapshot()['active_calls']), 1)
            release.set()
            while worker.is_alive():
                self.assertLessEqual(len(recorder.snapshot()['ticks']), 8)
        finally:
            release.set()
            worker.join(1)
        self.assertFalse(recorder.snapshot()['active_calls'])


class ExecutionTimingTests(unittest.TestCase):
    def run_faulting_chunk(self, robot, logger):
        ctl = ExecutionController(robot, FakeRobot(),
                                  configuration(stop_between_chunks=True, execute_steps=2,
                                                motion_thresholds_enabled=False,
                                                max_command_lag_s=.03), logger)
        ctl.start()
        try:
            obs = ctl.freeze_for_observation()
            with self.assertRaisesRegex(ExecutionFault, 'Arm command or logging exceeded'):
                ctl.execute_chunk(actions(), obs, clock.monotonic())
        finally:
            ctl.stop()
        report = ctl.timing_report()
        self.assertTrue(report['complete'])
        self.assertEqual(robot.stops, ['slow_stop', 'slow_stop'])
        fault = next(tick for tick in report['ticks'] if tick['result'] == 'fault')
        self.assertEqual(fault['overrun_site'], 'after_command_or_log')
        return report, fault

    def test_slow_joint_call_is_distinct_from_logger_delay(self):
        robot = FakeRobot()
        original = robot.command_joints
        def slow_joint(target):
            time.sleep(.06)
            original(target)
        robot.command_joints = slow_joint
        _, fault = self.run_faulting_chunk(robot, lambda event: None)
        self.assertGreaterEqual(fault['durations']['joint_call_wall_s'], .05)
        self.assertLess(fault['durations']['log_callback_wall_s'], .03)
        self.assertTrue(fault['command_returned'])

    def test_slow_logger_is_distinct_from_joint_call_delay(self):
        def slow_logger(event):
            if event['event'] == 'model_action':
                time.sleep(.06)
        _, fault = self.run_faulting_chunk(FakeRobot(), slow_logger)
        self.assertGreaterEqual(fault['durations']['log_callback_wall_s'], .05)
        self.assertLess(fault['durations']['joint_call_wall_s'], .03)
        self.assertEqual(fault['fault_phase'], 'log_callback')

    def test_gripper_call_intervals_and_held_target_ticks_are_recorded(self):
        robot, gripper = FakeRobot(), FakeRobot()
        original = gripper.command_gripper
        def slow_gripper(target):
            time.sleep(.12)
            return original(target)
        gripper.command_gripper = slow_gripper
        events = []
        ctl = ExecutionController(robot, gripper,
                                  configuration(stop_between_chunks=True, execute_steps=10), events.append)
        ctl.start()
        try:
            obs = ctl.freeze_for_observation()
            ctl.execute_chunk(actions(), obs, clock.monotonic())
        finally:
            ctl.stop()
        report = ctl.timing_report()
        call = next(call for call in report['calls'] if call['operation'] == 'command_gripper')
        self.assertGreaterEqual(call['wall_duration_s'], .1)
        attempts = [tick for tick in report['ticks'] if tick['command_attempted']]
        self.assertGreater(len(attempts), 10)  # Includes repeated held targets.
        self.assertEqual(sum(event['event'] == 'model_action' for event in events), 10)
        overlapping = [tick for tick in attempts
                       if call['entered_at_s'] <= tick['joint_call_entered_at_s'] < call['returned_at_s']]
        self.assertGreater(len(overlapping), 1)
        self.assertNotEqual(call['thread_id'], attempts[0]['thread_id'])
        self.assertTrue(all(tick['joint_call_returned_at_s'] >= tick['joint_call_entered_at_s']
                            for tick in attempts))
        self.assertEqual(sum(call['operation'] == 'stop_arm' for call in report['calls']), 2)

    def test_inflight_joint_call_snapshot_is_incomplete_and_does_not_wait_for_sdk(self):
        robot = FakeRobot()
        entered, release = threading.Event(), threading.Event()
        original = robot.command_joints
        def blocked_joint(target):
            entered.set()
            release.wait(1)
            original(target)
        robot.command_joints = blocked_joint
        ctl = ExecutionController(robot, FakeRobot(), configuration(max_command_lag_s=.5))
        ctl.start()
        try:
            self.assertTrue(entered.wait(.5))
            report = ctl.timing_report()
            self.assertFalse(report['complete'])
            self.assertFalse(report['workers_stopped'])
            self.assertEqual(report['active_tick']['phase'], 'joint_call')
            self.assertIn('joint_call_entered_at_s', report['active_tick'])
            self.assertNotIn('joint_call_returned_at_s', report['active_tick'])
        finally:
            release.set()
            ctl.stop()
        self.assertTrue(ctl.timing_report()['complete'])


if __name__ == '__main__':
    unittest.main()
