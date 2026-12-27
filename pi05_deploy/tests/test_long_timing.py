"""Offline tests for opt-in control diagnostics. All robot objects are fakes."""
import unittest

from client.execution import ExecutionController, ExecutionFault
from shared import clock
from tests.test_execution import FakeRobot, actions, configuration


class LongTimingTests(unittest.TestCase):
    def controller(self, log=None, **options):
        return ExecutionController(FakeRobot(), FakeRobot(),
                                   configuration(stop_between_chunks=True), log,
                                   retire_stopped_observation=True, **options)

    def test_opt_in_and_unchanged_default(self):
        for opts in ({}, {'long_trace': False}):
            ctl = self.controller(**opts)
            self.assertEqual(ctl.timing_report()['capacity'], {'ticks': 512, 'calls': 256})
        for invalid in ('true', 1, None):
            with self.assertRaisesRegex(ValueError, 'long_trace'):
                self.controller(long_trace=invalid)

    def test_eight_minutes_at_100hz_without_eviction(self):
        ctl = self.controller(long_trace=True)
        # Inject a synthetic time axis, without starting any worker or sleeping.
        for i in range(8 * 60 * 100):
            stamp = i / 100
            ctl._timing.begin_tick(stamp, stamp)
            ctl._timing.finish_tick()
        for i in range(2101):  # 100 x 20 gripper calls and 101 slow stops
            token = ctl._timing.begin_call('fake')
            ctl._timing.finish_call(token)
        report = ctl.timing_report()
        self.assertEqual(report['capacity'], {'ticks': 120_000, 'calls': 4096})
        self.assertEqual(len(report['ticks']), 48_000)
        self.assertEqual(report['ticks'][0]['tick_id'], 1)
        self.assertEqual(report['ticks'][-1]['tick_id'], 48_000)
        self.assertEqual(len(report['calls']), 2101)
        for key in ('ticks_evicted', 'calls_evicted', 'diagnostic_errors'):
            self.assertEqual(report['counters'][key], 0)
        self.assertEqual(ctl.robot.commands, [])

    def test_two_blocks_and_rejection_before_an_unsafe_step(self):
        log = []
        ctl = self.controller(log.append, long_trace=True)
        ctl.start()
        try:
            for _ in range(2):
                obs = ctl.freeze_for_observation()
                result = ctl.execute_chunk(actions(), obs, clock.monotonic())
                self.assertEqual(result['executed_steps'], 20)
                self.assertTrue(result['stop_acknowledged'])
            count = len(ctl.robot.commands)
            obs = ctl.freeze_for_observation()
            bad = actions()
            bad[7, 0] += 3
            with self.assertRaisesRegex(ExecutionFault, 'per-step'):
                ctl.execute_chunk(bad, obs, clock.monotonic())
            self.assertEqual(len(ctl.robot.commands), count)
        finally:
            ctl.stop()
        self.assertEqual([e['model_step'] for e in log if e['event'] == 'model_action'],
                         list(range(20)) * 2)
        self.assertEqual(ctl.robot.stops, ['slow_stop'] * 3)
        report = ctl.timing_report()
        self.assertTrue(report['complete'])
        self.assertEqual(report['counters']['ticks_evicted'], 0)
