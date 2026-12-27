"""Diagnostic tests stay entirely offline: no SDK imports or device connections."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client.robot_io import RM75StateBuffer, RobotSnapshot


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diagnostic = load_script('check_robot_feedback')
environment = load_script('check_environment')


class DiagnosticTests(unittest.TestCase):
    def test_history_is_optional_and_bounded(self):
        buffer = RM75StateBuffer(history_capacity=2)
        state = np.zeros(56, dtype=np.float32)
        with patch('client.robot_io.parse_raw_state', return_value=state):
            with patch('client.robot_io.clock.monotonic', side_effect=[10., 10.01, 10.02]):
                for _ in range(3):
                    buffer.callback(None)
        self.assertEqual([sample.sequence for sample in buffer.history()], [2, 3])
        disabled = RM75StateBuffer()
        with patch('client.robot_io.parse_raw_state', return_value=state):
            disabled.callback(None)
        self.assertEqual(disabled.history(), [])

    def test_interval_statistics_and_rpm_are_not_rescaled(self):
        state = np.zeros(56, dtype=np.float32)
        state[19] = 2.5
        samples = [RobotSnapshot(state, 10. + i * .01, i + 1) for i in range(5)]
        report = diagnostic.summarize_feedback(samples, 9., 11.)
        self.assertAlmostEqual(report['observed_feedback_hz'], 100.)
        self.assertAlmostEqual(report['callback_interval_ms']['p95'], 10.)
        self.assertEqual(report['channels'][19]['units'], 'RPM')
        self.assertEqual(report['channels'][19]['max'], 2.5)

    def test_callback_summary_preserves_ten_ms_intervals_with_distinct_clock_origins(self):
        # Windows 3.11's coarse clock has a different origin. A mixed clock
        # would omit every sample from this perf_counter-based capture window.
        buffer = RM75StateBuffer(history_capacity=3)
        with patch('client.robot_io.parse_raw_state', return_value=np.zeros(56, np.float32)), \
             patch('time.monotonic', return_value=10.), \
             patch('shared.clock.time.perf_counter', side_effect=[1000., 1000.01, 1000.02]):
            for _ in range(3):
                buffer.callback(None)
        report = diagnostic.summarize_feedback(buffer.history(), 1000., 1000.02)
        self.assertEqual(report['valid_samples_in_window'], 3)
        self.assertAlmostEqual(report['observed_feedback_hz'], 100.)
        self.assertAlmostEqual(report['callback_interval_ms']['p50'], 10.)
        self.assertEqual(report['callback_interval_ms']['nonpositive_interval_count'], 0)
        self.assertEqual(report['clock_info']['function'], 'time.perf_counter')

    def test_only_limit_getters_are_called(self):
        arm = MagicMock()
        arm.rm_get_joint_min_pos.return_value = (0, [-100.] * 7)
        arm.rm_get_joint_max_pos.return_value = (0, [100.] * 7)
        arm.rm_get_joint_max_speed.return_value = (0, [30.] * 7)
        report = diagnostic.query_controller_limits(arm)
        self.assertEqual(report['errors'], [])
        self.assertEqual(report['queries']['joint_max_speed_deg_s']['units'], 'degree/second')
        self.assertEqual([call[0] for call in arm.method_calls],
                         ['rm_get_joint_min_pos', 'rm_get_joint_max_pos', 'rm_get_joint_max_speed'])

    def test_limit_failure_is_preserved_not_replaced_with_guesses(self):
        arm = types.SimpleNamespace(
            rm_get_joint_min_pos=lambda: (1, [0.] * 7),
            rm_get_joint_max_pos=lambda: (0, [100.] * 6),
        )
        report = diagnostic.query_controller_limits(arm)
        self.assertEqual(len(report['errors']), 3)
        self.assertEqual(report['queries']['joint_min_deg']['return_code'], 1)
        self.assertIsNone(report['queries']['joint_min_deg']['values'])

    def test_environment_check_uses_metadata_only(self):
        with tempfile.TemporaryDirectory() as directory:
            requirements = Path(directory) / 'requirements.txt'
            requirements.write_text('numpy==2.2.6\n# ignored\n', encoding='utf-8')
            with patch.object(environment.importlib.metadata, 'version', return_value='2.2.6'):
                with patch.object(environment.sys, 'version_info', (3, 11, 1)):
                    report = environment.inspect_environment(requirements)
            self.assertTrue(report['passed'])
            self.assertEqual(report['installed'], {'numpy': '2.2.6'})


if __name__ == '__main__':
    unittest.main()
