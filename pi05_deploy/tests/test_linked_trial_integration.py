"""Exercise the attended two-block path locally. All device and policy I/O is fake."""
from argparse import Namespace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_client
from client.execution import ExecutionFault
from client.robot_io import RM75StateBuffer
from client.settings import load_settings
from shared import clock
from shared.contract import IMAGE_KEYS, ROOT
from tests.test_block_pipeline import FakeHardware
from tests.test_capture import data


class SettlingRig(FakeHardware):
    """Each stop returns early. Feedback continues to indicate motion for 120 ms."""

    moving_s = .12
    fail_after_first = False
    drift_during_inference = False
    drift_size = .1

    def robot_factory(self, config, **kwargs):
        robot = super().robot_factory(config, **kwargs)
        if not kwargs.get('enable_realtime_push', True):
            return robot
        buffer = robot.state_buffer = RM75StateBuffer(config['feedback_history_capacity'])
        original_stop = robot.stop_arm
        moving_until = float('inf')

        def stop(mode):
            nonlocal moving_until
            original_stop(mode)
            moving_until = clock.monotonic() + self.moving_s

        def read(timeout_s, max_age_s):
            with self.lock:
                sample = data()
                sample['joint_status']['joint_position'] = self.joints.copy()
                sample['joint_status']['joint_speed'] = [float(clock.monotonic() < moving_until)] * 7
                sample['force_sensor']['force'][0] = self.stop_acks
                sample['plus_state_info']['pos'][0] = 100
                buffer.callback(sample)
                return buffer.get_state(timeout_s, max_age_s)

        robot.stop_arm, robot.get_state = stop, read
        return robot

    def policy_factory(self, *args, **kwargs):
        policy = super().policy_factory(*args, **kwargs)
        original_infer = policy.infer

        def infer(observation):
            if self.drift_during_inference:
                with self.lock:
                    self.joints[5] += self.drift_size
            response = original_infer(observation)
            # Small steps relative to the newly observed position in each block.
            response['actions'][:, :7] = observation['observation.state'][:7] + (
                .01 * np.arange(1, 51)[:, None])
            self.predictions[-1] = response['actions'].copy()
            return response

        policy.infer = infer
        return policy

    def camera_factory(self, config, **kwargs):
        rig = super().camera_factory(config, **kwargs)
        original_read = rig.read_frames

        def read(timeout_s):
            if self.fail_after_first and self.stop_acks == 2:
                raise RuntimeError('simulated camera failure after first block')
            return original_read(timeout_s)

        rig.read_frames = read
        return rig


class LinkedTrialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = Namespace(command='run', task='pull_out_lu', chunks=2,
                              capture_dir=Path(tmp.name), episode_id='test-linked')
        self.config = load_settings(ROOT / 'configs/deployment.json')
        self.config['confirmations']['autodl_inference'] = True
        self.config['execution'].update(motion_thresholds_enabled=True, execute_steps=20)
        self.config['manual_trial'] = dict(episode_id=self.args.episode_id, task=self.args.task,
                                           max_chunks=2, playback_steps=20, preview_steps=40,
                                           wait_for_feedback=True)
        self.guard = Mock()
        self.rig = SettlingRig()
        for path, factory in [('client.robot_io.RM75Robot', self.rig.robot_factory),
                              ('client.gripper_process.GripperProcess', self.rig.gripper_factory),
                              ('client.cameras.CameraRig', self.rig.camera_factory),
                              ('run_client.PolicyClient', self.rig.policy_factory)]:
            substitute = patch(path, side_effect=factory)
            substitute.start()
            self.addCleanup(substitute.stop)
        windows = patch.object(run_client.platform, 'system', return_value='Windows')
        windows.start()
        self.addCleanup(windows.stop)

    def read_result(self):
        session, = (self.args.capture_dir / self.args.episode_id).iterdir()
        log = [json.loads(line) for line in (session / 'events.jsonl').read_text().splitlines()]
        completion = json.loads((session / 'completion.json').read_text())
        self.assertEqual(completion['cleanup_errors'], [])
        self.assertTrue(completion['sdk_workers_stopped'])
        self.assertTrue((session / 'feedback.npz').is_file())
        self.assertTrue((session / 'joint_commands.npz').is_file())
        return log, completion['failure']

    def test_new_state_and_all_three_frames_after_each_window_and_recorded_tail(self):
        run_client.hardware(self.config, self.args, before_playback=self.guard)
        log, failure = self.read_result()
        self.assertIsNone(failure)
        self.assertEqual(self.guard.call_count, 2)
        windows = [e for e in log if e['event'] == 'feedback_window']
        self.assertEqual([w['final'] for w in windows], [False, False, True])
        for window in windows:
            self.assertEqual(set(window['frame_received_s']), set(IMAGE_KEYS))
            self.assertGreater(min(window['frame_received_s'].values()),
                               window['end_s'] + (.2 if window['final'] else 0))
            self.assertFalse(window['physical_stop_confirmed'])
        blocks = [e for e in log if e['event'] == 'chunk_complete']
        self.assertEqual([e['executed_steps'] for e in blocks], [20, 20])
        self.assertTrue(all(e['physical_stop_confirmed'] is False for e in blocks))
        trace = self.rig.events
        acks = [e['at_s'] for e in trace if e['event'] == 'stop_ack']
        self.assertEqual(len(acks), 3)
        self.assertEqual(len(self.rig.observations), 2)
        for i, obs in enumerate(self.rig.observations):
            self.assertEqual(obs['observation.state'][13], i + 1)
            for key in IMAGE_KEYS:
                self.assertEqual(obs[key].max(), i + 1)
            earliest = acks[i] + self.rig.moving_s + .25
            self.assertGreaterEqual(self.guard.call_args_list[i].args[1].received_at_s, earliest)
            first_frame = next(e for e in trace if e['event'] == 'frames' and e['stop_acks'] == i + 1)
            self.assertGreaterEqual(first_frame['at_s'], earliest)
            response = next(e for e in trace if e['event'] == 'infer_returned' and e['index'] == i)
            sends = [e for e in trace if e['event'] == 'canfd' and acks[i] < e['at_s'] < acks[i + 1]]
            self.assertGreater(sends[0]['at_s'], response['at_s'])
            np.testing.assert_array_equal(sends[-1]['target'], self.rig.predictions[i][19, :7])
        self.assertFalse(any(e['event'] == 'canfd' and e['at_s'] > acks[-1] for e in trace))
        closed = next(e for e in trace if e['event'] == 'camera_close')
        self.assertGreaterEqual(closed['at_s'], acks[-1] + self.rig.moving_s + .25 + .2)

    def test_extended_settling_only_before_second_observation(self):
        self.config['manual_trial']['interblock_window_s'] = 1.25
        run_client.hardware(self.config, self.args, before_playback=self.guard)
        log, failure = self.read_result()
        self.assertIsNone(failure)
        windows = [e for e in log if e['event'] == 'feedback_window']
        self.assertEqual([w['required_duration_s'] for w in windows], [.25, 1.25, .25])
        second = windows[1]
        self.assertGreaterEqual(second['end_s']-second['start_s'], 1.25)
        self.assertGreaterEqual(second['samples'], 100)
        self.assertGreater(min(second['frame_received_s'].values()), second['end_s'])
        checks = [e for e in log if e['event']=='feedback_check']
        self.assertEqual([c['phase'] for c in checks], ['frozen','before_playback']*2)
        self.assertTrue(all(c['accepted'] and c['limit_deg']==.01 for c in checks))
        self.assertEqual(checks[-1]['first_sequence'], second['first_sequence'])
        self.assertEqual([e['executed_steps'] for e in log if e['event']=='chunk_complete'],[20,20])

    def test_attended_snapshot_checks_with_real_buffer_and_missing_second_camera(self):
        self.args.chunks = 100
        self.config['manual_trial'].update(max_chunks=100, interblock_window_s=1.25,
                                            confirmation='operator_click_on_site', mode='attended_full',
                                            angle_check='rolling_and_snapshot', window_spread_deg=.5)
        self.rig.fail_after_first = True
        with self.assertRaisesRegex(RuntimeError, 'simulated camera failure'):
            run_client.hardware(self.config, self.args, before_playback=self.guard,
                                attendant=Mock(stop_requested=False))
        log, failure = self.read_result()
        self.assertIn('simulated camera failure', failure)
        checks = [e for e in log if e['event'] == 'feedback_check']
        self.assertEqual([c['phase'] for c in checks], ['frozen', 'before_playback'])
        self.assertTrue(all(c['angle_check'] == 'rolling_and_snapshot' and c['accepted']
                            and c['limit_deg'] == .5 and c['snapshot_limit_deg'] == .01
                            and c['snapshot_drift_deg'] == [0.] * 7 for c in checks))
        self.assertEqual([e['window_spread_deg'] for e in log if e['event'] == 'feedback_window'], [.5])
        self.assertEqual([e['executed_steps'] for e in log if e['event']=='chunk_complete'], [20])
        self.assertEqual(len(self.rig.predictions), 1)
        self.assertEqual(self.rig.stop_acks, 2)

    def test_record_only_logs_drift_and_uses_current_feedback_for_action_checks(self):
        self.args.chunks = 100
        self.config['manual_trial'].update(max_chunks=100, interblock_window_s=1.25,
                                           confirmation='operator_click_on_site', mode='attended_full',
                                           angle_check='record_only', window_spread_deg=.5)
        self.rig.fail_after_first = self.rig.drift_during_inference = True
        self.rig.drift_size = .064
        with self.assertRaisesRegex(RuntimeError, 'simulated camera failure'):
            run_client.hardware(self.config, self.args, before_playback=self.guard,
                                attendant=Mock(stop_requested=False))
        log, failure = self.read_result()
        checks = [e for e in log if e['event'] == 'feedback_check']
        self.assertEqual([c['would_exceed_snapshot'] for c in checks], [False, True])
        self.assertTrue(all(c['accepted'] and c['record_angles_only'] for c in checks))
        self.assertEqual([e['executed_steps'] for e in log if e['event']=='chunk_complete'], [20])
        self.assertEqual(len(self.rig.predictions), 1)

    def test_record_only_retains_first_step_check_against_latest_feedback(self):
        self.args.chunks = 100
        self.config['manual_trial'].update(max_chunks=100, interblock_window_s=1.25,
                                           confirmation='operator_click_on_site', mode='attended_full',
                                           angle_check='record_only', window_spread_deg=.5)
        self.rig.drift_during_inference = True
        self.rig.drift_size = 1.2
        with self.assertRaises(ExecutionFault):
            run_client.hardware(self.config, self.args, before_playback=self.guard,
                                attendant=Mock(stop_requested=False))
        log, failure = self.read_result()
        check = [e for e in log if e['event'] == 'feedback_check'][-1]
        self.assertTrue(check['accepted'] and check['would_exceed_snapshot'] and check['would_exceed_spread'])
        self.assertTrue(any(e['event'] == 'prediction_feedback' for e in log))
        self.assertFalse(any(e['event'] in ('canfd','gripper') for e in self.rig.events))

    def test_full_horizon_new_images_after_ack_without_settling_filters(self):
        self.config['manual_trial'].update(angle_check='after_stop_ack', mode='attended_full',
                                           max_chunks=40,
                                           playback_steps=50, preview_steps=50,
                                           confirmation='operator_click_on_site')
        self.config['execution'] = run_client.full_horizon_execution()
        self.args.chunks = 40
        self.rig.fail_after_first = True
        self.rig.drift_during_inference = True
        with self.assertRaisesRegex(RuntimeError, 'simulated camera failure'):
            run_client.hardware(self.config, self.args, before_playback=self.guard,
                                attendant=Mock(stop_requested=False))
        log, _ = self.read_result()
        self.assertFalse(any(e['event'] in ('feedback_check','feedback_window') for e in log))
        self.assertEqual([e['executed_steps'] for e in log if e['event']=='chunk_complete'], [50])
        self.assertEqual([e['model_step'] for e in log if e['event']=='model_action'], list(range(50)))
        image, = [e for e in log if e['event']=='observation_frames']
        self.assertGreater(min(image['frame_received_s'].values()), image['ready_s'])
        first_ack = next(e for e in self.rig.events if e['event']=='stop_ack')
        self.assertGreater(image['ready_s'], first_ack['at_s']+self.rig.moving_s)
        self.assertEqual(self.rig.stop_acks,2)
        self.assertEqual(len(self.rig.predictions),1)
        sends = [e for e in self.rig.events if e['event']=='canfd']
        np.testing.assert_array_equal(sends[-1]['target'], self.rig.predictions[0][49,:7])

    def test_missing_camera_between_blocks_prevents_new_inference_and_commands(self):
        self.rig.fail_after_first = True
        with self.assertRaisesRegex(RuntimeError, 'simulated camera failure'):
            run_client.hardware(self.config, self.args, before_playback=self.guard)
        log, failure = self.read_result()
        self.assertIn('simulated camera failure', failure)
        self.assertEqual(sum(e['event'] == 'chunk_complete' for e in log), 1)
        self.assertEqual(len(self.rig.observations), 1)
        self.assertEqual(self.rig.stop_acks, 2)
        ack = next(e for e in self.rig.events if e['event'] == 'stop_ack' and e['number'] == 2)
        self.assertFalse(any(e['event'] == 'canfd' and e['at_s'] > ack['at_s'] for e in self.rig.events))

    def test_change_while_waiting_for_prediction_discards_it_before_playback(self):
        self.rig.drift_during_inference = True
        with self.assertRaises(ExecutionFault):
            run_client.hardware(self.config, self.args, before_playback=self.guard)
        log, failure = self.read_result()
        self.assertIn('ExecutionFault', failure)
        refusal = [e for e in log if e['event']=='feedback_check'][-1]
        self.assertFalse(refusal['accepted'])
        self.assertGreater(refusal['spreads_deg'][5], .01)
        self.assertEqual(len(self.rig.predictions), 1)
        self.assertFalse(any(e['event'] == 'chunk_complete' for e in log))
        self.assertFalse(any(e['event'] in ('canfd', 'gripper') for e in self.rig.events))

    def test_tampered_launch_rejected_before_session_or_connections(self):
        for obj, key, value in [(vars(self.args), 'chunks', 3), (vars(self.args), 'chunks', 1),
                                (vars(self.args), 'task', 'pull_out_ld'),
                                (vars(self.args), 'episode_id', 'unregistered'),
                                (self.config['manual_trial'], 'max_chunks', 3),
                                (self.config['manual_trial'], 'preview_steps', 20),
                                (self.config['manual_trial'], 'playback_steps', 40),
                                (self.config['manual_trial'], 'wait_for_feedback', False),
                                (self.config['manual_trial'], 'interblock_window_s', .10),
                                (self.config['manual_trial'], 'window_spread_deg', .50),
                                (self.config['execution'], 'execute_steps', 21),
                                (self.config['execution'], 'motion_thresholds_enabled', False),
                                (self.config['execution'], 'stop_between_chunks', False),
                                (self.config['logging']['video'], 'enabled', False)]:
            with self.subTest(key=key, value=value), patch.dict(obj, {key: value}):
                with self.assertRaises(ValueError):
                    run_client.hardware(self.config, self.args, before_playback=self.guard)
        with self.assertRaises(ValueError):
            run_client.hardware(self.config, self.args)
        self.assertFalse(self.rig.events)
        self.assertFalse(list(self.args.capture_dir.iterdir()))


if __name__ == '__main__':
    unittest.main()
