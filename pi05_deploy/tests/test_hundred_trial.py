"""Accelerated orchestration only. Devices, controller, policy and feedback gates are fakes."""
import unittest
from unittest.mock import Mock, patch

from tests import test_linked_trial_integration as linked
import run_client
from shared.contract import IMAGE_KEYS


class HundredTrialTests(unittest.TestCase):
    def setUp(self):
        # Reuse the local buffer, fake camera rig, synthetic policy and temporary capture directory.
        case = linked.LinkedTrialTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        self.case = case
        self.args, self.config = case.args, case.config
        self.args.chunks = 100
        self.config['manual_trial'].update(max_chunks=100, interblock_window_s=1.25,
                                            confirmation='operator_click_on_site', mode='attended_full')
        self.attendant = Mock(stop_requested=False)
        self.guard = case.guard

        def replace(path, **kwargs):
            substitution = patch(path, **kwargs)
            fake = substitution.start()
            self.addCleanup(substitution.stop)
            return fake

        replace('tests.test_block_pipeline.time')  # suppress only the simulated network latency
        replace('run_client.save_prediction')
        self.factory = replace('client.execution.ExecutionController')
        self.controller = self.factory.return_value
        self.controller.stop.return_value = {'workers_stopped': True}
        self.controller.timing_report.return_value = {'complete': True}
        self.controller.start.side_effect = self.ack
        self.controller.freeze_for_observation.side_effect = self.snapshot
        self.controller.execute_chunk.side_effect = self.play
        self.windows = replace('client.feedback_window.wait_for_frames', side_effect=self.frames)
        self.verify = replace('client.feedback_window.verify_window')

    def ack(self):
        self.case.rig.stop_acks += 1

    def snapshot(self):
        robot = self.factory.call_args.args[0]
        return robot.get_state(timeout_s=0, max_age_s=.1)

    def frames(self, controller, buffer, cameras, limits, emit, *, index, final=False, **kwargs):
        return cameras.read_frames(timeout_s=0), {'index': index, 'final': final}

    def play(self, actions, snapshot, received_s):
        # The fake rig uses the ACK count to identify each new observation in all four inputs.
        index = self.controller.execute_chunk.call_count - 1
        self.assertEqual(self.guard.call_count, index + 1)
        self.assertIs(self.guard.call_args.args[0], actions)
        self.assertIs(self.guard.call_args.args[1], snapshot)
        self.assertEqual(snapshot.raw_state[13], index + 1)
        self.assertLessEqual(snapshot.received_at_s, received_s)
        for key in IMAGE_KEYS:
            self.assertEqual(self.case.rig.observations[index][key].max(), index + 1)
        self.ack()
        return {'executed_steps': self.config['execution']['execute_steps'],
                'stop_acknowledged': True, 'physical_stop_confirmed': False}

    def test_fifty_point_attended_trial(self):
        self.config['manual_trial'].pop('interblock_window_s')
        self.config['manual_trial'].update(angle_check='after_stop_ack', max_chunks=40,
                                          playback_steps=50, preview_steps=50)
        self.controller.gripper_inflight = False
        self.controller.between_chunks_ready = True
        self.args.chunks = 40
        self.config['execution'] = run_client.full_horizon_execution()
        with patch.dict(self.config['execution'], {'motion_thresholds_enabled': True}):
            with self.assertRaisesRegex(ValueError, 'cannot override'):
                self.run_trial()
        for field, value in [('max_chunks', 100), ('observation_deadline', 'never'),
                             ('playback_steps', 20), ('preview_steps', 40), ('angle_check', 'combined')]:
            with self.subTest(field=field), patch.dict(self.config['manual_trial'], {field:value}):
                with self.assertRaises(ValueError):
                    self.run_trial()
        self.factory.assert_not_called()
        self.run_trial()
        log, failure = self.case.read_result()
        self.assertIsNone(failure)
        self.assertFalse(self.factory.call_args.kwargs.get('fresh_until_first_command', False))
        self.assertFalse(self.factory.call_args.args[2]['motion_thresholds_enabled'])
        self.assertEqual([e['executed_steps'] for e in log if e['event']=='chunk_complete'], [50]*40)
        self.verify.assert_not_called()
        self.windows.assert_not_called()
        images = [e for e in log if e['event']=='observation_frames']
        self.assertEqual([i['index'] for i in images],list(range(41)))
        self.assertTrue(images[-1]['final'])
        self.assertTrue(all(min(i['frame_received_s'].values())>i['ready_s'] for i in images))
        self.controller.stop.assert_called_once()

    def run_trial(self):
        run_client.hardware(self.config, self.args, before_playback=self.guard, attendant=self.attendant)

    def test_hundred_fresh_predictions_then_tail_and_shutdown(self):
        self.config['manual_trial'].update(angle_check='record_only', window_spread_deg=.5)
        self.run_trial()
        log, failure = self.case.read_result()
        self.assertIsNone(failure)
        self.assertTrue(self.factory.call_args.kwargs['long_trace'])
        self.assertTrue(self.factory.call_args.kwargs['retire_stopped_observation'])
        self.attendant.attach.assert_any_call(self.controller.request_stop)
        self.assertTrue(self.attendant.check.called)
        self.assertTrue(self.attendant.progress.called)
        self.assertEqual(len(self.case.rig.predictions), 100)
        self.assertEqual(self.controller.execute_chunk.call_count, 100)
        self.assertEqual(self.verify.call_count, 200)
        self.assertTrue(all(call.kwargs['anchored'] for call in self.verify.call_args_list))
        self.assertTrue(all(call.kwargs['window_spread_deg'] == .5 and call.kwargs['record_angles_only'] for call in
                            self.verify.call_args_list + self.windows.call_args_list))
        self.assertEqual([(c.kwargs['index'], c.kwargs.get('final', False))
                          for c in self.windows.call_args_list],
                         [(i, False) for i in range(100)] + [(100, True)])
        self.assertEqual([(e['index'], e['executed_steps']) for e in log
                          if e['event'] == 'chunk_complete'], [(i, 20) for i in range(100)])
        self.controller.stop.assert_called_once()

    def test_third_prediction_rejected_without_retry(self):
        self.guard.side_effect = [None, None, RuntimeError('rejected third prediction')]
        with self.assertRaisesRegex(RuntimeError, 'rejected third prediction'):
            self.run_trial()
        log, failure = self.case.read_result()
        self.assertIn('rejected third prediction', failure)
        self.assertEqual(len(self.case.rig.predictions), 3)
        self.assertEqual(self.controller.execute_chunk.call_count, 2)
        self.assertEqual([e['index'] for e in log if e['event'] == 'chunk_complete'], [0, 1])
        self.controller.stop.assert_called_once()

    def test_operator_stop_while_waiting_for_prediction_blocks_playback(self):
        # Simulate a stop requested while the model is busy. Even a valid reply
        # must be discarded, including when the fake controller itself is healthy.
        def stop_on_reply(*args):
            self.attendant.stop_requested = True
            self.attendant.attach.call_args.args[0]()

        def check():
            if self.attendant.stop_requested:
                raise RuntimeError('simulated operator stop')

        self.attendant.check.side_effect = check
        run_client.save_prediction.side_effect = stop_on_reply
        with self.assertRaisesRegex(RuntimeError, 'simulated operator stop'):
            self.run_trial()
        log, failure = self.case.read_result()
        self.assertIn('simulated operator stop', failure)
        self.assertEqual(len(self.case.rig.predictions), 1)
        self.assertEqual(sum(e['event'] == 'operator_stop' for e in log), 1)
        self.controller.request_stop.assert_called_once()
        self.controller.execute_chunk.assert_not_called()
        self.controller.stop.assert_called_once()

    def test_fail_closed_before_any_device_or_session(self):
        trial = self.config['manual_trial']
        for settings, changes in [(vars(self.args), {'chunks': 101}),
                                   (trial, {'mode': 'other'}),
                                   (trial, {'angle_check': 'skip'}),
                                   (trial, {'window_spread_deg': .5}),
                                   (trial, {'angle_check': 'record_only'}),
                                   (trial, {'angle_check': 'rolling_and_snapshot', 'window_spread_deg': .6}),
                                   (trial, {'wait_for_feedback': False}),
                                   (trial, {'interblock_window_s': .25}),
                                   (trial, {'confirmation': ''}),
                                   (self.config['execution'], {'motion_thresholds_enabled': False})]:
            with self.subTest(changes=changes), patch.dict(settings, changes):
                with self.assertRaises(ValueError):
                    self.run_trial()
        with patch.dict(vars(self.args), chunks=101), patch.dict(trial, max_chunks=101):
            with self.assertRaises(ValueError):
                self.run_trial()
        with self.assertRaises(ValueError):
            run_client.hardware(self.config, self.args, before_playback=self.guard)
        with self.assertRaises(ValueError):
            run_client.hardware(self.config, self.args, attendant=self.attendant)
        self.factory.assert_not_called()
        self.assertFalse(self.case.rig.events)
        self.assertFalse(list(self.args.capture_dir.iterdir()))
