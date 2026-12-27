"""Single-operator full cached observation test. Only simulated devices."""
import unittest
from unittest.mock import patch
from tests import test_hundred_trial as harness
import run_client


class CachedFullTests(unittest.TestCase):
    def setUp(self):
        h = self.h = harness.HundredTrialTests()
        self.addCleanup(h.doCleanups)
        h.setUp()
        h.config['manual_trial'].pop('interblock_window_s')
        h.config['manual_trial'].update(mode='attended_cached_full', angle_check='cached_after_ack',
            max_chunks=40, playback_steps=50, preview_steps=50, cached_motion_confirmed=True)
        h.args.chunks=40
        h.config['execution']=run_client.full_horizon_execution()
        h.controller.between_chunks_ready=True
        h.controller.gripper_inflight=False

    def test_complete_40_cached_chunks(self):
        h=self.h
        with patch.object(run_client,'cached_observation',wraps=run_client.cached_observation) as get:
            h.run_trial()
            self.assertEqual(get.call_count,40)
        log,failure=h.case.read_result()
        self.assertIsNone(failure)
        self.assertEqual(len(h.case.rig.observations),40)
        self.assertEqual(h.controller.freeze_for_observation.call_count,40)
        self.assertEqual(h.controller.execute_chunk.call_count,40)
        self.assertEqual(h.guard.call_count,40)
        self.assertEqual([e['executed_steps'] for e in log if e['event']=='chunk_complete'],[50]*40)
        self.assertFalse(any(e['event']=='cached_preview_only' for e in log))
        self.assertEqual([e['final'] for e in log if e['event']=='observation_frames'],[True])
        self.assertTrue(h.factory.call_args.kwargs['retire_stopped_observation'])
        h.controller.stop.assert_called_once()

    def test_probe_cannot_escalate(self):
        h=self.h
        for bad in (dict(preview_only_after_first=True),dict(cached_motion_confirmed=False),
                    dict(mode='attended_cached_probe'),dict(angle_check='after_stop_ack'),
                    dict(max_chunks=1),dict(confirmation=None)):
            with patch.dict(h.config['manual_trial'],bad),self.assertRaises(ValueError):
                h.run_trial()
        h.factory.assert_not_called()

    def test_cancel_during_second_inference(self):
        h=self.h
        def stop_after_reply(*args):
            if len(h.case.rig.predictions)==2:
                h.attendant.stop_requested=True
                h.attendant.attach.call_args.args[0]()
        def check():
            if h.attendant.stop_requested:
                raise RuntimeError('simulated stop')
        h.attendant.check.side_effect=check
        run_client.save_prediction.side_effect=stop_after_reply
        with self.assertRaisesRegex(RuntimeError,'simulated stop'):
            h.run_trial()
        self.assertEqual(h.controller.execute_chunk.call_count,1)
        h.controller.request_stop.assert_called_once()
        h.controller.stop.assert_called_once()

    def test_interrupted_ack_stops_loop(self):
        h=self.h
        h.controller.execute_chunk.side_effect=lambda *args:dict(executed_steps=50,stop_acknowledged=False)
        with self.assertRaisesRegex(RuntimeError,'缓停未成功'):h.run_trial()
        self.assertEqual(h.controller.execute_chunk.call_count,1)
        self.assertEqual(len(h.case.rig.observations),1)
        h.controller.stop.assert_called_once()
