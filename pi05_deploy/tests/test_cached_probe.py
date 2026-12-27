"""Offline tests with fake robot, stop ACKs, gripper, cameras and policy."""
import unittest
from unittest.mock import Mock, patch
from tests import test_hundred_trial as harness
import run_client

class ProbeTests(unittest.TestCase):
    def setUp(self):
        h = self.h = harness.HundredTrialTests()
        self.addCleanup(h.doCleanups)
        h.setUp()
        h.config['manual_trial'].pop('interblock_window_s')
        h.config['manual_trial'].update(mode='attended_cached_probe', angle_check='cached_after_ack',
              max_chunks=1, playback_steps=50, preview_steps=50, preview_only_after_first=True)
        h.args.chunks=1
        h.config['execution']=run_client.full_horizon_execution()
        h.controller.between_chunks_ready=True
        h.controller.gripper_inflight=False

    def test_legacy_order(self):
        order=[]
        c,cam=Mock(),Mock()
        c.freeze_for_observation.side_effect=lambda: order.append('state')
        cam.read_frames.side_effect=lambda **kwargs: order.append('frames')
        run_client.cached_observation(c,cam,{'startup_timeout_s':5})
        self.assertEqual(order,['state','frames'])
        c.ready_for_capture.assert_not_called()

    def test_preview_is_outside_playback_loop(self):
        h=self.h
        h.run_trial()
        events, failure = h.case.read_result()
        self.assertIsNone(failure)
        self.assertEqual(2,len(h.case.rig.observations))
        self.assertEqual(h.controller.freeze_for_observation.call_count,2)
        self.assertEqual(h.controller.execute_chunk.call_count,1)
        self.assertEqual(h.guard.call_count,1)
        self.assertEqual([r['executed_steps'] for r in events if r['event']=='chunk_complete'],[50])
        self.assertEqual([r['executed_steps'] for r in events if r['event']=='cached_preview_only'],[0])
        self.assertEqual([r['final'] for r in events if r['event']=='observation_frames'],[True])
        h.controller.stop.assert_called_once()

    def test_invalid_schedule_never_opens_hardware(self):
        h=self.h
        for bad in (dict(max_chunks=40),dict(angle_check='after_stop_ack'),
                    dict(preview_only_after_first=False),dict(playback_steps=40)):
            with patch.dict(h.config['manual_trial'],bad),self.assertRaises(ValueError):
                h.run_trial()
        h.args.chunks=2
        with self.assertRaises(ValueError): h.run_trial()
        h.factory.assert_not_called()

    def test_missing_ack_has_no_second_request(self):
        h=self.h
        h.controller.execute_chunk.side_effect=lambda *args: dict(executed_steps=50,stop_acknowledged=False)
        with self.assertRaisesRegex(RuntimeError,'缓停未成功'):h.run_trial()
        self.assertEqual(h.controller.execute_chunk.call_count,1)
        self.assertEqual(len(h.case.rig.observations),1)
        h.controller.stop.assert_called_once()

    def test_camera_failure_after_playback_cannot_send_again(self):
        h=self.h
        h.case.rig.fail_after_first=True
        with self.assertRaisesRegex(RuntimeError,'simulated camera'):h.run_trial()
        self.assertEqual(h.controller.execute_chunk.call_count,1)
        self.assertEqual(len(h.case.rig.observations),1)
        h.controller.stop.assert_called_once()
