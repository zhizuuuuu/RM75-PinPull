"""Local fake SDK and socket only. No Windows runtime required."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

codes = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(codes),str(codes/'jog_capture_v2'),str(codes/'teleop_capture')]
from pendant_capture.marked_feedback import MarkedFeedback
from teleop_capture.tests.test_telemetry import CFG, Fake, packet
import telemetry


class TestMarked(unittest.TestCase):
    def setUp(self):
        self.robot = Fake()
        sdk = NS(RoboticArm=lambda mode=None:self.robot, rm_thread_mode_e=NS(RM_TRIPLE_MODE_E=1),
                 rm_udp_custom_config_t=dict, rm_realtime_push_config_t=dict,
                 rm_realtime_arm_state_callback_ptr=lambda cb:cb)
        self.now = 10.
        for p in (patch.object(telemetry.socket, 'socket'),
                  patch.object(telemetry.importlib, 'import_module', return_value=sdk),
                  patch.object(telemetry.time, 'perf_counter', lambda:self.now),
                  patch.object(telemetry, '_initialized', None),
                  patch.object(telemetry, '_registered_callback', None)):
            p.start()
            self.addCleanup(p.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'not_created'
        self.gate = NS(start=NS(value=0.), end=NS(value=0.))
        self.s = MarkedFeedback(CFG, self.folder, gate=self.gate)
        self.addCleanup(self.s.close)
        self.s.connect()

    def send(self, t, mode=0, bad=False):
        self.now = t
        p = packet()
        p.plus_state_info.dof_state[0] = 2
        p.plus_state_info.speed[0] = 0
        p.joint_status.joint_speed = [0]*7
        p.arm_current_status = mode
        if bad:
            p.errCode = 2
        self.robot.callback(p)

    def test_preview_guards_without_files(self):
        with self.assertRaises(RuntimeError):
            self.s.clear_4105(1, 10.01)
        for j in range(100):
            self.send(10.+j/100., mode=9 if j==2 else 0, bad=j==4)
        self.assertEqual(self.s.motion_guard()['trips'], 2)
        self.assertEqual(self.s.latest()['seq'], 100)
        self.assertTrue(self.s._queue.empty())
        self.assertFalse(self.folder.exists())
        self.s.close()
        self.assertFalse(self.folder.exists())
        self.assertTrue(self.s.summary()['push_restore']['verified'])
        self.assertEqual(self.robot.push, self.robot.before)
        self.assertEqual(self.s.summary()['written_count'], 0)

    def test_inclusive_window_and_late_callbacks(self):
        self.send(10., bad=True)
        self.folder.mkdir()
        self.gate.start.value = 10.02
        self.send(10.01)
        self.send(10.02)
        self.send(10.03, bad=True)
        self.assertIsNone(self.s.latest())
        self.gate.end.value = 10.04
        self.send(10.04)
        self.send(10.05, mode=9)
        self.assertEqual(self.s.latest()['seq'], 6)
        self.assertEqual(self.s.motion_guard()['trips'], 3)
        self.s.close()
        self.s.close()
        def seq(file):
            return [json.loads(t)['seq'] for t in (self.folder/file).read_text().splitlines()]
        self.assertEqual(seq('feedback.jsonl'), [3,5])
        self.assertEqual(seq('feedback_errors.jsonl'), [4])
        for file in ('push_before.json','push_after.json'):
            v = json.loads((self.folder/file).read_text())
            self.assertEqual(v.get('prior',v), self.robot.before)
        stats = self.s.summary()
        self.assertEqual([stats[k] for k in ('valid_count','invalid_count','marked_valid_count',
            'marked_invalid_count','written_count','written_invalid_count')], [4,2,2,1,2,1])

    def test_no_callback_after_mark(self):
        self.folder.mkdir()
        self.gate.start.value = 10.
        self.s.close()
        self.assertEqual({p.name for p in self.folder.iterdir()},
            {'feedback.jsonl','feedback_errors.jsonl','push_before.json','push_after.json'})
        self.assertEqual((self.folder/'feedback.jsonl').read_bytes(),b'')

    def test_writer_conflict_latches_restore_preserved(self):
        self.folder.mkdir()
        existing = self.folder/'feedback.jsonl'
        existing.write_text('keep')
        self.gate.start.value = 10.
        self.send(10.01)
        with self.assertRaisesRegex(RuntimeError, 'Feedback write failed'):
            self.s.close()
        self.assertTrue(self.s.motion_guard()['writer_failed'])
        self.assertTrue(self.s.summary()['push_restore']['verified'])
        self.assertEqual(existing.read_text(), 'keep')

    def test_changed_owner_preserved_in_preview(self):
        self.robot.push = dict(self.robot.push, cycle=4)
        with self.assertRaisesRegex(RuntimeError, 'ownership changed'):
            self.s.close()
        self.assertEqual(len(self.robot.sets),1)
        self.assertFalse(self.folder.exists())


if __name__ == '__main__':
    unittest.main()
