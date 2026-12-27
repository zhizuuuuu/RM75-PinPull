"""In-memory video backend and temporary logs only. No cameras or robot."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quality


def sample(seq, time_s, value):
    return dict(seq=seq, time_s=time_s, state=[value]*56,
                online_code=0, system=0, dof_error=0, dof_state=2)


class RecordingQuality(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root/'video').mkdir()
        self.video = Mock()
        self.video.get.return_value = 5
        self.video.read.return_value = (True, SimpleNamespace(size=100))
        self.backend = Mock()
        self.backend.VideoCapture.return_value = self.video
        patcher = patch.dict(sys.modules, {'cv2': self.backend})
        patcher.start()
        self.addCleanup(patcher.stop)

    def recording(self, role, times):
        base = self.root/'video'/f'{role}_camera'
        base.with_suffix('.mp4').touch()
        base.with_name(base.name+'_recording.json').write_text(json.dumps(
            dict(recorded_frames=len(times), error=None, encoder_thread_stopped=True)))
        with base.with_name(base.name+'_frames.csv').open('w', newline='') as f:
            out = csv.writer(f)
            out.writerow(['capture_index','video_frame_index','monotonic_time_s','session_time_s'])
            for i, t in enumerate(times):
                out.writerow([i, i, t, t-9])

    def feedback(self, *items):
        (self.root/'feedback.jsonl').write_text(
            ''.join(json.dumps(o)+'\n' for o in items), encoding='utf-8')

    def analyze(self):
        result = quality.analyze(self.root, 10., 11.)
        json.dumps(result, allow_nan=False)
        with (self.root/'frames.csv').open(encoding='utf-8', newline='') as f:
            return result, list(csv.DictReader(f))

    def test_only_window_causal_feedback_nearest_video(self):
        self.recording('hand', [9, 10, 10.5, 11, 12])
        self.recording('left', [9.99, 10.125, 10.625, 10.9, 12])
        self.recording('right', [9, 10.125, 10.25, 10.9, 11.01])
        self.feedback(sample(7, 9.99, 0), sample(8, 10.25, 2), sample(9, 10.625, 3),
                      sample(10, 11, 4), sample(11, 11.01, 100))
        report, rows = self.analyze()
        self.assertEqual([r['hand_frame'] for r in rows], ['1','2','3'])
        self.assertEqual([r['feedback_seq'] for r in rows], ['', '8', '10'])
        self.assertEqual(float(rows[1]['feedback_age_s']), .25)
        self.assertEqual(float(rows[1]['left_delta_s']), .125)
        self.assertEqual(float(rows[1]['right_delta_s']), -.25)
        self.assertEqual(rows[0]['left_frame'], '1')
        self.assertEqual(rows[-1]['right_frame'], '3')
        self.assertEqual(report['feedback_count'], 3)
        self.assertTrue(report['gripper_changed'])
        self.assertEqual((report['gripper_min'], report['gripper_max']), (2, 4))
        self.assertAlmostEqual(report['feedback_hz'], 2/.75)
        self.assertEqual(self.video.read.call_count, 3)
        self.assertEqual(self.video.release.call_count, 3)
        self.assertEqual(report['videos']['left']['count'], 3)
        self.assertNotIn('success', report)

    def test_missing_all_files(self):
        report, rows = self.analyze()
        self.assertFalse(rows)
        self.assertIsNone(report['gripper_min'])
        self.assertFalse(report['gripper_changed'])
        self.assertTrue(report['warnings'])
        self.backend.VideoCapture.assert_not_called()

    def test_fault_packet_and_incomplete_files(self):
        self.recording('hand', [9, 10.5, 10.25, 10.75, 12])
        self.video.get.return_value = 3
        self.video.read.return_value = (False, None)
        self.feedback(sample(1, 10.1, 5), dict(seq=2, time_s=10.2, online_code=2, error='offline'),
                      sample(3, 10.3, 5), dict(seq=4, time_s=10.4, state=[0]))
        report, rows = self.analyze()
        self.assertEqual(report['status_counts']['online_code']['2'], 1)
        self.assertEqual(report['invalid_feedback_rows'], 2)
        self.assertFalse(report['gripper_changed'])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['left_frame'], '')
        self.assertEqual(rows[0]['feedback_seq'], '1')
        for phrase in ('序号不连续', '时间戳', '总帧数', '解码', '关节', '六维力', '夹爪'):
            self.assertIn(phrase, ' '.join(report['warnings']))

    def test_nominal(self):
        for role in ('hand', 'left', 'right'):
            self.recording(role, [9, 10, 10.5, 11, 12])
        self.feedback(sample(1, 10, 2), sample(2, 11, 3))
        report, rows = self.analyze()
        self.assertEqual(report['warnings'], [])
        self.assertEqual(len(rows), 3)


if __name__ == '__main__':
    unittest.main()
