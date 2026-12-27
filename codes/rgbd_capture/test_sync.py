"""Synthetic replay only. Exercise the real depth binary writer with a fake video codec."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbd_capture.depth_store import WristRecorder
from rgbd_capture.sync_audit import audit


def _packet(t, seq):
    return dict(time_s=t, seq=seq, state=[0.]*7+[12.]+[0.]*48, packet_code=0,
                arm_errors=dict(err_len=0, err=[]), joint_errors=[0]*7, joint_enabled=[True]*7,
                force_coordinate=0, online_code=0, system=0, dof_state=0, dof_error=0)


def _intrinsic(w,h):
    return dict(wh=[w,h], K=[[10,0,w/2],[0,10,h/2],[0,0,1]], D=[0]*5,model='mock')


class Sync(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.video = self.folder/'video'
        self.video.mkdir()
        self.errors = self.folder/'feedback_errors.jsonl'
        self.errors.touch()
        self.packets = [_packet(t,i+10) for i,t in enumerate([.99,1.008,1.037,1.067])]
        self._feedback()
        # The nearest side frame at the first formal wrist timestamp is in the future.
        for side in ('left','right'):
            self._side(side,[.998,1.001,1.011,1.041,1.071])

    def _side(self,side,times):
        with (self.video/f'{side}_camera_frames.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['monotonic_time_s','video_frame_index','capture_index'])
            for i,t in enumerate(times):
                w.writerow([t,i,i])

    def _feedback(self):
        (self.folder/'feedback.jsonl').write_text(
            ''.join(json.dumps(p)+'\n' for p in self.packets),encoding='utf-8')

    def _wrist(self, changes=None, empty=None):
        profile = dict(serial='mock', color=_intrinsic(32,18),depth=_intrinsic(16,9),
                       depth_scale_m=.001, align='rs.align(color)',fps=30, temporal_filter=False,
                       hole_filling=False, depth_to_color=dict(rotation_column_major=np.eye(3).ravel().tolist(),
                                                               translation_m=[0]*3))
        writer = WristRecorder(self.video,0.)
        cv2 = Mock()
        cv2.VideoWriter.return_value.release.side_effect = lambda: writer.output_path.write_bytes(b'mock')
        with patch.dict(sys.modules,cv2=cv2):
            writer.start(profile)
            try:
                for i,t in enumerate([.98,1.01,1.04,1.07,1.10]):
                    stamp = dict(color=i+20,depth=i+30,host_received_s=t,
                                 color_ms=1000+30*i,depth_ms=1008+30*i,
                                 color_domain='mock',depth_domain='mock')
                    stamp.update((changes or {}).get(i,{}))
                    self.assertTrue(writer.submit(np.zeros((18,32,3),np.uint8), np.ones((9,16),np.uint16),
                                                  np.full((18,32),0 if i==empty else 510,np.uint16),stamp))
            finally:
                self.assertIsNone(writer.close().error)

    def _check(self):
        summary = audit(self.folder,1.,1.08)
        json.dumps(summary,allow_nan=False)
        self.assertEqual(summary['total'],3)
        with (self.folder/'sync.csv').open(newline='',encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),3)
        return summary,rows

    def test_causal_and_replayable(self):
        self._wrist()
        s,r = self._check()
        self.assertEqual(s['warnings'],[])
        self.assertEqual(s['matched'],3)
        self.assertEqual(s['sampled_depth_frames'],3)
        self.assertFalse(s['command_log'] or s['eligible_for_rl'])
        self.assertEqual([x['hand_frame'] for x in r],['1','2','3'])
        self.assertEqual([x['left_frame'] for x in r],['1','2','3'])
        self.assertEqual(r[0]['right_row'],'3')
        self.assertEqual(r[0]['depth_row'],'3')
        self.assertEqual(r[0]['feedback_line'],'2')
        self.assertEqual(r[0]['feedback_seq'],'11')
        self.assertEqual(float(r[0]['rgbd_skew_ms']),8.)
        self.assertEqual(r[0]['reasons'],'')

    def test_invalid_status_and_rejection_barrier(self):
        self._wrist()
        self.packets[2]['seq'] += 1
        self.packets[3]['seq'] += 1
        self.packets[2]['arm_errors'] = dict(err_len=1,err=['4105'])
        self._feedback()
        self.errors.write_text(json.dumps(dict(time_s=1.009,seq=12,error='bad')),encoding='utf-8')
        s,r = self._check()
        self.assertEqual(s['matched'],1)
        self.assertEqual(r[0]['last_packet_file'],'feedback_errors.jsonl')
        self.assertEqual(r[0]['last_packet_seq'],'12')
        self.assertEqual(r[0]['feedback_seq'],'')
        self.assertEqual(r[1]['reasons'],'invalid_packet')
        self.assertEqual(r[2]['feedback_seq'],'14')

    def test_no_preroll_or_stale_fill(self):
        self._wrist()
        self._side('left',[.999,1.011])
        self.packets = self.packets[:2]
        self._feedback()
        s,r = self._check()
        self.assertEqual(s['matched'],1)
        self.assertEqual(r[0]['reasons'],'left_missing')
        self.assertIn('left_stale',r[2]['reasons'])
        self.assertIn('feedback_stale',r[2]['reasons'])
        self.assertEqual(r[2]['feedback_seq'],'')

    def test_capture_fault_barriers(self):
        self._wrist()
        (self.folder/'record.json').write_text(json.dumps(dict(camera_capture=dict(
            missing_uvc_s={'right_camera':[1.009]},
            missing_framesets=[dict(host_received_s=1.030)]))),encoding='utf-8')
        self.packets[3]['seq'] += 1
        self._feedback()
        s,r = self._check()
        self.assertEqual(r[0]['reasons'],'right_uvc_miss')
        self.assertEqual(r[1]['reasons'],'feedback_gap')
        self.assertEqual(s['gaps']['missing_framesets'],1)
        self.assertEqual(s['matched'],1)

    def test_device_clocks_and_ids(self):
        self._wrist({1:dict(color_ms=1000),2:dict(depth=31),3:dict(depth_domain='other')})
        s,r = self._check()
        self.assertIn('color_ms_not_increasing',r[0]['reasons'])
        self.assertIn('rgbd_skew',r[0]['reasons'])
        self.assertIn('depth_not_increasing',r[1]['reasons'])
        self.assertIn('unrelated_clocks',r[2]['reasons'])
        self.assertEqual(s['gaps']['depth_id'],1)
        self.assertEqual(s['matched'],0)

    def test_preroll_clock_domain(self):
        self._wrist({0:dict(color_domain='early',depth_domain='early',
                            color_ms=100000,depth_ms=100008),
                     3:dict(color_domain='changed',depth_domain='changed')})
        s,r = self._check()
        self.assertEqual(s['matched'],2)
        self.assertIn('clock_domain_changed',r[2]['reasons'])

    def test_wrist_pair_mismatch(self):
        self._wrist(empty=3)
        self._side('hand',[.98,1.011,1.04,1.07,1.10])
        s,r = self._check()
        self.assertEqual(s['matched'],1)
        self.assertEqual(r[0]['reasons'],'different_arrival')
        self.assertEqual(r[2]['reasons'],'no_valid_depth')

    def test_crc_and_truncation(self):
        self._wrist()
        path = self.video/'depth.bin'
        with (self.video/'depth_frames.csv').open(newline='') as f:
            r = list(csv.DictReader(f))[2]
        data = bytearray(path.read_bytes())
        data[int(r['offset'])+int(r['length'])-1] ^= 1
        path.write_bytes(data)
        s,rows = self._check()
        self.assertEqual(s['matched'],2)
        self.assertEqual(rows[1]['reasons'],'depth_sample_invalid')
        path.write_bytes(data[:-1])
        s,rows = self._check()
        self.assertEqual(s['matched'],0)
        self.assertEqual(s['reasons']['depth_index_invalid'],3)

    def test_missing_logs_and_reversed_camera(self):
        self._wrist()
        self.errors.unlink()
        self._side('left',[1.01,1.005,1.07])
        s,r = self._check()
        self.assertEqual(s['matched'],0)
        self.assertIn('feedback_invalid_stream',r[0]['reasons'])
        self.assertIn('left_invalid_stream',r[1]['reasons'])
        self.assertEqual(s['paired'],3)


if __name__ == '__main__':
    unittest.main()
