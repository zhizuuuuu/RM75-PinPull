"""Only temporary files and synthetic arrays. Never load drivers or start a GUI."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'rgbd_capture'),str(ROOT)]
if __package__:
    from . import marked_rig as m
else:
    import marked_rig as m


def writer(path,*args):
    return NS(isOpened=lambda:True,write=lambda bgr:True,
              release=lambda:Path(path).write_bytes(b'mock video'))


class Rig(m.MarkedRig):
    def _resolve(self):
        pass

    def _open_wrist(self,cfg,recorder):
        recorder.start(dict(color=dict(wh=[16,12]),depth=dict(wh=[8,6]),fps=30))
        return NS(latest_pair=lambda _:('wrist','depth',.001),close=recorder.close,
                  missing_framesets=[dict(host_received_s=9.,reason='test')])

    def _open_side(self,name,cfg):
        return NS(misses=[9.1],close=Mock())


def side(source,name,recorder):
    return NS(latest=lambda _:name,close=lambda:(source.close(),recorder.close()))


class MarkedRigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.video = Path(temp.name)/'video'
        fake = NS(VideoWriter=writer, VideoWriter_fourcc=lambda *args:1,
                  cvtColor=lambda rgb,_:rgb[:,:,::-1], COLOR_RGB2BGR=1)
        for p in (patch.dict(sys.modules,cv2=fake),patch.object(m,'LatestFrameCapture',side)):
            p.start()
            self.addCleanup(p.stop)
        cfg = {k+'_camera':dict(fps=30,observation_key='observation.images.'+k+'_camera')
               for k in ('hand','left','right')}
        self.rig = Rig(cfg,recording_config=dict(codec='mp4v',queue_size=10),
                       recording_dir=self.video,session_start_s=1.)
        self.addCleanup(self.rig.close)
        self.rig.open()
        self.rgb = np.ones((12,16,3),np.uint8)

    def frame(self,t,n):
        stamp = dict(host_received_s=t,color=n,depth=n,color_ms=t*1000,depth_ms=t*1000,
                     color_domain='mock',depth_domain='mock')
        accepted = [self.rig.recorders['hand_camera'].submit(
            self.rgb,np.ones((6,8),np.uint16),np.ones((12,16),np.uint16),stamp)]
        for k in ('left_camera','right_camera'):
            accepted.append(self.rig.recorders[k].submit(self.rgb,t))
        self.assertTrue(all(v==accepted[0] for v in accepted))
        return accepted[0]

    def test_preview_has_no_files(self):
        self.assertFalse(self.frame(7.,1))
        frames = self.rig.read_frames()
        self.assertEqual(frames['depth'],('depth',.001))
        self.assertTrue(all(x.recorded_frames==0 for x in frames['stats'].values()))
        self.rig.end(8.)
        self.rig.end(9.)
        self.rig.close()
        self.assertFalse(self.video.exists())
        s = self.rig.snapshot()
        self.assertTrue(s['marked_window']['closed'])
        self.assertIsNone(s['marked_window']['start_s'])
        self.assertEqual(s['missing_uvc_s']['left_camera'],[9.1])
        self.assertEqual(s['missing_framesets'][0]['reason'],'test')

    def test_real_queue_tables_boundaries(self):
        self.assertFalse(self.frame(6.,1))
        self.rig.prepare()
        self.assertFalse(self.frame(9.,2))
        self.rig.begin(10.)
        self.assertFalse(self.frame(9.999,3))
        self.assertTrue(self.frame(10.,4))
        self.assertTrue(self.frame(10.03,5))
        self.rig.end(10.06)
        self.rig.end(11.)
        self.assertTrue(self.frame(10.06,6))
        self.assertFalse(self.frame(10.07,7))
        self.rig.close()
        s = self.rig.snapshot()
        for name,stats in s['recorders'].items():
            self.assertEqual(stats['recorded_frames'],3)
            self.assertEqual(stats['dropped_frames'],0)
            self.assertIsNone(stats['error'])
            with (self.video/(name+'_frames.csv')).open(newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([float(r['monotonic_time_s']) for r in rows],[10.,10.03,10.06])
            self.assertEqual(float(rows[0]['session_time_s']),0.)
            self.assertEqual(rows[0]['capture_index'],'0')
            self.assertEqual(s['marked_window']['streams'][name]['skipped_preview'],3)
        with (self.video/'depth_frames.csv').open(newline='') as f:
            self.assertEqual([r['depth'] for r in csv.DictReader(f)],['4','5','6'])
        json.dumps(s,allow_nan=False)

    def test_stop_racing_prepare(self):
        started,resume=threading.Event(),threading.Event()
        errors=[]
        original=m.WristRecorder.start
        def delay(instance,profile):
            started.set()
            resume.wait(2)
            original(instance,profile)
        def do_prepare():
            try:
                self.rig.prepare()
            except RuntimeError as e:
                errors.append(str(e))
        with patch.object(m.WristRecorder,'start',delay):
            worker=threading.Thread(target=do_prepare)
            worker.start()
            try:
                self.assertTrue(started.wait(1))
                self.assertFalse(self.frame(9.,2))
                self.rig.end(9.1)
            finally:
                resume.set()
                worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(errors)
        with self.assertRaises(RuntimeError):
            self.rig.begin(10.)
        self.assertIsNone(self.rig.snapshot()['marked_window']['start_s'])

    def test_duplicate_or_early_begin(self):
        with self.assertRaises(RuntimeError):
            self.rig.begin(9.)
        self.rig.prepare()
        with self.assertRaises(RuntimeError):
            self.rig.prepare()
        self.rig.begin(10.)
        with self.assertRaises(RuntimeError):
            self.rig.begin(11.)
        self.assertFalse(self.frame(9.,1))


if __name__=='__main__':
    unittest.main()
