import tempfile
from pathlib import Path
import unittest
import numpy as np
from pinexp.review.data import ordered, frames, vectors, audit
from pinexp.review.media import sessions


class ReviewTests(unittest.TestCase):
    def test_clock_and_axes(self):
        for a in [[], [1,1], [2,1], [float('nan')]]:
            with self.assertRaises(ValueError):
                ordered(a)
        x=vectors([42.875], np.arange(56).reshape(1,56), 42)
        self.assertEqual(x[0],[.875,7,*range(13,19),*range(26,32),*range(7)])
        with self.assertRaises(ValueError):
            vectors([1],np.zeros((1,20)),0)

    def test_cam_gaps(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'video'
            path.mkdir()
            header='capture_index,video_frame_index,monotonic_time_s\n'
            csv=path/'hand_camera_frames.csv'
            csv.write_text(header+'0,0,5\n2,1,6\n')
            _,ids=frames(Path(folder),'hand')
            self.assertEqual(ids,{1:0,3:1})
            csv.write_text(header+'0,0,5\n2,2,6\n')
            with self.assertRaises(ValueError):
                frames(Path(folder),'hand')

    def test_nested_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for sub in ('a_run_1','a_predict_2'):
                p=root/'trial'/sub
                p.mkdir(parents=True)
                (p/'events.jsonl').touch()
                (p/'00000_observation.npz').touch()
            self.assertEqual(sessions(root),[root/'trial/a_run_1'])

    def test_interval_never_crosses_run(self):
        def row(id,times):
            return dict(id=id,target='task',model=135000,steps=[],commands=[],dense=[],origin=30,
                        obs=[dict(i=i,t=t,ms=3,played=0,skew=0) for i,t in enumerate(times)],
                        times=[times],points=[[t]+[0]*20 for t in times])
        _,points,s=audit([row("a",[1,3]),row("b",[50])])
        self.assertEqual(len(points),3)
        self.assertEqual(s["intervals"],1)
        self.assertEqual(s["within_run_gap_s"]["max"],2)
