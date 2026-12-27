"""Use synthetic arrays with the real MP4 recorder. No hardware or network I/O."""
import json, sys, tempfile, time, unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import session
from client.video_recorder import AsyncVideoRecorder

class SimFeedback:
    def __init__(self, config, folder):
        self.folder=folder
        self.n=0
        self.out=None
    def connect(self):
        self.out=(self.folder/"feedback.jsonl").open("w",encoding="utf-8")
    def close(self):
        if self.out:self.out.close()
    def latest(self):
        self.n+=1
        row=dict(time_s=time.perf_counter(),seq=self.n,online_code=0,system=0,dof_error=0,dof_state=2,state=[self.n]*56)
        self.out.write(json.dumps(row)+"\n")
        return row
    def summary(self):
        return dict(observed_hz=10,invalid_count=0,last_error=None,tool={})

class SimCameras:
    def __init__(self,config,recording_config,recording_dir,session_start_s):
        self.path=recording_dir
        self.origin=session_start_s
        self.streams={}
        self.n=0
    def open(self):
        for role in session.ROLES:
            name=role+"_camera"
            self.streams[name]=AsyncVideoRecorder(camera_name=name,output_path=self.path/(name+".mp4"),
                fps=30,codec="mp4v",session_start_monotonic_s=self.origin)
    def read_frames(self,timeout_s):
        self.n+=1
        frames={}
        for n,(name,rec) in enumerate(self.streams.items()):
            img=np.full((180,320,3),(self.n*5+n*40)%255,dtype=np.uint8)
            t=time.perf_counter()
            rec.submit(img,t)
            frames["observation.images."+name]=NS(rgb=img,captured_at_s=t)
        return frames
    def close(self):
        for rec in self.streams.values():rec.close()

def make_session(*args,root):
    return session.Session(*args,root=root,telemetry_cls=SimFeedback,rig_cls=SimCameras)

class Tests(unittest.TestCase):
    def test_e2e(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            s=make_session(session.TYPES[1],"左上","正上",root=root)
            def drive(event,payload):
                if event!="frame":return
                row=payload[1]
                if row["seq"]==1:s.request_start()
                if row["seq"]==9:s.request_end()
            s.run(drive)
            self.assertFalse(s.data["errors"])
            self.assertTrue(s.quality["gripper_changed"])
            self.assertTrue(s.quality["feedback_count"]>=7)
            self.assertFalse(s.data["autonomous"])
            self.assertFalse(s.data["eligible_for_rl"])
            self.assertTrue((s.folder/"frames.csv").exists())
            for info in s.quality["videos"].values():self.assertTrue(info["first_frame_decoded"])
            s.review("待复看","待复看","正上","b1","模拟")
            self.assertEqual(json.loads((s.folder/"review.json").read_text(encoding="utf8"))["reset_batch"],"b1")
            print("SIM:",json.dumps(s.quality,ensure_ascii=False))
            second=make_session(session.TYPES[0],"左上","待复看",root=root)
            self.assertNotEqual(s.folder,second.folder)
            second.run(lambda event,data:second.request_end())
            self.assertEqual(second.data["status"],"preview_only")
    def test_fail(self):
        with tempfile.TemporaryDirectory() as d:
            s=make_session(session.TYPES[0],"左上","待复看",root=Path(d))
            def fail():
                raise IOError("simulated disconnect")
            s.rig.open=fail
            s.run(lambda *a:None)
            self.assertTrue(s.telemetry.out.closed)
            self.assertEqual(s.data["status"],"incomplete")
            self.assertIn("simulated disconnect",s.data["errors"][0])
    def test_config(self):
        self.assertNotIn("cloud",session.settings())
        self.assertEqual(session.settings()["robot"]["feedback_hz"],100)
        self.assertTrue(session.live_errors(None,{},1.0,{}))

if __name__=="__main__":unittest.main()
