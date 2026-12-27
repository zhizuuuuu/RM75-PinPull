from pathlib import Path
import sys
import unittest
import tempfile
from types import SimpleNamespace as NS
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import telemetry, session
from test_telemetry import packet, CFG

class FeedbackMessageTests(unittest.TestCase):
    def setUp(self):
        self.frames={"observation.images."+role+"_camera":NS(captured_at_s=1.) for role in session.ROLES}

    def test_first_packet_4105(self):
        with tempfile.TemporaryDirectory() as folder:
            t=telemetry.Telemetry(CFG,Path(folder))
            t._active=True
            p=packet()
            p.err.to_dict=lambda:dict(err_len=1,err=["4105"])
            t._receive(p)
            summary=t.summary()
            self.assertIsNone(t.latest())
            self.assertEqual(summary["invalid_count"],1)
            self.assertEqual(summary["valid_count"],0)
            message=" ".join(session.live_errors(t.latest(),self.frames,1,summary))
            self.assertIn("4105（超速度限制）",message)
            self.assertIn("已收到反馈",message)
            self.assertNotIn("尚无反馈",message)
            self.assertNotIn("J",message)
            self.assertEqual(t._queue.get_nowait()['arm_errors']['err'],["4105"])
            t._receive(packet())
            good = t.latest()
            self.assertIsNotNone(good)
            frames = {name:NS(captured_at_s=good["time_s"]) for name in self.frames}
            self.assertEqual(session.live_errors(good,frames,good["time_s"],t.summary()),[])
            self.assertEqual(t.summary()["invalid_count"],1)
            self.assertEqual(t.summary()["valid_count"],1)
            t.close()

    def test_missing_not_misclassified(self):
        m=session.live_errors(None,self.frames,1.,dict(invalid_count=0))
        self.assertEqual(m,["正在等待第一条设备反馈"])

    def test_other_codes_preserved(self):
        m=telemetry.describe_invalid(dict(arm_errors=dict(err=["4106"]),joint_errors=[0,4]),"")
        self.assertIn("4106",m)
        self.assertIn("J2 错误码 4",m)
        self.assertNotIn("4105",m)
