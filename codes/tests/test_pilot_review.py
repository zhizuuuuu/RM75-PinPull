from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pinexp.pilot.files import Trial, write, read
from pinexp.pilot.review import inspect_trial, review
from pinexp.pilot.sync import Pairing
from pinexp.pilot.preflight import inventory
from pinexp.field.store import Ledger
from tests.test_field import register, finish


class PilotTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        ledger=Ledger(self.root,"demo")
        row=register(ledger)
        self.ep=row["episode_id"]
        self.path=self.root/"raw"/self.ep/"session"
        (self.path/"video").mkdir(parents=True)
        write(self.path/"config.json", dict(synthetic=True,capture=dict(episode_id=self.ep)))
        self.trial=Trial(self.root,self.ep)
        self.trial.witness.mkdir()
        (self.trial.witness/(self.ep+".MOV")).write_bytes(b"phone")
        self.trial.video("left_camera").write_bytes(b"left")
        (self.path/"video/left_camera_frames.csv").write_bytes(b"ts")
        finish(ledger, row, outcome="fail",failure="slip",phone=self.ep,time_origin="request",
               log_ref=str(self.path.relative_to(self.root)),review_source="self_phone")
        self.capture=dict(episode_id=self.ep, mode="run", synthetic=True,configured_step=135000,
            verified_server_step=135000, task="pull_out_lu",errors=[],warnings=[], cameras={},
            feedback=None,phone_sync=dict(phone_pts_verified=True,elapsed_difference_s=0.,slope=1.))
        with patch("pinexp.pilot.sync.audit.phone_pts", return_value=[.3,.35,.6]), \
             patch("pinexp.pilot.sync.audit.read_camera", return_value=(None,None,[1.,1.05,1.3])):
            self.pair=Pairing(self.trial,"left_camera")

    def inspect(self):
        with patch("pinexp.pilot.review.audit.audit",return_value=self.capture):
            return inspect_trial(self.trial)

    def test_inventory_read_only(self):
        directory=self.root/"empty"
        directory.mkdir()
        state=inventory(directory)
        self.assertFalse(state["permits_motion"])
        self.assertFalse(state["existing_ledger"])
        self.assertEqual([],list(directory.iterdir()))

    def test_bad_identity_or_ambiguous_source(self):
        with self.assertRaises(ValueError):
            Trial(self.root,"../other")
        (self.path.parent/"extra").mkdir()
        with self.assertRaises(ValueError):
            Trial(self.root,self.ep)
        (self.trial.witness/(self.ep+".mp4")).touch()
        with self.assertRaises(ValueError):
            self.trial.phone()

    def test_missing_sync_or_mutated_clip_cannot_pass(self):
        self.assertEqual("review",self.inspect()["status"])
        self.pair.save([[0,0],[1,1],[2,2]])
        self.assertEqual("records_matched",self.inspect()["status"])
        self.trial.phone().write_bytes(b"replacement")
        self.assertEqual("review",self.inspect()["status"])
        with self.assertRaises(ValueError):
            self.pair.save([[0,0],[1,1],[2,2]])

    def test_wrist_and_logs_need_no_phone_and_keep_video_links(self):
        self.trial.phone().unlink()
        self.trial.witness.rmdir()
        row = self.trial.ledger(True)
        for camera in ("hand_camera", "right_camera"):
            self.trial.video(camera).write_bytes(b"fixture")
            (self.path/"video"/(camera+"_frames.csv")).write_bytes(b"ts")
        cams = {k:dict(recorded=3, dropped=0) for k in ("hand_camera","left_camera","right_camera")}
        self.capture.update(phone_sync=None, warnings=["no phone markers supplied"], cameras=cams)
        for source in ("self_wrist", "self_logs"):
            with self.subTest(source=source), patch.object(
                    self.trial, "ledger", return_value=dict(row, review_source=source, phone="")), patch(
                    "pinexp.pilot.review.audit.audit", return_value=self.capture) as audit:
                folder, result = review(self.trial)
                audit.assert_called_once_with(self.path, None, decode=True, phone_video=None)
                self.assertEqual("records_matched", result["status"])
                self.assertEqual([], result["capture"]["warnings"])
                self.assertIsNone(result["markers"])
                self.assertIsNone(result["capture"]["phone_sync"])
                self.assertFalse(result["independent_rater"] or result["training_eligible"])
                self.assertIsNone(result["physical_result"])
                html = (folder/"index.html").read_text(encoding="utf8")
                self.assertIn("先看腕部相机", html)
                self.assertNotIn("手机", html)
                self.assertLess(html.index("腕部原片"), html.index("左侧原片"))
                for cam in cams:
                    for ext in (".mp4", "_frames.csv"):
                        target = self.path/"video"/(cam+ext)
                        self.assertIn(f'href="../../../../{target.relative_to(self.root)}"', html)

    def test_camera_only_previews_keep_real_warnings_and_errors(self):
        for mode in ("inspect", "predict"):
            with self.subTest(mode=mode):
                ep = "static-001" if mode=="inspect" else "predict-001"
                (self.root/"raw"/ep/"session").mkdir(parents=True)
                trial = Trial(self.root,ep)
                capture = dict(self.capture, mode=mode, synthetic=False, episode_id=ep,
                               phone_sync=None, warnings=["no phone markers supplied"])
                with patch("pinexp.pilot.review.audit.audit", return_value=capture):
                    self.assertEqual("records_matched", inspect_trial(trial)["status"])
                    capture["warnings"] = ["no phone markers supplied", "long feedback intervals, inspect timestamps"]
                    capture["errors"] = ["hand_camera: failed decode"]
                    report = inspect_trial(trial)
                    self.assertEqual("review", report["status"])
                    self.assertEqual(["连续反馈存在较长间隔，请检查时间戳"],report["notes"])
                    self.assertIn("hand_camera: failed decode",report["issues"])

    def test_bad_markers(self):
        for pairs in ([[0,0]], [[0,0],[2,0]], [[1,0],[0,1]], [[0,0],[1,4]], [[0,True],[2,2]]):
            with self.subTest(pairs=pairs),self.assertRaises(ValueError):
                self.pair.save(pairs)
        self.assertFalse(self.trial.alignments.exists())

    def test_nonconstant_intervals_from_phone_pts_and_versioned_results(self):
        for i in range(2):
            saved=self.pair.save([[0,0],[1,1],[2,2]])
            self.assertAlmostEqual(0.,saved["residual"][0])
        self.assertEqual(len(list(self.trial.alignments.iterdir())),2)
        with patch("pinexp.pilot.review.audit.audit",return_value=self.capture):
            a,result=review(self.trial)
            b,_=review(self.trial)
        self.assertNotEqual(a,b)
        self.assertEqual("fail",result["operator_record"]["outcome"])
        self.assertIn("手机对时点",(a/"index.html").read_text(encoding="utf8"))
        self.assertIsNone(read(a/"review.json")["physical_result"])
        self.assertFalse(result["independent_rater"] or result["training_eligible"])

    def test_mislabelled_real_or_wrong_step(self):
        self.pair.save([[0,0],[1,1],[2,2]])
        for key, value in (("synthetic",False),("verified_server_step",30000),("episode_id","mismatch"),
                           ("task","pull_out_rd"),("configured_step",30000),("mode","inspect")):
            old=self.capture[key]
            self.capture[key]=value
            self.assertTrue(self.inspect()["issues"],key)
            self.capture[key]=old

    def test_edited_markers_need_review(self):
        output=self.pair.save([[0,0],[1,1],[2,2]])
        (self.root/output["saved"]/"markers.csv").write_text("wrong")
        self.assertIn("变更",self.inspect()["notes"][0])


if __name__=="__main__":
    unittest.main()
