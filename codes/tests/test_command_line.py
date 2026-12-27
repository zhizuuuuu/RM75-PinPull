"""Run the public interface using a new Python process for each transaction."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pinexp import control, demo, ledger, policy, trials

ROOT = Path(__file__).resolve().parents[1]


class PublicCommands(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.db = self.path/"study"
        self.model = self.path/"model.json"

    def command(self, *args, error=False):
        p = subprocess.run([sys.executable, "-m", "pinexp", *map(str, args)], cwd=ROOT,
                           text=True, capture_output=True, timeout=40)
        if error:
            self.assertEqual(2,p.returncode,p.stdout)
            self.assertNotIn("Traceback",p.stderr)
            return p.stderr
        self.assertEqual(0,p.returncode,p.stderr)
        return json.loads(p.stdout)

    def test_round_trip_including_assignment_and_blind_review(self):
        self.command("policy-example","--out",self.model)
        db = ("--study",self.db)
        self.command("register",*db,"--config","examples/tutorial.json","--model",self.model)
        self.assertNotIn("arms",self.command("progress", *db)[0])
        self.command("register",*db,"--config","examples/tutorial.json","--model",self.model,error=True)
        s = self.command("start",*db,"--data","examples/E3.json")
        self.command("start",*db,"--data","examples/E3.json",error=True)
        tid = ("--trial",s["trial_id"])
        shadow = self.command("shadow",*db,*tid,"--packets","examples/packets.json")
        self.assertEqual(0, shadow["robot_commands_sent"])
        self.assertIsNone(shadow["observed_success"])
        self.command("finish",*db,*tid,"--data","examples/finish.json")
        ballots = self.command("ballots",*db)
        self.assertEqual([{"blind_id":s["blind_id"],"target":"左上","hold_s":1}],ballots)
        self.command("witness",*db,"--blind",s["blind_id"],"--data","examples/witness.json")
        self.assertEqual([], self.command("ballots",*db))
        self.command("witness",*db,"--blind",s["blind_id"],"--data","examples/witness.json",error=True)
        report = self.command("report",*db,"--out",self.path/"export")
        self.assertTrue(report["incomplete"])
        self.assertEqual(1,report["experiments"]["E3"]["full"]["natural"]["arms"][s["arm"]]["successes"])
        self.assertEqual(3,len((self.path/"export/history.jsonl").read_text().splitlines()))
        self.assertIn("witness",self.command("show",*db,*tid))
        for exp in ("E4","E5","E6","E7"):
            row = self.command("start",*db,"--data",f"examples/{exp}.json")
            if row["decision"]["action"] in ("check","wait"):
                feedback = {"B":"B","passive":"wait"}.get(row["arm"],"C")
                self.command("feedback",*db,"--trial",row["trial_id"],
                             "--data",f"examples/{feedback}-feedback.json")

    def test_reuse_previous_episode_or_batch_is_rejected(self):
        model = policy.example_model()
        pilot = demo.template(True, True)
        ledger.register(self.db,pilot,model)
        with ledger.study(self.db,write=True) as book:
            trials.start(book,demo.request(next(book.progress()),"reused",1))
        formal = demo.template(False, True)
        test = self.path/"test"
        with self.assertRaises(ValueError):
            ledger.register(test,dict(formal,batches=pilot["batches"]),model,previous=[self.db])
        ledger.register(test, formal,model,previous=[self.db])
        with ledger.study(test,write=True) as book:
            block = next(b for b in book.progress() if b["experiment"] == "E3")
            with self.assertRaisesRegex(ValueError, "Development"):
                trials.start(book,demo.request(block,"reused",1))

    def test_stale_view_not_hidden_by_recent_camera(self):
        from types import SimpleNamespace
        net = SimpleNamespace(cameras=("left","right"),length=1)
        frame = {"observed_at_s":10,"view_at_s":{"left":10,"right":9}}
        with self.assertRaisesRegex(ValueError,"Unsynchronized"):
            control.perception_packet(net,[frame],10.01,2,.2)
        with self.assertRaisesRegex(ValueError,"Stale"):
            control.perception_packet(net,[frame],10.01,.2,2)
        frame["view_at_s"]["right"]=9.96
        with patch("pinexp.vision.predict",return_value={"belief":[0,1,0,0]}):
            packet=control.perception_packet(net,[frame],10.01,.2,.2)
            self.assertAlmostEqual(.05,packet["age_s"])

    def test_registration_template_not_silently_real(self):
        self.assertIn("TODO",self.command("register","--study",self.db,"--config",
                                          "configs/formal.json",error=True))
        self.assertFalse(self.db.exists())
