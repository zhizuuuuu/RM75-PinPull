import csv
import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pinexp import control, demo, design, ledger, policy, report, trials


class Studies(unittest.TestCase):
    def setUp(self):
        self.tm = tempfile.TemporaryDirectory()
        self.addCleanup(self.tm.cleanup)
        self.root = Path(self.tm.name)/"study"
        self.c = demo.template(False, synthetic=True)
        self.m = policy.example_model()
        ledger.register(self.root, self.c, self.m)

    def slot(self, book, exp, *, family=None, condition=None, stratum=None):
        return next(b for b in book.progress() if b["experiment"] == exp
                    and (family is None or family == b["family"])
                    and (condition is None or condition == b["condition"])
                    and (stratum is None or stratum == b["stratum"]))

    def test_pilot_counts_and_hidden_schedule(self):
        c = demo.template(True, synthetic=True)
        groups = design.schedule(c)
        self.assertEqual(24, sum(len(x["arms"]) for x in groups))
        self.assertEqual(4, sum(x["experiment"] == "E2" for x in groups))
        self.assertEqual(groups, design.schedule(c))
        with ledger.study(self.root) as db:
            self.assertNotIn("arms", next(db.progress()))
            for b in db.blocks:
                self.assertEqual(b["batch"] in self.c["replication_batches"], b["experiment"] == "E7")

    def test_protocol_rejections(self):
        for changes in [dict(experiments=["E1", "E3"]),
                        dict(development_batches=["tutorial", self.c["batches"][0]]),
                        dict(replication_batches=self.c["batches"]),
                        dict(synthetic=False), dict(validated_skills=["advance"]),
                        dict(short_s=1.5), dict(development_episodes=[]), dict(repeats=True)]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                design.validate(dict(self.c, **changes), self.m)
        with self.assertRaises(ValueError):
            design.validate(self.c, None)
        with self.assertRaises(FileExistsError):
            ledger.register(self.root, self.c, self.m)

    def test_frozen_checksum_and_strict_json(self):
        path = self.root/"design.json"
        path.write_text('{"seed":1, "seed":2}')
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            design.load_json(path)
        with self.assertRaisesRegex(ValueError, "Edited design"):
            with ledger.study(self.root):
                pass

    def test_duplicate_concurrent_start_is_atomic(self):
        with ledger.study(self.root) as db:
            req = demo.request(self.slot(db, "E3"), "same", 1)

        def attempt(_):
            try:
                with ledger.study(self.root, write=True) as db:
                    trials.start(db, req)
                return 1
            except ValueError:
                return 0
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(1, sum(pool.map(attempt, range(2))))
        with ledger.study(self.root) as db:
            self.assertEqual(1, len(list(db.records())))

    def test_rollback_and_append_only(self):
        with self.assertRaises(RuntimeError):
            with ledger.study(self.root, write=True) as db:
                req = demo.request(self.slot(db, "E3"), "t", 1)
                trials.start(db, req)
                raise RuntimeError("connection interrupted before assignment")
        with ledger.study(self.root, write=True) as db:
            self.assertFalse(list(db.records()))
            trials.start(db, req)
            with self.assertRaises(sqlite3.IntegrityError):
                db.db.execute("DELETE FROM event")

    def test_blind_score_and_denominator(self):
        with ledger.study(self.root, write=True) as db:
            b = self.slot(db, "E3")
            ids = [trials.start(db, demo.request(b, f"run-{i}", 1)) for i in range(4)]
            self.assertEqual(4, len({t["arm"] for t in ids}))
            self.assertFalse(report.ballots(db))
            with self.assertRaises(ValueError):
                trials.witness(db, ids[0]["blind_id"], demo.observation(1, b["target"]))
            for i in range(3):
                f = demo.operator(1, "other", "none")
                f["assisted"] = i == 1
                trials.finish(db, ids[i]["trial_id"], f)
            self.assertEqual({"blind_id","target","hold_s"}, set(report.ballots(db)[0]))
            for i in range(2):
                w = demo.observation(1, b["target"])
                with self.assertRaises(ValueError):
                    trials.witness(db, ids[i]["trial_id"], w)
                trials.witness(db, ids[i]["blind_id"], w)
                with self.assertRaises(ValueError):
                    trials.witness(db, ids[i]["blind_id"], w)
            out = report.summarize(db)
            self.assertEqual(4, out["started"])
            self.assertEqual(2, out["unknown"])
            self.assertEqual(1, out["status"]["open"])
            rows = [trials.score(db.config, r) for r in db.records()]
            self.assertEqual([1,0,0,0], [r["success"] for r in rows])
            self.assertEqual([0,0,1,1], [r["unknown"] for r in rows])

    def test_before_allocation_forecast_and_sealed(self):
        with ledger.study(self.root, write=True) as db:
            b = self.slot(db, "E5", stratum="positive")
            data = demo.request(b, "test-1", 1)
            for invalid in [dict(age_s=9), dict(age_s=-1), dict(state="held"),
                            dict(arm="C"), dict(stratum="positive"), dict(episode_id="tutorial"),
                            dict(belief=[0, 0, 0, 0]), dict(belief=[1,0,0,float("nan")])]:
                with self.subTest(inputs=invalid), self.assertRaises(ValueError):
                    trials.start(db, {**data, **invalid})
            self.assertFalse(list(db.records()))
            first = trials.start(db, data)
            second = trials.start(db, dict(data, episode_id="test-2"))
            self.assertEqual({first["arm"], second["arm"]}, {"A","C"})
            self.assertAlmostEqual(.35, first["decision"]["gain"])
            self.assertEqual("positive", first["stratum"])
            with self.assertRaises(ValueError):
                trials.start(db, dict(data, episode_id="test-3"))
            assigned = trials.start(db, dict(data, episode_id="test-3", belief=[0,1,0,0]))
            self.assertEqual("negative", assigned["stratum"])
            b = self.slot(db, "E7", family="forecast")
            bad = demo.request(b, "wrong-condition", 1)
            bad["condition"] = next(c for c in design.CONDITIONS if c != b["condition"])
            with self.assertRaisesRegex(ValueError,"next registered"):
                trials.start(db, bad)
            starts = [trials.start(db, demo.request(b, f"e7{i}", i)) for i in [1,3]]
            self.assertEqual({"A","C"}, {s["arm"] for s in starts})
            self.assertEqual(design.deadline(self.c, b["condition"]), starts[0]["deadline_s"])

    def test_same_check_b_and_c_different_permissions(self):
        with ledger.study(self.root, write=True) as db:
            b = self.slot(db, "E4")
            assignments = [trials.start(db, demo.request(b, str(i), 1)) for i in range(4)]
            arms = {a["arm"]: a["trial_id"] for a in assignments}
            evidence = dict(elapsed_s=1.0, stopped=False, evidence=1)
            for arm in ("A","B"):
                with self.assertRaises(ValueError):
                    trials.feedback(db, arms[arm], evidence)
            b_result = trials.feedback(db, arms["B"], dict(elapsed_s=1.0, stopped=False))
            c_result = trials.feedback(db, arms["C"], evidence)
            self.assertEqual("regrasp", b_result["branch"])
            self.assertEqual("advance", c_result["branch"])
            self.assertTrue(c_result["changed"])
            with self.assertRaises(ValueError):
                trials.feedback(db, arms["C"], evidence)
            result = trials.finish(db, arms["B"], demo.operator(1, "check", "advance"))
            self.assertEqual(["branch"], result["deviations"])
            self.assertEqual("B", db.lookup(arms["B"])["start"]["arm"])

    def test_witness_physical_pair_is_never_a_policy_input(self):
        with ledger.study(self.root, write=True) as db:
            b = self.slot(db, "E4")
            items = [trials.start(db, demo.request(b, str(i), 1)) for i in range(4)]
            s = next(x for x in items if x["arm"] == "B")
            with self.assertRaises(ValueError):
                trials.feedback(db, s["trial_id"], dict(elapsed_s=1, stopped=False, relation_after=0))
            trials.feedback(db, s["trial_id"], dict(elapsed_s=1, stopped=False))
            f = dict(demo.operator(1,"check","regrasp"), inference_s=0.4, visibility="partial")
            trials.finish(db, s["trial_id"], f)
            w = dict(demo.observation(4,b["target"]),relation_before=1,relation_after=0)
            with self.assertRaises(ValueError):
                trials.witness(db,s["blind_id"],dict(w,relation_after=4))
            trials.witness(db,s["blind_id"],w)
            panel = report.summarize(db)["experiments"]["E4"]["contact"]["natural"]["arms"]
            self.assertEqual(1,panel["B"]["physical_pairs"]["lost_grip"])
            self.assertEqual(1,panel["B"]["physical_pairs"]["counts"][1][0])
            self.assertEqual(0,panel["C"]["physical_pairs"]["observed"])
            self.assertEqual(0.4,panel["B"]["inference_s"]["mean"])

    def test_decimal_endpoint_and_unknown_bounds(self):
        with ledger.study(self.root, write=True) as db:
            b = self.slot(db, "E3")
            tid = trials.start(db, demo.request(b, "one", 1))["trial_id"]
            rec = db.lookup(tid)
        rec["start"]["deadline_s"] = .3
        c = dict(self.c, hold_s=.2)
        obs = dict(demo.observation(1,b["target"]), detached_held_since_s=.1, held_until_s=.3)
        log = demo.operator(1, "other","none")

        def outcome(f, w):
            r = trials.score(c, dict(rec, finish=f, witness=w))
            return (r["success"], r["unknown"])
        self.assertEqual((1,0),outcome(log, obs))
        for bad in [dict(held_until_s=.29), dict(dropped=True), dict(wrong_target=True),
                    dict(detached_held_since_s=.11, held_until_s=.31)]:
            self.assertEqual((0,0), outcome(log,{**obs,**bad}))
        for bad in [dict(trace_complete=False),dict(assisted=True),dict(retries=7),
                    dict(first_failure="timeout"),dict(duration=.1)]:
            self.assertEqual((0,0),outcome({**log,**bad}, {}))
        self.assertEqual((0,1), outcome(log, {}))

    def test_demo_and_exports(self):
        path = self.root.parent/"demo"
        result = demo.demo(path)
        self.assertEqual(24, result["pilot"]["started"])
        self.assertEqual(68, result["test"]["started"])
        summary = json.loads((path/"test-output/summary.json").read_text())
        self.assertEqual(set(self.c["experiments"]),set(summary["experiments"]))
        self.assertTrue(summary["synthetic"])
        for panel in summary["experiments"]["E7"]["forecast"].values():
            self.assertAlmostEqual(panel["observed_minus_predicted"],
                                   panel["contrasts"]["C-A"]["estimate"] - panel["forecast"]["mean"])
        self.assertFalse(summary["incomplete"])
        with (path/"test-output/trials.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(68,len({r["trial_id"] for r in rows}))
        self.assertEqual(0,result["robot_commands_sent"])


class FullController(unittest.TestCase):
    def setUp(self):
        self.c = demo.template(False, True)
        self.m = policy.example_model()
        self.packet = dict(at_s=2, age_s=.01, quality=1, belief=[.5,.5,0,0],
                           visible_target="左上", phase="contact", failure="none",
                           retries=0, continuous_s=0, attempted=False, protected_stop=False)

    def select(self, arm="v2", **changes):
        return control.select_full(self.c,self.m,arm,"左上",{**self.packet, **changes})["action"]

    def test_common_gates_and_baselines(self):
        self.assertEqual("pi05",self.select("frozen"))
        self.assertEqual("regrasp",self.select("retry",failure="slip"))
        self.assertEqual("help",self.select("retry",failure="slip",retries=2))
        self.assertEqual("help",self.select("align",failure="misaligned"))
        self.assertEqual("check",self.select())
        self.assertEqual("reacquire",self.select(age_s=.21))
        self.assertEqual("reacquire",self.select(quality=.1))
        self.assertEqual("help",self.select(visible_target="右上"))
        self.assertEqual("help",self.select(protected_stop=True))
        self.assertEqual("help",self.select(at_s=20))
        with self.assertRaises(ValueError):
            self.select(actual_target="左上")

    def test_online_hold_does_not_label_success(self):
        hold = dict(belief=[0,0,1,0],phase="hold",attempted=True,continuous_s=1)
        self.assertEqual("success_candidate",self.select(**hold))
        for change in (dict(attempted=False), dict(continuous_s=.999), dict(belief=[0,1,0,0])):
            self.assertEqual("reacquire",self.select(**{**hold, **change}))

    def test_feedback_waits_for_real_packet(self):
        def replay(stream):
            return control.replay(self.c,self.m,"v2","左上",stream)
        self.assertTrue(replay([self.packet])["pending_feedback"])
        packet = dict(at_s=3,stopped=False,evidence=1)
        result = replay([self.packet,packet])
        self.assertEqual("advance",result["decisions"][-1]["action"])
        self.assertIsNone(result["observed_success"])
        with self.assertRaises(ValueError):
            replay([self.packet,dict(packet,at_s=1)])
        with self.assertRaises(ValueError):
            replay([self.packet,dict(packet,stopped=True),dict(self.packet,at_s=4)])
