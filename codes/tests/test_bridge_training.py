"""Synthetic unit cases for the fit boundary. Runtime trace checks have their own tests."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pinexp.design import load_json
from pinexp.mbrl import replay
from pinexp.rl_bridge import training
from tests.test_decision_replay import artificial, make_record


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.config, steps = artificial()
        self.config["training_batches"] += ["B", "C"]
        self.records = []
        for step in steps:
            r = make_record(self.config)
            r.update(episode_id=step["episode_id"], trace={"release": "unit-fixture"})
            r["execution"].update(selected=step["action"], actual=step["action"],
                                  elapsed_s=step["elapsed_s"], source="uniform")
            r["review"].update({k: step.get(k) for k in ("before", "after", "done", "evidence",
                                                         "success")})
            self.records.append(r)
        mock = patch.object(training, "_validate_trace")
        self.guard = mock.start()
        self.addCleanup(mock.stop)

    def new_record(self, report):
        parent = report["snapshot"]
        r = deepcopy(self.records[2])
        r.update(episode_id="new", batch="B", round=1, collector=parent["version"],
                 advice=replay.replay(parent, r["decision"], synthetic=True))
        self.assertEqual(r["advice"]["first"], "check")
        r["execution"].update(source="planner", propensity=1)
        return r

    def reject(self, record, reason, previous=None):
        report = training.update(self.config, [record], previous=previous)
        self.assertIsNone(report["snapshot"])
        self.assertEqual(report["accepted"], 0)
        self.assertIn(reason, report["audit"][0]["reasons"])

    def test_save_reload_and_cumulative_fit_with_new_batch(self):
        parent = training.update(self.config, self.records)
        self.assertEqual(parent["accepted"], 6)
        self.assertEqual(parent["rows"], artificial()[1])
        with TemporaryDirectory() as directory:
            path = Path(directory, "report.json")
            training.save(parent, path)
            with self.assertRaises(FileExistsError):
                training.save(parent, path)
            stored = load_json(path)
        child = training.update(self.config, [self.new_record(parent)], previous=stored)
        self.assertEqual(stored, parent)
        self.assertEqual(child["accepted"], 1)
        self.assertEqual(child["rows"][:-1], parent["rows"])
        self.assertEqual(child["snapshot"]["n"], 7)
        self.assertEqual(child["snapshot"]["parent"], parent["snapshot"]["version"])
        self.assertEqual(child["parent_report"], parent["version"])

    def test_selection_alone_never_counts(self):
        r = self.records[0]
        for change, code in [
            (dict(dispatched=False), "no_verified_dispatch"),
            (dict(actual="regrasp"), "selection_dispatch_mismatch"),
            (dict(propensity=1), "invalid_uniform_draw"),
            (dict(source="manual"), "invalid_uniform_draw"),
        ]:
            self.reject(dict(r, execution=r["execution"] | change), code)
        self.reject(dict(r, trace=None), "missing_trace")
        self.guard.side_effect = ValueError("protective_stop")
        self.reject(r, "protective_stop")

    def test_unknown_assisted_or_unverified_not_labelled_failures(self):
        r = self.records[0]
        for change, code in [
            (dict(assisted=True), "assisted"),
            (dict(success=None), "missing_or_invalid_outcome"),
            (dict(complete=False), "missing_or_invalid_outcome"),
            (dict(independent=False), "no_independent_witness"),
        ]:
            self.reject(dict(r, review=r["review"] | change), code)
        ok = training.update(self.config, [r])
        self.assertIs(ok["rows"][0]["success"], False)

    def test_synthetic_batch_and_version_boundaries(self):
        r = self.records[0]
        self.reject(dict(r, synthetic=False), "source_mismatch")
        self.reject(dict(r, batch="reserved"), "unregistered_or_held_out_batch")
        self.reject(dict(r, condition="controlled"), "outside_natural_autonomy")
        self.reject(dict(r, round=1), "wrong_initial_collector")
        self.reject(dict(r, decision=r["decision"] | dict(versions=dict.fromkeys(
            self.config["versions"], "replaced"))), "version_mismatch")
        conflict = dict(self.records[1], split="eval")
        report = training.update(self.config, [r, conflict])
        self.assertIsNone(report["snapshot"])
        self.assertIn("non_training_batch", report["audit"][0]["reasons"])
        with self.assertRaises(ValueError):
            training.update(dict(self.config, held_out_batches=["toy"]), [r])

    def test_duplicate_episode_and_changed_calibration_exclude_both(self):
        r, s = self.records[:2]
        for other, reason in [(r, "duplicate_episode"), (dict(s, decision=s["decision"] |
                dict(calibrated_by="different")), "calibration_changed")]:
            report = training.update(self.config, [r, other])
            self.assertIsNone(report["snapshot"])
            self.assertTrue(all(reason in item["reasons"] for item in report["audit"]))

    def test_history_reserves_rejected_starts_and_batches(self):
        parent = training.update(self.config, self.records + [dict(self.records[0], batch="C",
                                                                  episode_id="bad", trace=None)])
        r = self.new_record(parent)
        self.reject(dict(r, batch="toy"), "reused_batch", parent)
        self.reject(dict(r, batch="C"), "reused_batch", parent)
        self.reject(dict(r, episode_id="bad"), "duplicate_episode", parent)
        self.reject(dict(r, collector="stale"), "wrong_round_or_collector", parent)
        self.reject(dict(r, advice=None), "advice_replay_mismatch", parent)
        self.reject(dict(r, execution=r["execution"] | dict(source="uniform")),
                    "planner_action_mismatch", parent)
        self.reject(dict(r, decision=r["decision"] | dict(calibrated_by="new")),
                    "calibration_changed", parent)
        parent["rows"][0]["success"] = True
        with self.assertRaisesRegex(ValueError, "checksum"):
            training.update(self.config, [r], previous=parent)

    def test_bad_duration_or_bad_record_does_not_hide_valid_start(self):
        self.records[1]["execution"]["elapsed_s"] = 1
        self.records[2]["execution"]["elapsed_s"] = .9
        result = training.update(self.config, [None] + self.records[:3])
        self.assertEqual(result["accepted"], 1)
        self.assertEqual([entry["reasons"] for entry in result["audit"]],
                         [["invalid_record"], [], ["success_before_min_action"],
                          ["invalid_check_duration"]])


if __name__ == "__main__":
    unittest.main()
