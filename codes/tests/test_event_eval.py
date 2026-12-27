import argparse
import io
import json
import math
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from pinexp.event_eval import add_commands, evaluate
from pinexp.policy import fit_model


def record(episode=0, **updates):
    return dict(dict(split="test", episode_id=str(episode), batch="test-day", synthetic=True,
                     dispatched=True, independent=True, before=1, action="check",
                     condition="natural", elapsed_s=1, done=False, after=1, evidence=4), **updates)


def trained(records, **config):
    rows = [dict(r, split="train", batch="dev-day", episode_id=f"train-{i}")
            for i, r in enumerate(records)]
    return fit_model(rows, probe_s=1, min_action_s=.5, threshold=.7, min_count=1, **config)


def terminal(action, success, t=1, **kwargs):
    return record(action=action, done=True, success=success, elapsed_s=t,
                  evidence=None, after=None, **kwargs)


class EventTests(unittest.TestCase):
    def setUp(self):
        self.model = trained([record(), record(evidence=1), terminal("check", False),
                              terminal("check", True), terminal("advance", True, 1),
                              terminal("advance", True, 2), terminal("advance", False, 1)])

    def test_joint_includes_both_terminals_conditional_marginal_does_not(self):
        report = evaluate(self.model, [record()])
        scores = report["groups"]["natural"]["check"]["scores"]
        joint = scores["joint_event"]
        self.assertAlmostEqual(joint["nll"], math.log(4))
        self.assertAlmostEqual(joint["brier"], .75)
        self.assertEqual(joint["confusion_actual_by_predicted"], {"1/4": {"terminal_fail": 1}})
        self.assertEqual(scores["live_after"]["brier"], 0)
        self.assertAlmostEqual(scores["live_evidence"]["nll"], math.log(2))
        self.assertAlmostEqual(scores["live_evidence"]["brier"], .5)
        self.assertAlmostEqual(scores["live_no_evidence"]["brier"], .25)
        result = evaluate(self.model, [terminal("check", True)])
        self.assertEqual(result["audit"][0]["joint_event"]["truth_probability"], .25)

    def test_zero_probability_does_not_disappear_or_add_smoothing(self):
        report = evaluate(self.model, [record(0), record(1, after=3)])
        score = report["groups"]["natural"]["check"]["scores"]["joint_event"]
        self.assertEqual((score["n"], score["zero_probability"]), (2, 1))
        self.assertIsNone(score["nll"])
        self.assertEqual(score["nll_status"], "infinite")
        self.assertAlmostEqual(score["brier"], 1)
        json.dumps(report, allow_nan=False)

    def test_live_condition_undefined_if_only_terminal_training(self):
        report = evaluate(trained([terminal("check", False)]), [record()])
        scores = report["groups"]["natural"]["check"]["scores"]
        self.assertEqual(scores["joint_event"]["zero_probability"], 1)
        self.assertIsNone(scores["live_no_evidence"]["brier"])

    def test_distinguish_no_evidence_from_missing_label(self):
        rows = [record(0, evidence=None), record(1, after=None), record(2, independent=False),
                record(3, dispatched=False), record(4, elapsed_s=.8), record(5, before=None)]
        out = evaluate(self.model, rows)["groups"]["natural"]["check"]
        self.assertEqual((out["rows"], out["dispatched"], out["independent"]), (6, 5, 4))
        self.assertEqual(out["scores"]["joint_event"]["n"], 0)
        self.assertEqual(out["scores"]["live_no_evidence"]["n"], 1)
        self.assertEqual(out["scores"]["live_after"]["n"], 1)
        self.assertEqual(out["reasons"]["noncomparable_probe_slot"], 1)

    def test_unknown_support_not_renormalized(self):
        rows = [record(0, belief=[.1, .9, 0, 0]), record(1)]
        out = evaluate(self.model, rows, source="belief")["groups"]["natural"]["check"]
        self.assertEqual(out["mean_unsupported_input_mass"], .1)
        self.assertEqual(out["scores"]["joint_event"]["n"], 0)
        self.assertEqual(out["reasons"], {"insufficient_training_support": 1, "missing_input": 1})

    def test_time_cdf_and_missing_budget_or_success(self):
        rows = [terminal("advance", True, 1, episode=0),
                terminal("advance", True, 1.1, episode=1),
                terminal("advance", None, episode=2),
                terminal("advance", True, episode=3, remaining_s=None)]
        out = evaluate(self.model, rows, remaining_s=1)["groups"]["natural"]["advance"]
        score = out["scores"]["in_budget"]
        self.assertEqual(score["n"], 2)
        self.assertAlmostEqual(score["nll"], -math.log(2/9)/2)
        self.assertAlmostEqual(score["brier"], 5/18)
        self.assertEqual(out["reasons"], {"missing_budget": 1, "missing_success": 1})

    def test_masked_uses_distinct_image_table(self):
        masked = record(condition="masked_long")
        m = trained([masked, record(evidence=1)], mask_box=[0, 0, 1, 1], frame_size=[2, 2])
        self.assertEqual(evaluate(m, [masked])["audit"][0]["joint_event"]["truth_probability"], 1)
        self.assertEqual(evaluate(self.model, [masked])["audit"][0]["reasons"],
                         ["no_masked_image_table"])

    def test_reject_overlap_and_sealed_conditions_even_if_not_dispatched(self):
        for row in [record(batch="dev-day"), record("train-1"), record(condition="masked_short"),
                    record(split="train"), record(synthetic=False), record(condition="unknown")]:
            with self.assertRaises(ValueError):
                evaluate(self.model, [dict(row, dispatched=False)])
        with self.assertRaises(ValueError):
            evaluate(self.model, [record(), record()])

    def test_cli_jsonl(self):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers())
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/"m").write_text(json.dumps(self.model))
            (folder/"rows").write_text(json.dumps(record())+"\n")
            args = parser.parse_args(["event-eval", "--model", str(folder/"m"),
                                      "--records", str(folder/"rows")])
            result = io.StringIO()
            with redirect_stdout(result):
                args.func(args)
            self.assertEqual(json.loads(result.getvalue())["rows"], 1)
