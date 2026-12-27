"""Hand-computed contrasts and edge conditions, independent of the ledger."""
import argparse
import io
import json
import unittest
from contextlib import redirect_stdout

from pinexp.stats import MIN_BATCHES, add_commands, analyze, power


def trial(i, arm, y, *, experiment="E3", family="full", block="1", **extra):
    base = dict(trial_id=str(i), experiment=experiment, family=family,
                condition="natural", target="T1", site="S1", batch="day", block=block,
                arm=arm, duration=2.0, state="", stratum="",
                success=int(y == 1), unknown=int(y is None))
    return dict(base, **extra)


def panel(rows, **kwargs):
    root = analyze(rows, **kwargs)["experiments"]
    first = rows[0]
    return root[first["experiment"]][first["family"]][first["condition"]]


class AnalysisTests(unittest.TestCase):
    def test_unknown_and_known_failures(self):
        rows = []
        for i, (v2, retry) in enumerate([(1, None), (None, 1), (1, None), (0, 0)]):
            rows.extend([trial(2*i, "v2", v2, block=str(i), assisted=i == 3,
                               first_failure="alignment" if i == 3 else ""),
                         trial(2*i+1, "retry", retry, block=str(i), duration=None)])
        report = panel(rows)
        self.assertEqual(report["arms"]["retry"]["duration"]["mean"], None)
        self.assertEqual(report["arms"]["v2"]["first_failure"]["alignment"], 1)
        self.assertEqual(report["arms"]["v2"]["starts"], 4)
        self.assertEqual(report["arms"]["v2"]["events"]["assisted"]["yes"], 1)
        self.assertIsNone(report["arms"]["v2"]["events"]["stopped"]["rate_observed"])
        self.assertEqual(report["arms"]["retry"]["missing_bounds"], [.25, .75])
        c = report["contrasts"]["v2-retry"]
        self.assertEqual(c["estimate"], .25)
        self.assertEqual(c["missing_bounds"], [-.25, .5])
        self.assertIsNone(c["ci95"])
        self.assertEqual(c["status"], "few_batches")

    def test_incomplete_never_drops_a_start(self):
        rows = [trial(0, "v2", 1, deviations="action|branch"), trial(1, "retry", 0),
                trial(2, "v2", None, block="2", status="open")]
        self.assertEqual(panel(rows)["arms"]["v2"]["deviations"], {"action": 1, "branch": 1})
        self.assertEqual(panel(rows)["arms"]["v2"]["status_counts"]["open"], 1)
        c = panel(rows)["contrasts"]["v2-retry"]
        self.assertEqual(c["status"], "unbalanced_blocks")
        self.assertIsNone(c["estimate"])
        self.assertEqual(c["raw_difference"], .5)
        self.assertEqual(c["missing_bounds"], [.5, 1])
        rows[1]["site"] = "other"
        self.assertEqual(panel(rows)["contrasts"]["v2-retry"]["unbalanced_blocks"], 3)
        self.assertIsNone(panel(rows[:1])["contrasts"]["v2-retry"]["raw_difference"])

    def test_distinguishes_pilots_full_and_controlled(self):
        pilot = [trial(i, arm, y, experiment="E1")
                 for i, (arm, y) in enumerate([("v2", 1), ("retry", 0)])]
        for i, (state, arm) in enumerate([("held", "advance"), ("held", "regrasp"),
                                         ("unheld", "advance"), ("unheld", "regrasp")]):
            pilot.append(trial(i+2, arm, i in (0, 3), state=state, family="contact", experiment="E2"))
        e = analyze(pilot)["experiments"]
        self.assertIsNone(e["E1"]["full"]["natural"]["primary"])
        c = e["E2"]["contact"]["natural"]["contrasts"]
        self.assertEqual(c["held:advance-regrasp"]["estimate"], 1)
        self.assertEqual(c["unheld:advance-regrasp"]["estimate"], -1)
        self.assertEqual(c["interaction"]["estimate"], 2)

    def test_e4_use_all_trials_not_only_revisions(self):
        rows = [trial(i, a, i == 2, experiment="E4", family="contact", changed=False)
                for i, a in enumerate(("A", "B", "C", "passive"))]
        out = panel(rows)
        self.assertEqual(out["arms"]["C"]["events"]["changed"]["yes"], 0)
        for b in ("B", "A", "passive"):
            self.assertEqual(out["contrasts"]["C-"+b]["estimate"], 1)

    def test_e5_interaction_bounds_and_missing_layer(self):
        rows = [trial(i, a, y, stratum=level, experiment="E5", family="forecast")
                for i, (a, y, level) in enumerate([("A", None, "positive"), ("C", 1, "positive"),
                                                   ("A", 1, "negative"), ("C", None, "negative")])]
        c = panel(rows)["contrasts"]
        self.assertEqual(c["interaction"]["estimate"], 2)
        self.assertEqual(c["interaction"]["missing_bounds"], [0, 2])
        self.assertEqual(c["C-A"]["estimate"], 0)
        self.assertIsNone(panel(rows[:2])["contrasts"]["interaction"]["estimate"])
        self.assertIsNone(panel(rows[1:3])["contrasts"]["C-A"]["estimate"])

    def test_batch_resampling_not_frame_bootstrap(self):
        rows = []
        for j in range(10):
            for arm in ("retry", "v2"):
                rows.append(trial(len(rows), arm, arm == "v2" and j < 9, batch=f"b{j}"))
        c = panel(rows)["contrasts"]["v2-retry"]
        self.assertEqual(c["estimate"], .9)
        self.assertEqual(c["randomization_test"]["two_sided_sharp_null_p"], 2 / 512)
        # Duplicating every pair within its original batch must not create
        # additional independent units for the cluster bootstrap.
        twice = rows + [dict(r, trial_id=r["trial_id"]+"c", block="2") for r in rows]
        d = panel(twice[::-1])["contrasts"]["v2-retry"]
        self.assertEqual(c["ci95"], d["ci95"])
        self.assertLess(c["ci95"][0], c["ci95"][1])
        self.assertEqual(d["matched_batches_per_term"], [10])
        self.assertEqual(c, panel(rows[::-1])["contrasts"]["v2-retry"])

    def test_e5_reuses_same_batches_in_both_layers(self):
        # The two effects always vary together. Resampling strata independently
        # would yield a nonzero-width interval for an invariant interaction.
        rows = []
        for b in range(MIN_BATCHES):
            for level in ["negative", "positive"]:
                for a in ("A", "C"):
                    rows.append(trial(len(rows), a, a == "C" and b % 2,
                                      experiment="E5", family="forecast", stratum=level,
                                      batch=f"b{b}", block=level))
        c = panel(rows, draws=500)["contrasts"]
        self.assertEqual(c["positive:C-A"]["estimate"], .5)
        self.assertIsNotNone(c["positive:C-A"]["ci95"])
        self.assertEqual(c["interaction"]["estimate"], 0)
        self.assertEqual(c["interaction"]["status"], "degenerate_bootstrap")
        self.assertIsNone(c["interaction"]["ci95"])

    def test_choice_fixed_comparator_and_separate_e7_conditions(self):
        rows = []
        conditions = ["normal_long", "normal_short", "masked_long", "masked_short"]
        for cond in conditions:
            for arm in ("D", "threshold", "score", "A"):
                rows.append(trial(len(rows), arm, cond == "masked_short" and arm == "D",
                                  experiment="E7", family="choice", condition=cond, fixed_arm="A"))
        rows.append(trial(len(rows), "v2", 1, experiment="E7"))
        out = analyze(rows)["experiments"]["E7"]
        self.assertEqual(set(out["full"]), {"natural"})
        self.assertEqual(set(out["choice"]), set(conditions))
        self.assertEqual(out["choice"]["masked_short"]["contrasts"]["D-score"]["estimate"], 1)
        self.assertEqual(out["choice"]["normal_long"]["contrasts"]["D-score"]["estimate"], 0)
        choose = [dict(r, experiment="E6", condition="natural") for r in rows[:4]]
        self.assertEqual(panel(choose)["fixed_comparison"], "D-A")
        choose[0]["fixed_arm"] = "C"
        with self.assertRaises(ValueError):
            panel(choose)

    def test_e7_effect_does_not_require_paired_signs(self):
        rows = [trial(0, "A", 1, forecast=.1, stratum="positive", experiment="E7",
                      family="forecast", condition="masked_short"),
                trial(1, "C", 0, forecast=-.4, stratum="negative", experiment="E7",
                      family="forecast", condition="masked_short")]
        out = panel(rows)
        self.assertEqual(out["contrasts"]["C-A"]["estimate"], -1)
        self.assertNotIn("interaction", out["contrasts"])
        self.assertAlmostEqual(out["forecast"]["mean"], -.15)
        rows[0].update(forecast=-.2, stratum="negative")
        self.assertEqual(panel(rows)["contrasts"]["C-A"]["estimate"], -1)

    def test_rejects_invalid_or_duplicated_rows(self):
        row = trial(0, "v2", 1)
        for changes in (dict(unknown=1), dict(duration=float("nan")), dict(batch=""),
                        dict(checked="no"), dict(forecast=2)):
            with self.assertRaises(ValueError):
                analyze([dict(row, **changes)])
        with self.assertRaises(ValueError):
            analyze([row, row])


class PowerTests(unittest.TestCase):
    def test_deterministic_and_explicit_denominators(self):
        plan = dict(per_cell=2, batches=[8], simulations=30, draws=99, missing=.1)
        e5 = power("E5", [.5, .7, .5, .4], **plan)
        self.assertEqual(e5, power("E5", [.5, .7, .5, .4], **plan))
        self.assertAlmostEqual(e5["expected_verified_difference"], .27)
        self.assertEqual(e5["scenarios"][0]["starts_in_contrast_only"], 64)
        self.assertIn("under_equal_arm_null", e5["scenarios"][0])
        with self.assertRaises(ValueError):
            power("E3", [.5, .8], batch_sd=.3, **plan)
        with self.assertRaises(ValueError):
            power("E5", [.5, .8], **plan)

    def test_cli_and_degenerate_interval_handling(self):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers())
        args = parser.parse_args("power --experiment E3 --rates 0 1 --per-cell 2 --batches 8 "
                                 "--simulations 10 --draws 99".split())
        text = io.StringIO()
        with redirect_stdout(text):
            args.func(args)
        report = json.loads(text.getvalue())
        self.assertEqual(report["scenarios"][0]["starts_in_contrast_only"], 32)
        effect = report["scenarios"][0]["under_effect"]
        self.assertEqual(effect["degenerate_fraction"], 1)
        self.assertEqual(effect["exclude_zero_rate"], 0)
