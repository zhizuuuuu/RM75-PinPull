import argparse
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from pinexp.policy import (
    ARMS, add_commands, decide, example_model, fit_model, forecast, model_id, resolve,
)


B = [.5, .5, 0, 0]


def sample_records():
    """One initial state, two possible live states and one premature terminal."""
    rows = []
    for i in (0, 1):
        for act in ("advance", "regrasp"):
            rows.append(dict(action=act, before=i, done=True, elapsed_s=1,
                             success=(i == int(act == "advance"))))
    rows += [
        dict(action="check", before=0, done=False, elapsed_s=1, after=0, evidence=0),
        dict(action="check", before=0, done=False, elapsed_s=1, after=1, evidence=1),
        dict(action="check", before=0, done=True, elapsed_s=.5, success=False),
        dict(action="check", before=0, done=True, elapsed_s=.5, success=True),
    ]
    return [dict(row, episode_id=f"e{i}", batch=f"b{i//3}", split="train",
                 condition="natural", dispatched=True, independent=True)
            for i, row in enumerate(rows)]


def fit(rows, **kwargs):
    return fit_model(rows, **dict(dict(probe_s=1, min_action_s=1, min_count=1,
                                        threshold=.65), **kwargs))


class PolicyTests(unittest.TestCase):
    def test_example_numbers(self):
        plan = forecast(example_model(), B, 10)
        for arm, p, u in [("A", .5, .5), ("B", .525, .425), ("C", .85, .75)]:
            self.assertAlmostEqual(plan["values"][arm]["probability"], p)
            self.assertAlmostEqual(plan["values"][arm]["utility"], u)
        self.assertAlmostEqual(plan["utility_gain"], .25)
        self.assertAlmostEqual(plan["gain"], .35)
        self.assertNotEqual(plan["gain"], plan["utility_gain"])

    def test_precommit_no_feedback(self):
        plan = forecast(example_model(), B, 10)
        b, c = decide(plan, "B"), decide(plan, "C")
        self.assertEqual(b["pre_branch"], c["pre_branch"])
        self.assertEqual(b["pre_branch"], "regrasp")
        self.assertEqual(resolve(b, None, 1), resolve(b, 1, 1))
        self.assertEqual(resolve(b, 1, 1)["branch"], "regrasp")
        after = resolve(c, 1, 1)
        self.assertEqual(after["branch"], "advance")
        self.assertTrue(after["changed"])
        self.assertAlmostEqual(after["posterior"][1], (.5 * .95 * .85) /
                               (.5 * .95 * .85 + .525 * .15))
        self.assertNotIn("posterior", plan)
        self.assertEqual(resolve(c, 2, 1)["branch"], "help")
        with self.assertRaises(ValueError):
            resolve(c, None, 1)

    def test_mask_merges_before_optimization(self):
        p = forecast(example_model(), B, 2, "masked_short")
        self.assertAlmostEqual(p["values"]["C"]["probability"], .525)
        c = decide(p, "C")
        self.assertEqual(resolve(c, 0, 1), resolve(c, 1, 1))
        self.assertEqual(resolve(c, 0, 1)["evidence"], 4)
        self.assertNotEqual(decide(p, "D")["action"], "check")
        self.assertEqual(decide(p, "threshold")["action"], "check")

    def test_controls(self):
        p = forecast(example_model(), B, 10)
        self.assertEqual(decide(p, "score")["action"], "advance")
        self.assertEqual(decide(p, "D")["action"], "check")
        self.assertEqual(decide(p, "v2")["action"], "check")
        self.assertEqual(decide(p, "passive")["action"], "wait")
        for arm in ARMS:
            d = decide(json.loads(json.dumps(p, allow_nan=False)), arm)
            self.assertEqual(resolve(d, stopped=True)["branch"], "help")
            json.dumps(d, allow_nan=False)

    def test_terminal_mass_and_discount(self):
        m = fit(sample_records(), check_cost=.02, discount=.25)
        p = forecast(m, [1, 0, 0, 0], 2)
        self.assertEqual(p["probes"]["check"]["live_probability"], .5)
        self.assertAlmostEqual(p["values"]["C"]["probability"], .75)
        self.assertAlmostEqual(p["values"]["B"]["probability"], .5)
        # .25 early win at .5 s, .5 live wins after two seconds. Cost once.
        self.assertAlmostEqual(p["values"]["C"]["utility"], .25*.5 + .5*.25**2 - .02)
        self.assertEqual(m["development_batches"], ["b0", "b1", "b2"])
        self.assertEqual(len(m["development_episodes"]), 8)

    def test_no_unobserved_truth_or_unavailable_skill(self):
        p = forecast(example_model(), B, 3, allowed=["regrasp"])
        self.assertIsNone(p["gain"])
        self.assertEqual(decide(p, "C")["action"], "help")
        self.assertEqual(decide(p, "A")["action"], "regrasp")
        p = forecast(fit(sample_records(), min_count=2), [1, 0, 0, 0], 2)
        self.assertIsNone(p["gain"])
        self.assertEqual(decide(p, "D")["action"], "help")
        self.assertIsNone(forecast(fit(sample_records()), B, 2)["gain"])

    def test_budget_and_overrun(self):
        m = example_model()
        p = forecast(m, B, 1.9)
        self.assertIsNone(p["gain"])
        self.assertEqual(decide(p, "C")["action"], "help")
        c = decide(forecast(m, B, 4), "C")
        self.assertEqual(resolve(c, 1, .5)["reason"], "incomplete_slot")
        self.assertEqual(resolve(c, 1, 3.1)["reason"], "insufficient_time")
        self.assertEqual(resolve(c, 1, 2)["branch"], "help")
        self.assertEqual(resolve(c, 1, 2, model=m)["branch"], "advance")
        m["threshold"] = .6
        with self.assertRaises(ValueError):
            resolve(c, 1, 2, model=m)

    def test_empirical_duration_cdf(self):
        m = example_model()
        m["table"]["advance"][1] = dict(n=3, wins=[1.0, 2.0], live=[])
        for sec, expected in [(1, 1/3), (2, 2/3)]:
            p = forecast(m, [0, 1, 0, 0], sec)
            self.assertAlmostEqual(p["values"]["A"]["probability"], expected)

    def test_tamper_detection(self):
        p = forecast(example_model(), B, 2)
        d = decide(p, "B")
        p["gain"] = .99
        d["pre_branch"] = "advance"
        with self.assertRaises(ValueError):
            decide(p, "D")
        with self.assertRaises(ValueError):
            resolve(d, 0, 1)

    def test_fit_validation(self):
        for change in [dict(split="test"), dict(condition="masked_short"), dict(evidence=5),
                       dict(independent=False), dict(dispatched=False),
                       dict(evidence=None), dict(episode_id="e0"), dict(elapsed_s=1.5),
                       dict(success=True), dict(after=True)]:
            rows = sample_records()
            rows[4].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit(rows)
        rows = sample_records()
        rows[0]["success"] = None
        with self.assertRaises(ValueError):
            fit(rows)

    def test_invalid_input_fails_closed(self):
        for b in ([.8, .9, 0, 0], [1, 0, 0, math.nan], [1, False, 0, 0], [.5, .5]):
            with self.assertRaises(ValueError):
                forecast(example_model(), b, 2)
        m = example_model()
        m["table"]["check"][0]["n"] = 3
        with self.assertRaises(ValueError):
            model_id(m)

    def test_cli_freeze_roundtrip(self):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers())

        def run(*args):
            cmd = parser.parse_args(list(map(str, args)))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                cmd.func(cmd)
            return json.loads(out.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            m, f, d = [Path(tmp)/name for name in ("m", "f", "d")]
            run("policy-example", "--out", m)
            run("policy-forecast", "--model", m, "--belief", *B, "--remaining-s", 3, "--out", f)
            run("policy-decide", "--forecast", f, "--arm", "C", "--out", d)
            r = run("policy-resolve", "--decision", d, "--elapsed-s", 1, "--evidence", 1)
            self.assertEqual(r["branch"], "advance")
            with self.assertRaises(FileExistsError):
                run("policy-example", "--out", m)


    def test_local_box_works_on_a_copy(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow needed for image adapter")
        from pinexp.policy import mask_frame
        original = Image.new("RGB", (4, 4), (22, 33, 44))
        normal = mask_frame(original, [1, 1, 3, 3], "normal_short")
        masked = mask_frame(original, [1, 1, 3, 3], "masked_short")
        self.assertEqual(masked.getpixel((1, 1)), (0, 0, 0))
        self.assertEqual(normal.getpixel((1, 1)), (22, 33, 44))
        self.assertEqual(masked.getpixel((3, 1)), (22, 33, 44))
        self.assertEqual(original.getpixel((1, 1)), (22, 33, 44))
        for box in ((0, 0, 4, 4), (1, 1, 5, 2), (-1, 1, 3, 2)):
            with self.assertRaises(ValueError):
                mask_frame(original, box, "normal_short")

    def test_masked_condition_fit_separate_no_sealed_data(self):
        rows = sample_records()
        rows.extend([dict(rows[4], episode_id="m1", condition="masked_long", evidence=4),
                     dict(rows[5], episode_id="m2", condition="masked_long", evidence=4)])
        m = fit(rows, frame_size=[4, 4], mask_box=[1, 1, 3, 3])
        p = forecast(m, [1, 0, 0, 0], 2, "masked_short")
        self.assertAlmostEqual(p["values"]["C"]["probability"], .5)
        c = decide(p, "C")
        self.assertEqual(resolve(c, 4, 1)["posterior"], [.5, .5, 0, 0])
        self.assertEqual(resolve(c, 0, 1)["reason"], "unseen_evidence")
        normal = forecast(m, [1, 0, 0, 0], 2, "normal_short")
        self.assertAlmostEqual(normal["values"]["C"]["probability"], .75)
        with self.assertRaises(ValueError):
            fit(rows)
        with self.assertRaises(ValueError):
            forecast(fit(sample_records()), [1, 0, 0, 0], 2, "masked_short")


    def test_reject_mixed_training_origins(self):
        rows = sample_records()
        rows[0]["synthetic"] = True
        with self.assertRaises(ValueError):
            fit(rows)
        self.assertTrue(fit([dict(r, synthetic=True) for r in rows])["synthetic"])

    def test_bruteforce_reference_for_every_percent_held(self):
        # Independent two-state calculation. A well-chosen response to evidence
        # cannot underperform the same physical check with a locked response.
        m = example_model()
        for k in range(101):
            held = k / 100
            p = forecast(m, [1-held, held, 0, 0], 2)
            after = held * .95
            adaptive = (max(.85*after, .15*(1-after))
                        + max(.15*after, .85*(1-after)))
            self.assertAlmostEqual(p["values"]["C"]["probability"], adaptive)
            self.assertAlmostEqual(p["values"]["B"]["probability"], max(after, 1-after))
            self.assertAlmostEqual(p["gain"], adaptive - max(held, 1-held))

