"""Hand-counted models for the contact learner. No simulator or device access."""
import json
from copy import deepcopy
import unittest

from pinexp.mbrl.rounds import START, fit_round, recommend


SKILLS = ("advance", "regrasp", "check")
MIXED = [.5, .5, 0, 0]


def config(**overrides):
    return dict(synthetic=True, probe_s=1, min_action_s=2, horizon_s=6, min_count=1,
                versions=dict(base="mock-135000", perception="p1", skills="s1", protocol="a1"),
                training_batches=["train-0", "train-1"], held_out_batches=["locked"]) | overrides


def records():
    """At two seconds, advance wins only if held and regrasp only if unheld."""
    rows = [dict(action=a, before=i, elapsed_s=2, done=True, success=(i == int(a == "advance")))
            for i in (0, 1) for a in SKILLS[:2]]
    rows.extend(dict(action="check", before=i, elapsed_s=1, done=False, after=i, evidence=i)
                for i in (0, 1))
    return [dict(row, episode_id=f"u{j}", batch="train-0", split="train", synthetic=True,
                 condition="natural", independent=True, dispatched=True, round=0,
                 collector=START, propensity=1/3, complete=True, assisted=False,
                 versions=config()["versions"]) for j, row in enumerate(rows)]


def plan(snapshot, seconds=4, belief=MIXED, allowed=SKILLS):
    return recommend(snapshot, belief, seconds, allowed=allowed)


class ContactRoundTests(unittest.TestCase):
    def test_feedback_noise_and_slip_are_marginalized_before_selecting(self):
        rows = records()
        # Unheld yields either signal equally. In one of four held checks
        # the grasp slips and signal 0 is observed. No oracle at decision time.
        rows += [dict(rows[4], episode_id="false-pos", evidence=1),
                 dict(rows[5], episode_id="slip", after=0, evidence=0),
                 dict(rows[5], episode_id="held-2"), dict(rows[5], episode_id="held-3")]
        result = plan(fit_round(config(), rows))
        self.assertEqual(result["first"], "check")
        self.assertEqual(result["branches"], {"0": "regrasp", "1": "advance"})
        detail = result["branch_detail"]
        self.assertAlmostEqual(detail["0"]["probability"], 3/8)
        self.assertAlmostEqual(detail["0"]["posterior"][1], 0)
        self.assertAlmostEqual(detail["1"]["probability"], 5/8)
        self.assertAlmostEqual(detail["1"]["posterior"][1], 3/5)
        self.assertAlmostEqual(result["direct"], .5)
        self.assertAlmostEqual(result["check"], .75)

    def test_early_terminal_mass_and_explicit_no_evidence(self):
        rows = records()
        for check in rows[4:]:
            i = check["before"]
            rows.append(dict(check, episode_id=f"unknown-signal-{i}", evidence=4))
            for won in (True, False):
                terminal = dict(check, episode_id=f"end-{i}-{won}", done=True,
                                elapsed_s=.5, success=won)
                del terminal["after"], terminal["evidence"]
                rows.append(terminal)
        result = plan(fit_round(config(), rows))
        branches = result["branch_detail"]
        self.assertAlmostEqual(sum(b["probability"] for b in branches.values()), .5)
        self.assertEqual(branches["4"]["posterior"], MIXED)
        self.assertAlmostEqual(result["check"], .25 + .25 + .25 * .5)

    def test_cumulative_update_changes_plan_without_mutating_parent(self):
        rows = records()
        parent = fit_round(config(), rows)
        original = json.loads(json.dumps(parent))
        self.assertEqual(parent["parent"], START)
        self.assertEqual(plan(original)["first"], "check")
        extra = [dict(row, episode_id="new-" + row["episode_id"], batch="train-1",
                      collector=parent["version"], round=1, evidence=1 - row["evidence"])
                 for row in rows[4:]]
        child = fit_round(config(), rows + extra, previous=parent)
        self.assertEqual(parent, original)
        self.assertEqual((child["round"], child["n"]), (1, 8))
        self.assertEqual(child["parent"], parent["version"])
        self.assertNotEqual(child["version"], parent["version"])
        self.assertEqual(child, fit_round(config(), rows + extra, previous=original))
        result = plan(child)
        self.assertEqual(result["version"], child["version"])
        self.assertAlmostEqual(result["check"], .5)
        self.assertAlmostEqual(result["direct"], .5)
        self.assertIn(result["first"], SKILLS[:2])  # no check on a tie

    def test_history_parent_and_episode_identity(self):
        rows = records()
        parent = fit_round(config(), rows)
        new = dict(rows[0], episode_id="new", round=1, batch="train-1", collector=parent["version"])
        changed = deepcopy(rows)
        changed[0]["success"] = not changed[0]["success"]
        for prefix, additional in [
            (rows, []), (changed, [new]), (rows[::-1], [new]),
            (rows, [dict(new, collector=START)]), (rows, [dict(new, round=2)]),
            (rows, [dict(new, batch="train-0")]), (rows, [dict(new, episode_id="u0")]),
        ]:
            with self.assertRaises(ValueError):
                fit_round(config(), prefix + additional, previous=parent)
        with self.assertRaises(ValueError):
            fit_round(config(min_count=2), rows + [new], previous=parent)
        with self.assertRaises(ValueError):
            fit_round(config(), rows + [rows[0]])
        parent["model"]["table"]["advance"][1]["wins"] = []
        with self.assertRaises(ValueError):
            plan(parent)
        with self.assertRaises(ValueError):
            fit_round(config(), rows + [new], previous=parent)

    def test_eligibility_and_missing_data(self):
        rows = records()
        for key, value in [
            ("synthetic", False), ("synthetic", 1), ("split", "dev"), ("batch", "locked"),
            ("batch", "unregistered"), ("condition", "masked_short"), ("propensity", 0),
            ("propensity", 1.01), ("propensity", float("nan")), ("versions", {}),
            ("dispatched", False), ("independent", False), ("complete", False),
            ("assisted", True), ("collector", "future"), ("round", True),
            ("before", 2), ("before", True), ("action", "wait"), ("success", None),
            ("success", 1), ("elapsed_s", 0), ("elapsed_s", 7), ("evidence", 4),
            ("unexpected", True),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                fit_round(config(), [rows[0] | {key: value}] + rows[1:])
        for i, key in [(0, "success"), (0, "collector"), (0, "versions"),
                       (4, "after"), (4, "evidence"), (4, "done")]:
            bad = deepcopy(rows)
            del bad[i][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                fit_round(config(), bad)
        for change in [dict(after=2), dict(evidence=3), dict(evidence=None), dict(success=False),
                       dict(elapsed_s=.5), dict(elapsed_s=1.01), dict(action="advance")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_round(config(), [rows[4] | change])
        with self.assertRaises(ValueError):
            fit_round(config(), [dict(rows[1], elapsed_s=1.99)])

    def test_config_and_scope(self):
        for change in [dict(training_batches=["locked"]), dict(held_out_batches=[]),
                       dict(min_count=True), dict(horizon_s=2.99), dict(min_action_s=0),
                       dict(probe_s=-1), dict(synthetic=False)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_round(config(**change), records())
        snapshot = fit_round(config(), records())
        for p in ([1, 0], [.5, 0, 0, 0], [True, 0, 0, 0], [1.1, -.1, 0, 0]):
            with self.assertRaises(ValueError):
                plan(snapshot, belief=p)
        for budget in (-1, 6.01, float("inf")):
            with self.assertRaises(ValueError):
                plan(snapshot, seconds=budget)
        with self.assertRaises(ValueError):
            plan(snapshot, allowed=["advance", "unknown"])
        with self.assertRaises(TypeError):
            recommend(snapshot, MIXED, 4, allowed=SKILLS, before=1)
        for p in ([0, 0, 1, 0], [.5, .5 - 1e-12, 0, 1e-12]):
            self.assertEqual(plan(snapshot, belief=p)["first"], "help")

    def test_supported_actions_and_deadline(self):
        snapshot = fit_round(config(), records())
        self.assertEqual(plan(snapshot, seconds=1.99)["first"], "help")
        self.assertIsNone(plan(snapshot, seconds=2.99)["check"])
        self.assertEqual(plan(snapshot, seconds=3)["first"], "check")
        self.assertEqual(plan(snapshot, allowed=["check"])["first"], "help")
        self.assertEqual(plan(snapshot, allowed=["check", "regrasp"])["first"], "regrasp")
        rows = records()
        for row in rows[:4]:
            row["elapsed_s"] = 3
        slower = fit_round(config(), rows)
        self.assertEqual(plan(slower, seconds=3)["check"], 0)
        self.assertAlmostEqual(plan(slower, seconds=3)["direct"], .5)
        self.assertEqual(plan(slower, seconds=4)["first"], "check")

    def test_insufficient_support_never_fabricates_a_branch(self):
        rows = records()
        for group in (rows[:4], rows[:5], rows[:5] + [dict(rows[5], evidence=0)]):
            result = plan(fit_round(config(), group))
            self.assertIsNone(result["check"])
            self.assertIn(result["first"], SKILLS[:2])
        self.assertEqual(plan(fit_round(config(min_count=2), rows))["first"], "help")
        partial = fit_round(config(), rows[:2])
        self.assertEqual(plan(partial)["first"], "help")
        self.assertEqual(plan(partial, belief=[1, 0, 0, 0])["first"], "regrasp")
