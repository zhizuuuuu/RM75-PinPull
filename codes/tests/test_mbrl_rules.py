import ast
import inspect
import itertools
import unittest

from pinexp.mbrl import rules


def choose(p=0.5, **options):
    kwargs = dict(belief=[1 - p, p, 0, 0], remaining_s=4,
                  allowed=("advance", "regrasp", "check"), probe_s=1, min_action_s=2)
    return rules.fixed_rule(**(kwargs | options))


class FixedRuleTests(unittest.TestCase):
    def test_fixed_thresholds_and_tie_break(self):
        for p, first in [(0, "regrasp"), (.35, "regrasp"), (.351, "check"),
                         (.649, "check"), (.65, "advance"), (1, "advance")]:
            self.assertEqual(choose(p)["first"], first)
        self.assertEqual(choose(.4, low=.4)["first"], "regrasp")
        self.assertEqual(choose(.6, high=.6)["first"], "advance")
        self.assertEqual(choose(.5, low=.5, high=.5)["first"], "advance")

    def test_check_branches_only_read_visible_codes(self):
        for p, fallback in [(0.4, "regrasp"), (.5, "advance"), (.6, "advance")]:
            plan = choose(p)
            self.assertEqual(plan["first"], "check")
            self.assertEqual(plan["branches"], {"0": "regrasp", "1": "advance",
                                               "2": "help", "3": "help", "4": fallback})
            plan["branches"]["0"] = "advance"
            self.assertEqual(choose(p)["branches"]["0"], "regrasp")

    def test_time_boundaries(self):
        self.assertEqual(choose(remaining_s=1.999)["first"], "help")
        self.assertEqual(choose(remaining_s=2)["first"], "advance")
        self.assertEqual(choose(.4, remaining_s=2.999)["first"], "regrasp")
        self.assertEqual(choose(remaining_s=3)["first"], "check")
        self.assertEqual(choose(min_check_budget_s=4)["first"], "check")
        self.assertEqual(choose(min_check_budget_s=4.001)["first"], "advance")

    def test_all_skill_subsets(self):
        skills = ("advance", "regrasp", "check", "wait")
        for n in range(len(skills) + 1):
            for allowed in itertools.combinations(skills, n):
                for p in (.1, .5, .9):
                    for budget in (0, 2, 3):
                        plan = choose(p, allowed=allowed, remaining_s=budget)
                        first = plan["first"]
                        available = set(allowed) & {"advance", "regrasp"}
                        self.assertIn(first, available | {"check", "help"})
                        self.assertEqual(first == "help", budget < 2 or not available)
                        self.assertEqual(first == "check", len(available) == 2 and
                                         "check" in allowed and p == .5 and budget == 3)
                        if first == "check":
                            self.assertLessEqual(set(plan["branches"].values()), available | {"help"})
                        else:
                            self.assertEqual(plan["branches"], {})
                        self.assertEqual(plan, choose(p, allowed=sorted(allowed, reverse=True),
                                                      remaining_s=budget))

    def test_no_projection_of_free_states(self):
        for belief in ([.5, .49, .01, 0], [.5, .5 - 1e-10, 0, 1e-10], [0, 0, 1, 0]):
            plan = choose(belief=belief)
            self.assertEqual(plan, dict(first="help", branches={},
                                        reason="outside_constrained_support"))

    def test_invalid_inputs(self):
        for values in ([1, 0], [1, 0, 0, True], [1, 0, 0, float("nan")],
                       [-.1, 1.1, 0, 0], [0, 0, 0, 0], [.8, .3, 0, 0]):
            with self.assertRaises(ValueError):
                choose(belief=values)
        for key, values in {"remaining_s": (-1, False, float("inf")),
                            "probe_s": (0, "1", None), "min_action_s": (0, -1),
                            "min_check_budget_s": (-1, float("nan")),
                            "low": (-.01, .51, False), "high": (.49, 1.01),
                            "allowed": ("check", None, ["advance", "unknown"])}.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    choose(**{key: value})

    def test_no_fit_or_simulator_dependency(self):
        # Catch accidental reuse of the learned policy's direct or follow-up scores.
        tree = ast.parse(inspect.getsource(rules))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(alias.name == "math" for alias in node.names))
            if isinstance(node, ast.ImportFrom):
                self.assertEqual(node.module, "math")
        for key in ("model", "reward", "hidden_state", "evidence", "action_values"):
            with self.assertRaises(TypeError):
                choose(**{key: 1})
