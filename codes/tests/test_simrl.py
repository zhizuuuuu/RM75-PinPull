import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp.simrl.__main__ import run
from pinexp.simrl.environment import (SCENARIOS, LONG, SHORT, Plan, cells,
                                     evaluate, rng, sample, truth)
from pinexp.simrl.experiment import replicate, summarize, tune
from pinexp.simrl.learning import QTable, candidates, train


class SimTests(unittest.TestCase):
    def test_budget_cost_and_check_is_not_free(self):
        s = SCENARIOS[0]
        d = Plan(0)
        check = Plan(2, (1, 0))
        self.assertAlmostEqual(truth(s, 1, d, SHORT), .94)
        self.assertLess(truth(s, .5, check, SHORT), truth(s, .5, check, LONG))
        costly = SCENARIOS[3]
        self.assertEqual(truth(s, .5, check, SHORT), truth(costly, .5, check, SHORT))
        self.assertGreater(truth(s, .5, check, LONG), truth(s, .5, d, LONG))

    def test_exact_reference_and_monte_carlo_agree(self):
        s = SCENARIOS[2]
        for plan in (Plan(1), Plan(2, (0, 1)), Plan(3, (1, 0)), Plan(2, (1, 1))):
            stream = rng(100, "independent")
            wins = sum(evaluate(s, sample(s, .7, stream), plan, SHORT)[0]
                       for _ in range(6000))
            self.assertAlmostEqual(wins / 6000, truth(s, .7, plan, SHORT), delta=.025)

    def test_no_information_controls(self):
        same = SCENARIOS[-1]
        for p in (.1, .6, .8):
            for s in (same, SCENARIOS[-2]):
                adaptive = max(truth(s, p, Plan(2, (i, j)), LONG)
                               for i in (0, 1) for j in (0, 1))
                locked = max(truth(s, p, Plan(2, (i, i)), LONG) for i in (0, 1))
                self.assertAlmostEqual(adaptive, locked)
            self.assertAlmostEqual(truth(same, p, Plan(1), LONG), .81)

    def test_td_bootstrap_uses_observations_and_cost(self):
        q = QTable()
        key = (.5, LONG)
        q.observe(key, 2, 0, 1, 1, .1)
        self.assertAlmostEqual(q.values[key][2], -.1)
        q.observe(key, 2, 0, 1, 1, .1)
        self.assertTrue(0 < q.values[key][2] < .9)
        self.assertEqual(q.choose(key), Plan(2, (1, 0)))
        self.assertEqual(q.choose((.5, SHORT)), q.choose(key))
        self.assertNotIn((.5, SHORT), q.values)

    def test_locks_and_transfer_isolation(self):
        sealed = SCENARIOS[1]
        for phase in ("train", "test", "dev"):
            self.assertFalse(set(cells(sealed, phase)) & set(cells(sealed, "transfer")))
        m, q, _ = train(sealed, 12, 40)
        self.assertTrue(m["synthetic"])
        self.assertTrue(all(row["key"][1] == LONG for row in q.export()))
        choices = candidates(m, q, (.5, SHORT))["plans"]
        self.assertEqual(choices["B"].branches[0], choices["B"].branches[1])
        with self.assertRaises(ValueError):
            tune([dict(split="transfer")])

    def test_no_test_leakage_or_mixed_results(self):
        a, frozen = replicate(31, 20, 3, 2)
        _, changed = replicate(31, 20, 3, 7)
        self.assertEqual(changed, frozen)
        self.assertTrue(all(r["synthetic"] for r in a))
        stats = summarize(a)
        self.assertEqual(stats["test"]["overall"]["A"]["n"], 110)
        self.assertEqual(stats["transfer"]["overall"]["A"]["n"], 10)
        for row in a:
            self.assertLessEqual(row["elapsed"], row["budget"])
            self.assertGreaterEqual(row["elapsed"], 2)

    def test_run_exports_deterministically_and_does_not_overwrite(self):
        with TemporaryDirectory() as root:
            a, b = Path(root)/"a", Path(root)/"b"
            for output in (a, b):
                run(output, seed=31, repeats=1, train=20, dev=10, test=10)
                sums = json.loads((output / "sha256.json").read_text())
                for file, value in sums.items():
                    self.assertEqual(hashlib.sha256((output/file).read_bytes()).hexdigest(), value)
                with gzip.open(output / "experience.csv.gz", "rt") as f:
                    self.assertEqual(len(f.readlines()), 55 * 4 * 20 + 1)
                self.assertIn("仅限仿真", (output/"report.html").read_text())
            self.assertEqual((a/"sha256.json").read_bytes(), (b/"sha256.json").read_bytes())
            with self.assertRaises(FileExistsError):
                run(a)
