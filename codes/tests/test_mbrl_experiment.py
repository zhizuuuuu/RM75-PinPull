"""Read-only round replay and paired synthetic experiment checks."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from pinexp.mbrl.__main__ import main, simulate
from pinexp.mbrl.rounds import after_check, fit_round, verify
from pinexp.mbrl.simulate import METHODS, SKILLS, allocation, experiment
from tests.test_mbrl_rounds import config, records, plan


class RoundLoopTests(unittest.TestCase):
    def test_snapshots_and_slot_boundary(self):
        cfg = config()
        m = fit_round(cfg, records())
        cfg["versions"]["base"] = "changed"
        verify(m)
        result = plan(m, 3)
        for e, action in ((0, "regrasp"), (1, "advance"), (4, "help"),
                          (None, "help"), (False, "help"), (3, "help")):
            self.assertEqual(after_check(result, e, 1, allowed=SKILLS, terminal=False), action)
        self.assertEqual(after_check(result, 1, 1, allowed=["regrasp"], terminal=False), "help")
        self.assertEqual(after_check(result, None, .6, allowed=[], terminal=True), "stop")
        for elapsed in (.5, 1.000000005, 1.5):
            self.assertEqual(after_check(result, 1, elapsed, allowed=SKILLS, terminal=False), "help")
        with self.assertRaises(ValueError):
            after_check(plan(m, 2), 1, 1, allowed=SKILLS, terminal=False)

    def test_known_mixture_and_uniform_fallback(self):
        for u, candidate, chance in ((.09, "advance", .1), (.39, "regrasp", .8),
                                     (.99, "check", .1)):
            a, p = allocation("regrasp", .3, u)
            self.assertEqual(a, candidate)
            self.assertAlmostEqual(p, chance)
        self.assertEqual(allocation("help", .3, .4), ("regrasp", 1/3))
        with self.assertRaises(ValueError):
            allocation("wait", .3, .5)

    def test_feedback_is_used_only_after_the_initial_round(self):
        logs, models = [], []
        summary, cells = experiment(repeats=1, updates=2, dev=4, test=5, count=6,
                                    write_data=logs.append, write_model=models.append)
        self.assertTrue(summary["synthetic"])
        self.assertEqual(summary["train_per_seed"], 45 * 6 * 3)
        self.assertEqual(len(set(x["fit"]["episode_id"] for x in logs)), 45 * 6 * 5)
        self.assertEqual(len(models), 5 * 5)
        versions = {x["snapshot"]["version"] for x in models}
        for x in logs:
            r = x["fit"]
            self.assertEqual(r["split"], "train")
            self.assertNotEqual((x["profile"], x["budget"]), ("noisy", 4))
            self.assertTrue(r["synthetic"])
            if r["round"]:
                self.assertIn(r["collector"], versions)
            if x["track"] == "learned" and x["proposal"] != "help":
                self.assertAlmostEqual(r["propensity"], .8 if x["proposal"] == r["action"] else .1)
            else:
                self.assertAlmostEqual(r["propensity"], 1/3)
            if r["action"] == "check":
                self.assertNotIn("success", r)
                self.assertIn(x["follow"], SKILLS[:2])
                self.assertFalse(r["done"])
            else:
                self.assertEqual(x["reward"], int(r["success"]))
        self.assertTrue(any(r["proposal"] in SKILLS for r in logs))
        for row in cells:
            self.assertNotEqual((row["profile"], row["budget"]), ("noisy", 4))
            if row["split"] == "test":
                self.assertEqual(row["round"], 2)
        for method in METHODS:
            self.assertEqual(summary["test"][method]["n"], 45 * 5)
        m0 = summary["curves"][0]["metrics"]
        self.assertEqual(m0["learned"], m0["frozen"])
        self.assertEqual(m0["uniform"], m0["frozen"])

    def test_uniform_limit_and_eval_counts_do_not_change_training(self):
        a, b = [], []
        opts = dict(repeats=1, updates=1, count=4, epsilon=1.)
        x, _ = experiment(**opts, dev=5, test=3, write_model=a.append)
        experiment(**opts, dev=7, test=1, write_model=b.append)
        self.assertEqual(a, b)
        self.assertEqual(x["test"]["learned"], x["test"]["uniform"])
        self.assertEqual(x["training_resources"]["learned"], x["training_resources"]["uniform"])
        self.assertFalse(x["test"]["frozen"]["changed_first"])

    def test_offline_cli_replays_saved_round_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            out = root / "run"
            opts = dict(repeats=1, updates=1, dev=3, test=2, count=3)
            simulate(out, **opts)
            with self.assertRaises(FileExistsError):
                simulate(out, **opts)
            for file, digest in json.loads((out / "sha256.json").read_text()).items():
                self.assertEqual(sha256((out / file).read_bytes()).hexdigest(), digest)
            with gzip.open(out / "snapshots.jsonl.gz", "rt") as f:
                checkpoints = [json.loads(x)["snapshot"] for x in f][:2]
            with gzip.open(out / "experience.jsonl.gz", "rt") as f:
                samples = [json.loads(x) for x in f]
            cfg = root / "config.json"
            cfg.write_text(json.dumps(checkpoints[0]["config"]))
            for i, snapshot in enumerate(checkpoints):
                data = root / f"rows-{i}.json"
                rows = [r["fit"] for r in samples if r["profile"] == "normal"
                        and r["track"] in ("shared", "learned") and r["fit"]["round"] <= i]
                data.write_text(json.dumps(rows))
                dest = root / f"s{i}"
                main(["fit", "--config", str(cfg), "--rows", str(data), "--out", str(dest)]
                     + (["--previous", str(root / "s0")] if i else []))
                self.assertEqual(json.loads(dest.read_text()), snapshot)
            main(["plan", "--snapshot", str(dest), "--belief", ".5", ".5", "0", "0",
                  "--remaining-s", "6", "--allowed", *SKILLS, "--out", str(root / "advice")])
            answer = json.loads((root / "advice").read_text())
            self.assertTrue(answer["synthetic"])
            self.assertEqual(answer["robot_commands_sent"], 0)
            self.assertEqual(answer["fixed_rule"]["first"], "check")
            self.assertEqual(answer["plan"]["version"], checkpoints[1]["version"])
