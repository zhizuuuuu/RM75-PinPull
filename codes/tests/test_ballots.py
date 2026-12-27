"""Synthetic fixtures for the independent two-reviewer E0 pilot."""
import base64
from collections import Counter
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp import ballots as b
from pinexp import evidence as e
from tests.test_evidence import fake_run, np, edit


@unittest.skipIf(np is None, "requires NumPy and Pillow")
class BallotTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.logs = self.tmp / "logs"
        self.src = self.tmp / "original"
        self.dst = self.tmp / "pair"
        for i in range(9):
            folder = fake_run(self.logs, f"run_{i}_run_fake", count=3, offset=i)
            for f in folder.glob("*_observation.npz"):
                with np.load(f) as d:
                    obj = dict(d)
                obj["prompt"] = next(iter(b.DIRECTIONS))
                np.savez_compressed(f, **obj)
        e.pack(self.logs, self.src)
        b.make(self.src, self.dst)
        self.meta = e._read(self.dst / "private/index.json")

    def answer(self, role, answer):
        file = self.tmp / f"{role}.csv"
        template = self.dst / "private/blind" / role / "ballot.csv"
        file.write_bytes(template.read_bytes())
        edit(file, lambda i, r: r.update(evidence=answer))
        return file

    def test_balance_and_privacy(self):
        from PIL import Image
        ballots = self.meta["ballots"]
        self.assertEqual(set(ballots), {"r01", "r02"})
        self.assertFalse(set(ballots["r01"]) & set(ballots["r02"]))
        orders = [list(mapping.values()) for mapping in ballots.values()]
        self.assertNotEqual(*orders)
        self.assertCountEqual(*orders)
        self.assertEqual(Counter(m for _, m in orders[0]), Counter(dict.fromkeys(e.MODES, 3)))
        for role, reviewer in b.REVIEWERS.items():
            html = (self.dst / f"E0-{role}.html").read_text()
            self.assertNotIn("run_fake", html)
            self.assertNotIn("sample_id", html)
            rows = json.loads(html.split("const rows=")[1].split(";")[0])
            self.assertEqual(len(rows), 9)
            for row in rows:
                self.assertEqual(set(row), {"item", "target", "direction", "image"})
                sid, mode = ballots[reviewer][row["item"]]
                self.assertNotIn(sid, html)
                image = Image.open(io.BytesIO(base64.b64decode(row["image"])))
                self.assertEqual(image.height, 224 if mode == "single" else 672)
                self.assertEqual(image.width, 672 if mode == "multi" else 224)
                source_name = next(k["run_id"] for k in self.meta["samples"] if k["sample_id"] == sid)
                final = 2 + int(source_name.split("_")[1]) + (0 if mode == "multi" else 20)
                self.assertEqual(image.getpixel((0, image.height-1))[0], final)

    def test_paired_scoring_no_evidence_is_different_from_blank(self):
        a, other = self.answer("r01", "2"), self.answer("r02", "4")
        edit(a, lambda i, r: r.update(evidence="") if i == 0 else None)
        out = self.tmp / "summary"
        result = b.collect(self.dst, out, a, other)
        self.assertEqual(result["individual"]["A"]["missing"], 1)
        self.assertEqual(result["individual"]["B"]["no_evidence"], 9)
        self.assertEqual(result["pairs"], 8)
        self.assertEqual(result["disagreement"], 1.)
        self.assertIsNone(result["decidable_disagreement"])
        self.assertEqual(e.score(out / "private")["blind"], result["by_mode"])
        self.assertEqual(e.score(self.src)["blind"]["multi"]["submitted"], 0)
        self.assertEqual(e.score(self.dst / "private")["blind"]["multi"]["submitted"], 0)
        with self.assertRaises(ValueError):
            b.collect(self.dst, out, a, other)

    def test_one_missing_reviewer(self):
        result = b.collect(self.dst, self.tmp / "one", a=self.answer("r01", "0"))
        self.assertEqual(result["individual"]["A"]["decidable_rate"], 1.)
        self.assertEqual(result["individual"]["B"]["missing"], 9)
        self.assertIsNone(result["disagreement"])

    def test_wrong_csv_and_old_design_rejected(self):
        a, out = self.answer("r01", "0"), self.tmp / "bad"
        with self.assertRaises(ValueError):
            b.collect(self.dst, out, b=a)
        for field, value in [("evidence", "5"), ("target", "unknown"), ("item", "old")]:
            a = self.answer("r01", "0")
            edit(a, lambda i, r: r.update({field: value}) if i == 0 else None)
            with self.assertRaises(ValueError):
                b.collect(self.dst, out, a)
            self.assertFalse(out.exists())
        with self.assertRaises(ValueError):
            b.collect(self.dst, out, self.src / "blind/r01/ballot.csv")

    def test_corrupted_source_and_overwrite_rejected(self):
        with self.assertRaises(ValueError):
            b.make(self.src, self.dst)
        meta = e._read(self.src / "index.json")
        for sample in meta["samples"]:
            sample["history"] = sample["history"][::-1]
        (self.src / "index.json").write_text(e._dump(meta))
        with self.assertRaises(ValueError):
            b.make(self.src, self.tmp / "bad_pack")
