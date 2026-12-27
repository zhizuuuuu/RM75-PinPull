"""Summary exports only use temporary demo ledgers."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from pinexp.field.store import Ledger
from pinexp.pilot_summary import export, main, missing
from tests.test_field import SETUP, finish, register, revise


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.book = Ledger(self.root, "demo")

    def test_no_creation_and_no_empty_or_invalid_export(self):
        absent = self.root / "absent"
        with self.assertRaises(FileNotFoundError):
            export(absent)
        self.assertFalse(absent.exists())
        absent.mkdir()
        with self.assertRaisesRegex(ValueError, "field.sqlite"):
            export(absent)
        self.assertEqual(list(absent.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "没有登记"):
            export(self.root)
        self.assertFalse((self.root / "results").exists())
        row = register(self.book)
        with self.book.connect(write=True) as db:
            db.execute("UPDATE snapshots SET episode=?", (row["episode_id"] + "-mismatch",))
        with self.assertRaisesRegex(ValueError, "编号"):
            export(self.root)
        self.assertFalse((self.root / "results").exists())

    def test_preserves_source_and_matches_ledger_export(self):
        first = register(self.book, operator="=1+2")
        second = finish(self.book, first, elapsed_s=92, time_origin="第一条请求", contact_s=84,
                        detached_s=89, hold_s=3, dropped="no", review_source="self_phone")
        revise(self.book, second, operator="=1+2", elapsed_s=92, assistance="yes", assistance_s=91)
        register(self.book)
        source = hashlib.sha256(self.book.path.read_bytes()).hexdigest()
        target = self.root / "results" / "run"
        with patch("pinexp.pilot_summary.sqlite3.connect", wraps=sqlite3.connect) as connect:
            out = export(self.root, target)
            self.assertTrue(connect.call_args.args[0].endswith("?mode=ro"))
            self.assertTrue(connect.call_args.kwargs["uri"])
        self.assertEqual(target, out)
        self.assertEqual(source, hashlib.sha256(self.book.path.read_bytes()).hexdigest())
        self.assertEqual(set(p.name for p in out.iterdir()),
                         {"summary.html", "records.csv", "records.json", "revisions.csv"})
        report = json.loads((out / "records.json").read_text())
        self.assertEqual(report, self.book.export())
        self.assertEqual(report["summary"]["unassisted_pass"], 0)
        self.assertEqual(report["summary"]["open"], 1)
        self.assertEqual(len(read_csv(out / "records.csv")), 2)
        past = read_csv(out / "revisions.csv")
        self.assertEqual(len(past), 4)
        self.assertEqual(past[0]["operator"], "'=1+2")
        self.assertEqual(past[2]["elapsed_s"], "92")
        html = (out / "summary.html").read_text()
        self.assertIn("模拟演练", html)
        self.assertIn("待补结果", html)
        self.assertIn("本人复看录像属于自评", html)
        self.assertIn("本人复看固定机位手机录像", html)

    def test_no_phone_needed_for_wrist_or_logs(self):
        for source in ("self_wrist", "self_logs"):
            row = finish(self.book, register(self.book), review_source=source, phone="", dropped="no",
                         detached="yes", hold_s=1, time_origin="首条请求")
            self.assertEqual(missing(row), [])
        html = (export(self.root) / "summary.html").read_text()
        self.assertIn("本人复看腕部相机录像", html)
        self.assertIn("本人复看三路录像或日志", html)
        self.assertNotIn("手机", html)
        self.assertEqual(missing(dict(row, review_source="self_phone")), ["手机片段"])

    def test_rejects_overwrite_mode_conflict_and_escape(self):
        register(self.book)
        folder = export(self.root)
        original = (folder / "records.json").read_text()
        with self.assertRaises(FileExistsError):
            export(self.root, folder)
        self.assertEqual((folder / "records.json").read_text(), original)
        with self.assertRaises(ValueError):
            export(self.root, self.root / "raw" / "result")
        self.assertFalse((self.root / "raw").exists())
        (self.root / "results" / "linked").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            export(self.root, self.root / "results" / "linked")
        with self.book.connect(write=True) as db:
            db.execute("UPDATE meta SET mode='bench'")
        with self.assertRaises(ValueError):
            export(self.root)

    def test_groups_and_revisions_separate_conditions_and_clock_origins(self):
        for setup in ({}, {"site":"S2"}, {"criterion":"<script>doNotRun()</script>"},
                      {"batch":"B2"}, {"initial":"held"}, {"skill":"regrasp"}, {"target":"pull_out_ru"}):
            finish(self.book, register(self.book, **setup), elapsed_s=71, time_origin="第一条请求")
        for t, origin in [(101, "第一条请求"), (150, "开拍时刻"), (190, "")]:
            finish(self.book, register(self.book), elapsed_s=t, time_origin=origin)
        r = finish(self.book, register(self.book), elapsed_s=120, time_origin="第一条请求")
        revise(self.book, r, **{**SETUP, "site":"S3"}, elapsed_s=120)
        html = (export(self.root) / "summary.html").read_text()
        self.assertEqual(html.count("<article>"), 8)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("2 / 2 次有耗时。最短 71 秒，中位 86 秒，最长 101 秒", html)
        self.assertIn("开拍时刻 起算，1 / 1 次有耗时。最短 150 秒", html)
        self.assertIn("未写计时起点的 1 次单列", html)

    def test_suggestions_use_latest_attempts_only(self):
        for data in [dict(outcome="unused", failure="slip", notes="演练未执行"),
                     dict(outcome="unknown", failure="empty", assistance="unknown", dropped="unknown",
                          phone="", log_ref="", elapsed_s=None),
                     dict(outcome="fail", failure="drop", dropped="yes", assistance="yes"),
                     dict(outcome="fail", failure="empty", dropped="no")]:
            finish(self.book, register(self.book), **data)
        with patch("sys.stdout", new=io.StringIO()) as stream:
            main(["--root", str(self.root)])
        folder = Path(stream.getvalue().splitlines()[0])
        doc = (folder / "summary.html").read_text()
        self.assertIn("未夹住 2 次", doc)
        self.assertIn("掉落 1 次", doc)
        self.assertNotIn("滑脱 1 次", doc)
        self.assertIn("区分", doc)
        self.assertIn("日志目录、核验依据", doc)
        self.assertNotIn("手机片段", doc)
        tally = json.loads((folder / "records.json").read_text())["summary"]
        self.assertEqual((tally["attempts"], tally["unknown"], tally["assisted"], tally["unused"]),
                         (3, 1, 1, 1))
