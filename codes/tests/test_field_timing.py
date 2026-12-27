"""Timing and source provenance tests. All workspaces use temporary demo data."""
import csv
import io
import tempfile
import unittest

from pinexp.field.store import Ledger, DETAILS, csv_export
from tests.test_field import register, finish, revise


class TimingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        self.book = Ledger(temp.name, "demo")
        self.row = register(self.book)

    def test_export_measured_seconds_and_self_review(self):
        fields = dict(elapsed_s=125.25, contact_s=64, detached_s=121.5, hold_s=3.25,
                      failure_s=None, assistance_s=None, time_origin="=第一次请求", target_correct="yes",
                      grasped="yes", detached="yes", dropped="no", review_source="self_phone")
        finish(self.book, self.row, **fields)
        report = Ledger(self.folder, "demo").export()
        self.assertEqual(report["schema"], "pinexp-field-1")
        self.assertEqual(report["summary"]["attempts"], 1)
        self.assertEqual({k: report["records"][0][k] for k in fields}, fields)
        self.assertNotIn("independent", report["records"][0])
        text = csv_export(report["records"]).decode("utf-8-sig")
        row = next(csv.DictReader(io.StringIO(text)))
        self.assertEqual(row["contact_s"], "64")
        self.assertEqual(row["assistance_s"], "")
        self.assertEqual(row["review_source"], "self_phone")
        self.assertEqual(row["time_origin"], "'=第一次请求")
        self.assertEqual(tuple(row)[-len(DETAILS):], DETAILS)

    def test_unknown_not_reached_and_assistance(self):
        row = finish(self.book, self.row, outcome="unknown", elapsed_s=None, contact_s=None,
                     detached_s=None, hold_s=None, failure="stop", failure_s=60,
                     assistance="yes", assistance_s=60, target_correct="unknown",
                     grasped="", detached="unreached", dropped="unreached", review_source="live")
        report = self.book.export()
        self.assertEqual(report["summary"]["unknown"], 1)
        self.assertEqual(report["summary"]["assisted"], 1)
        self.assertIsNone(row["elapsed_s"])
        self.assertEqual([row[k] for k in ("target_correct", "grasped", "dropped")],
                         ["unknown", "", "unreached"])

    def test_first_contact_at_zero_is_distinct_from_unknown(self):
        row = finish(self.book, self.row, contact_s=0, detached_s=.1, hold_s=.2, elapsed_s=.3)
        self.assertEqual(row["contact_s"], 0)
        self.assertEqual(row["elapsed_s"], .3)
        self.assertNotIn("grasped", row)

    def test_old_snapshot_can_be_revised_without_rewriting_history(self):
        old = finish(self.book, self.row)
        self.assertNotIn("contact_s", old)
        self.book = Ledger(self.folder, "demo")
        amended = revise(self.book, old, contact_s=3, detached_s=6, hold_s=1.5,
                         time_origin="日志", review_source="self_logs")
        revised = revise(self.book, amended, notes="另核对来源")
        self.assertEqual(revised["hold_s"], 1.5)
        self.assertEqual(self.book.export()["revisions"][1], old)
        with self.assertRaises(ValueError):
            revise(self.book, revised, elapsed_s=7)
        cleared = revise(self.book, revised, hold_s=None, detached_s=None,
                         detached="unknown", review_source="", outcome="unknown")
        self.assertIsNone(cleared["hold_s"])
        self.assertEqual(cleared["contact_s"], 3)

    def test_reject_invalid_or_conflicting_details(self):
        for bad in [
                dict(contact_s=True), dict(grasped="maybe"), dict(dropped=None),
                dict(review_source="independent"), dict(time_origin="a"*241),
                dict(failure_s=0), dict(assistance_s=0), dict(contact_s=-1),
                dict(hold_s=float("nan")), dict(hold_s=float("inf")), dict(detached_s=""),
                dict(contact_s=7.6), dict(detached_s=6, contact_s=6.5),
                dict(detached_s=7, hold_s=.51), dict(detached="unreached", hold_s=1),
                dict(hold_s=0, detached="unknown"), dict(detached_s=1, detached="no"),
                dict(outcome="unused", notes="未执行", contact_s=0),
                dict(outcome="unused", notes="未执行", grasped="no")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                finish(self.book, self.row, **bad)
        self.assertEqual(self.book.export()["revisions"], [self.row])
