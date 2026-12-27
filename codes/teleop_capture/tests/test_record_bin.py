"""Only synthetic finalized sessions in an isolated, temporary capture tree."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record_bin import RecordBin


class BinTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "20261218-teleop" / "raw"
        self.raw.mkdir(parents=True)
        self.bin = RecordBin(self.raw)

    def create(self, name="20261218_123123_ffffffff", **overrides):
        folder = self.raw / name
        folder.mkdir()
        record = dict(format="teleop_raw_v1", source="independent_teleoperation",
                      trial_id=name, kind="遥操作抓拔", opened_at="2026-12-18T12:31:23.100+08:00",
                      status="saved", end_s=100.01, feedback={"receiver": {"joined": True}})
        record.update(overrides)
        (folder / "record.json").write_text(json.dumps(record),encoding="utf-8")
        return folder

    def test_cancelled_and_completed_sessions_roundtrip(self):
        for n,status in enumerate(["saved","preview_only","review_needed","incomplete"]):
            folder = self.create(f"20261218_12312{n}_eeeeeeee",status=status)
            removed = self.bin.discard(folder)
            self.assertFalse(folder.exists())
            restarted = RecordBin(self.raw)
            self.assertIsNone(restarted.previous())
            self.assertEqual(restarted.last_deleted(), removed)
            self.assertEqual(restarted.restore(removed),folder)
            self.assertEqual(restarted.previous(),folder)

    def test_latest_same_second_and_no_fallback_to_older(self):
        older = self.create()
        newer = self.create("20261218_123123_00000000",opened_at="2026-12-18T12:31:23.300+08:00")
        self.assertEqual(newer,self.bin.previous())
        self.bin.discard(newer)
        self.assertIsNone(RecordBin(self.raw).previous())
        self.assertTrue(older.is_dir())

    def test_in_progress_mismatched_and_unjoined_rejected(self):
        cases = [dict(status=x) for x in ("opening","preroll","recording","saving")]
        cases.extend([dict(end_s=None), dict(source="other"), dict(trial_id="other"),
                      dict(feedback={"receiver":{"joined":False}})])
        for n,fields in enumerate(cases):
            folder=self.create(f"20261218_12234{n}_abcdef01", **fields)
            with self.assertRaises(ValueError):
                self.bin.discard(folder)
            self.assertTrue(folder.is_dir())
        self.assertFalse(self.bin.trash.exists())

    def test_no_overwrite(self):
        folder=self.create()
        removed=self.bin.discard(folder)
        folder.mkdir()
        with self.assertRaises(FileExistsError):
            self.bin.restore(removed)
        self.assertTrue((removed/"record.json").exists())
        self.assertTrue(folder.is_dir())
        folder.rmdir()
        self.bin.restore(removed)
        removed.mkdir()
        with self.assertRaises(FileExistsError):
            self.bin.discard(folder)
        self.assertTrue((folder/"record.json").exists())

    def test_wrong_parent_or_duplicate(self):
        folder=self.create()
        outside=folder.rename(self.raw.parent / folder.name)
        with self.assertRaises(ValueError):
            self.bin.discard(outside)
        outside.rename(folder)
        removed=self.bin.discard(folder)
        with self.assertRaises(ValueError):
            self.bin.discard(folder)
        self.assertTrue(removed.exists())
