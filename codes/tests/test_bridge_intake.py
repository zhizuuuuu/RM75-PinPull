"""只读准入核账回归。"""
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from pinexp.design import load_json
from pinexp.rl_bridge import intake, journal
from tests import test_bridge_commands as fixtures


class IntakeTests(unittest.TestCase):
    def test_exclude_teleoperation_and_unloaded(self):
        with TemporaryDirectory() as d:
            for kind in ("遥操作抓拔", "空载开合核对"):
                (Path(d)/"record.json").write_text(json.dumps({"kind": kind}), encoding="utf8")
                row = intake.inspect_trial(d)
                self.assertEqual(row["state"], "excluded")
                self.assertFalse(row["dispatch_verified"] or row["fit_verified"])

    def test_transition_intent_and_duplicate_are_not_dispatch(self):
        f = fixtures.CommandHistoryTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.read()
        status = json.loads((f.path/"feedback_status.json").read_text())
        f.write("feedback_status", dict(status, mode="run", task="test", synthetic=False))
        (f.bench/"checks").mkdir()
        for key, data in {
            "registration": dict(episode_id="example", target="test", batch="toy"),
            "field_context": dict(episode_id="example", target="test", reset_batch="toy",
                                  source="frozen_sft", training_eligible=False),
            "checks/planned_run": dict(task="test", rl_enabled=False),
            "transition": dict(ready=True)
        }.items():
            (f.bench/(key+".json")).write_text(json.dumps(data))
        (f.path/"bridge.jsonl").write_text('{"event":"intent"}\n')
        row = intake.inspect_trial(f.bench)
        self.assertTrue(row["transition_present"] and row["journal_present"])
        self.assertEqual(row["journal_events"], {"intent": 1})
        self.assertEqual(row["commands"]["joint_returns"], 2)
        self.assertFalse(row["handoff_verified"] or row["dispatch_verified"] or row["record_passed"])
        f.write("handoff", {"ready": True})
        self.assertFalse(intake.inspect_trial(f.bench)["handoff_verified"])
        summary = intake.summarize([f.bench, f.bench])
        self.assertEqual(summary["states"], {"duplicate": 2})
        self.assertEqual(summary["commands"]["joint_returns"], 0)

    def test_no_synthetic_fit(self):
        with self.assertRaises(ValueError):
            intake._fit_evidence({}, {"synthetic": True}, {})


class JournalInputTests(unittest.TestCase):
    """Use an existing archived journal only for the file inventory, never as field data."""

    def setUp(self):
        archive = Path(__file__).resolve().parents[1]/"work/sim/20261225-03-v3/run"
        source = archive/"initial-0-advance"
        self.row = journal.read(source/"bridge.jsonl")
        self.assertIs(self.row["synthetic"], True)
        self.expected = load_json(archive/"contact-0.json")["history"][0]["sources"][0]["files"]
        self.input = next(k for k in self.expected if k.endswith(".npz"))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.session = self.root/"raw"/source.name/"archive_run_1"
        self.session.mkdir(parents=True)
        self.source = source

    def test_existing_synthetic_journal_cannot_pass_field_audit(self):
        out = {"files": {}, "record_passed": False}
        with self.assertRaisesRegex(ValueError, "事务来源"):
            intake._bridge(out, {"bridge.jsonl": self.source/"bridge.jsonl"}, {}, {}, [], None,
                           root=self.source)
        self.assertFalse(out["record_passed"])
        self.assertEqual(out["files"], {})

    def test_both_journal_locations_match_fitted_file_set(self):
        for base in (self.root, self.session):
            with self.subTest(location=base):
                for filename in self.expected:
                    copyfile(self.source/filename, base/filename)
                out = {"files": {}, "gaps": [], "ambiguous": []}
                files = intake._sidecars(self.root, self.session, out)
                path = files["bridge.jsonl"]
                intake._record_input(self.root, path, journal.read(path), out["files"])
                self.assertEqual(out["files"], {str((base/k).relative_to(self.root)):v
                                                 for k, v in self.expected.items()})
                for filename in self.expected:
                    (base/filename).unlink()

    def test_changed_or_misdirected_input_stays_excluded(self):
        path = self.session/"bridge.jsonl"
        image = self.session/self.input
        copyfile(self.source/self.input, image)
        with self.assertRaises(ValueError):
            intake._record_input(self.root, path, self.row, {str(image.relative_to(self.root)):"old"})
        files = {}
        image.write_bytes(image.read_bytes()+b"changed")
        with self.assertRaises(ValueError):
            intake._record_input(self.root, path, self.row, files)
        image.unlink()
        with self.assertRaises(OSError):
            intake._record_input(self.root, path, self.row, files)
        copyfile(self.source/self.input, self.session.parent/self.input)
        self.row["decision"]["signals"]["hand"]["ref"] = "../" + self.row["decision"]["signals"]["hand"]["ref"]
        with self.assertRaises(ValueError):
            intake._record_input(self.root, path, self.row, files)
        self.assertEqual(files, {})
