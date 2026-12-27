import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp.rl_bridge import journal
from tests.test_bridge_runtime import rehearsal


class JournalTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        initial, _, _, child, test = rehearsal(self.root)
        self.test = test[0]
        self.policy = child["snapshot"]
        self.path = self.root/(self.test["episode_id"]+".jsonl")
        self.first = initial[0]

    def test_policy_and_raw_replay(self):
        self.assertEqual(journal.read(self.path, snapshot=self.policy), self.test)
        with self.assertRaisesRegex(ValueError, "policy"):
            journal.read(self.path)
        with self.path.with_suffix(".npz").open("ab") as f:
            f.write(b"extra")
        with self.assertRaisesRegex(ValueError, "checksum"):
            journal.read(self.path, snapshot=self.policy)

    def test_no_partial_or_changed_journal(self):
        events = self.path.read_text().splitlines()
        self.path.write_text("\n".join(events[:-1]))
        with self.assertRaisesRegex(ValueError, "truncated"):
            journal.read(self.path, snapshot=self.policy)
        item = json.loads(events[5])
        item["payload"]["actual"] = "regrasp"
        events[5] = json.dumps(item)
        self.path.write_text("\n".join(events))
        with self.assertRaisesRegex(ValueError, "payload"):
            journal.read(self.path, snapshot=self.policy)

    def test_review_does_not_change_online_record(self):
        r = self.first
        path = self.root/(r["episode_id"]+".jsonl")
        annotation = dict(episode_id=r["episode_id"], seal=r["trace"]["seal"],
                          provenance="synthetic_oracle", review=r["review"])
        self.assertEqual(journal.reviewed(path, annotation), r)
        self.assertIsNone(journal.read(path)["review"]["success"])
        for source in ("self_review", "ai_review", "operator_report"):
            with self.assertRaisesRegex(ValueError, "independent"):
                journal.reviewed(path, dict(annotation, provenance=source))
