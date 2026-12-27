import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp import evidence as e

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None


def fake_run(logs, name, count=4, offset=0):
    d = logs / name
    (d / "video").mkdir(parents=True)
    (d / "logging_status.json").write_text(json.dumps(
        dict(writer_stopped=True, dropped_events=0, writer_error=None)))
    for c in e.CAMERAS:
        (d / "video" / f"{c}_camera_frames.csv").write_text(
            "capture_index,monotonic_time_s\n" + "".join(f"{i},{i + 10}\n" for i in range(count)))
    events = []
    for i in range(count):
        events.append(dict(event="prediction_feedback", observation_sequence=i, monotonic_s=i+10.3))
        events.extend([dict(event="model_action")] * 40)
        events.append(dict(event="chunk_complete", index=i, executed_steps=40, stop_between_chunks=True))
        timing = dict(frame_sequences={e._key(c): i+1 for c in e.CAMERAS},
                      state_received_at_s=i+10, state_sequence=i, image_skew_s=0,
                      state_image_skew_s=0)
        (d / f"{i:05d}_prediction.json").write_text(json.dumps(dict(
            observation_timing=timing, client_timing=dict(response_received_at_s=i+10.1))))
        data = {e._key(c): np.full((224, 224, 3), i + j*20 + offset, np.uint8)
                for j, c in enumerate(e.CAMERAS)}
        np.savez_compressed(d / f"{i:05d}_observation.npz", prompt="Test", **data)
    (d / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
    return d


def edit(path, fn):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        for i, r in enumerate(rows):
            fn(i, r)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@unittest.skipIf(np is None, "requires Pillow and NumPy")
class EvidenceTests(unittest.TestCase):

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "pack"
        self.logs = Path(tmp.name) / "logs"
        self.run_dir = fake_run(self.logs, "a_run_0")

    def test_causality_blindness_and_missing(self):
        fake_run(self.logs, "b_run_1", count=1)
        info = e.pack(self.logs, self.out)
        self.assertEqual((info["samples"], info["comparable_prefixes"]), (5, 2))
        self.assertEqual((info["blind_anchors"], info["reviewers"]), (1, 6))
        index = e._read(self.out / "index.json")
        s = index["samples"]
        self.assertEqual(s[2]["history"], [x["sample_id"] for x in s[:3]])
        self.assertEqual(len(s[4]["history"]), 1)
        self.assertEqual(e.score(self.out)["modes"]["multi"]["belief"]["scored"], 0)
        for name, mapping in index["ballots"].items():
            self.assertEqual(len(mapping), 1)
            item, (sid, mode) = next(iter(mapping.items()))
            folder = self.out / "blind" / name
            with Image.open(folder / f"{item}.png") as img:
                self.assertEqual(img.height, 224 if mode == "single" else 672)
                observed = next(x["index"] for x in s if x["sample_id"] == sid)
                self.assertEqual(img.getpixel((0, img.height-1))[0], observed+(0 if mode == "multi" else 20))
            edit(folder / "ballot.csv", lambda i, r: r.update(evidence=4 if int(name[1:]) > 3 else 2))
        report = e.score(self.out)
        for counts in report["blind"].values():
            self.assertEqual(counts["decidable_rate"], .5)
            self.assertEqual(counts["disagreement"], 1)
            self.assertIsNone(counts["decidable_disagreement"])
        with self.assertRaises(ValueError):
            e.pack(self.logs, self.out)

    def test_future_or_missing_camera_timestamp_rejected(self):
        f = self.run_dir / "video" / "left_camera_frames.csv"
        f.write_text(f.read_text().replace("0,10", "0,11"))
        with self.assertRaises(ValueError):
            e.pack(self.logs, self.out)
        self.assertFalse(self.out.exists())
        f.write_text("capture_index,monotonic_time_s\n")
        with self.assertRaises(ValueError):
            e.pack(self.logs, self.out)

    def test_only_verified_rows_score(self):
        e.pack(self.logs, self.out)
        def label(i, row):
            row.update(source="same_source" if i == 0 else "independent",
                       witness="physical", relation=2, success=int(i >= 2),
                       occlusion="partial", achieved_at_s="11.9" if i >= 2 else "")
        edit(self.out / "labels.csv", label)
        def predict(i, row):
            if row["mode"] == "single":
                row.update(p0=.5, p1=0, p2=.5, p3=0, declared=int(i != 2),
                           issued_at_s=13.25 if i == 5 else "")
        edit(self.out / "predictions.csv", predict)
        score = e.score(self.out)["modes"]["single"]
        self.assertEqual(score["belief"]["scored"], 3)
        self.assertEqual(score["belief"]["brier"], .5)
        self.assertAlmostEqual(score["belief"]["nll"], .69314718056)
        self.assertEqual(score["belief"]["ece"], .5)
        self.assertEqual(score["belief"]["confusion_true_by_predicted"][2][0], 3)
        self.assertEqual(score["matched_belief"]["scored"], 0)
        d = score["declarations"]
        self.assertEqual((d["incorrect_share"], d["missed_share"]), (.5, .5))
        self.assertAlmostEqual(d["mean_first_detection_delay_s"], 1.35)
        edit(self.out / "labels.csv", lambda i, r: r.update(witness=""))
        with self.assertRaises(ValueError):
            e.score(self.out)

    def test_zero_probability_and_invalid_predictions(self):
        row = dict(run="e", relation=1, p=[1, 0, 0, 0])
        self.assertEqual(e._belief([row])["zero_true_probability"], 1)
        self.assertIsNone(e._belief([row])["nll"])
        e.pack(self.logs, self.out)
        edit(self.out / "predictions.csv", lambda i, r: r.update(p0="NaN", p1=0, p2=0, p3=1))
        with self.assertRaises(ValueError):
            e.score(self.out)
