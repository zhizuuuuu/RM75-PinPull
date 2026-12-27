from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp import evidence as ev
from pinexp import vision as v
from tests.test_evidence import fake_run, edit, np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None or np is None, "requires PyTorch, NumPy and Pillow")
class VisionTests(unittest.TestCase):

    def setUp(self):
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        logs = self.root / "logs"
        self.pack = self.root / "pack"
        fake_run(logs, "a_run_0")
        fake_run(logs, "b_run_1", offset=10)
        ev.pack(logs, self.pack)
        self.split = self.pack / "splits.csv"
        edit(self.split, lambda i, r: r.update(batch_id=f"b{i}", split="test" if i else "train"))
        self.labels = self.pack / "labels.csv"
        edit(self.labels, lambda i, r: r.update(source="independent", witness="test", relation=i%4))
        self.model = self.root / "multi.pt"

    def test_three_modes_train_and_score_only_test(self):
        models = [self.root / (m+".pt") for m in ev.MODES]
        for mode, path in zip(ev.MODES, models):
            info = v.train(self.pack, path, mode=mode, epochs=1)
            self.assertEqual(info["train_samples"], 4 if mode == "single" else 2)
            self.assertEqual(info["train_runs"], 1)
        out = self.root / "pred.csv"
        report = v.predict_test(self.pack, models, out)
        self.assertEqual(report["test_predictions"], dict(single=4, history=2, multi=2))
        metrics = ev.score(self.pack, predictions=out)["modes"]
        self.assertEqual(metrics["single"]["belief"]["scored"], 4)
        for value in metrics.values():
            self.assertEqual(value["matched_belief"]["scored"], 2)
            self.assertIsNotNone(value["belief"]["nll"])
            self.assertEqual(value["declarations"]["assessed"], 0)
        edit(self.split, lambda i, r: r.update(batch_id="new_"+str(i)))
        with self.assertRaisesRegex(ValueError, "archive or split"):
            v.predict_test(self.pack, models, self.root / "new.csv")

    def test_independent_head_and_time(self):
        v.train(self.pack, self.model, mode="multi", head="independent", epochs=1)
        model = v.load_model(self.model)
        # P(held)=.75, P(free)=.5, compared in the documented state order.
        logits = torch.log(torch.tensor([[3., 1.]]))
        probs = model.probabilities(logits)[0].tolist()
        np.testing.assert_allclose(probs, [.125, .375, .375, .125])
        target = torch.tensor([0,1,2,3])
        batch = logits.repeat(4, 1)
        self.assertAlmostEqual(model.loss(batch, target).item(),
                               float(-np.log(probs).mean()), places=6)
        data = v._Archive(self.pack, None)
        sid = data.subset("test", "multi")[0]
        frames = data.frames(sid, model)
        self.assertAlmostEqual(sum(v.predict(model, frames, at_s=13)["belief"]), 1.)
        self.assertEqual(v.predict(model, frames, at_s=13)["input_age_s"], 1)
        with self.assertRaisesRegex(ValueError, "future"):
            v.predict(model, frames, at_s=11)
        with self.assertRaisesRegex(ValueError, "ordered"):
            v.predict(model, frames[1:], at_s=13)
        frames[0]["view_at_s"]["hand"] = 99
        with self.assertRaisesRegex(ValueError, "newer"):
            v.predict(model, frames, at_s=13)

    def test_reject_same_source_and_reset_leakage(self):
        edit(self.labels, lambda i, r: r.update(source="same_source"))
        with self.assertRaisesRegex(ValueError, "no independent"):
            v.train(self.pack, self.model)
        edit(self.split, lambda i, r: r.update(batch_id="one"))
        with self.assertRaisesRegex(ValueError, "batch"):
            v.train(self.pack, self.model)
        self.assertFalse(self.model.exists())

    def test_mixed_run_history_and_changed_frame(self):
        idx = self.pack / "index.json"
        raw = idx.read_text()
        meta = ev._read(idx)
        meta["samples"][-1]["history"][0] = meta["samples"][0]["sample_id"]
        idx.write_text(ev._dump(meta))
        with self.assertRaisesRegex(ValueError, "mixed-run"):
            v.train(self.pack, self.model)
        idx.write_text(raw)
        first = self.pack / "frames" / (meta["samples"][0]["sample_id"]+".png")
        other = self.pack / "frames" / (meta["samples"][1]["sample_id"]+".png")
        first.write_bytes(other.read_bytes())
        with self.assertRaisesRegex(ValueError, "image"):
            v.train(self.pack, self.model)

    def test_test_labels_do_not_change_weights(self):
        v.train(self.pack, self.model, epochs=1)
        edit(self.labels, lambda i, r: r.update(relation=1) if i >= 4 else None)
        other = self.root / "other.pt"
        v.train(self.pack, other, epochs=1)
        before = v.load_model(self.model)
        after = v.load_model(other)
        for x, y in zip(before.parameters(), after.parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_manifest_import_respects_cutoff_split_and_holdout(self):
        from PIL import Image
        manifest = self.root / "samples.jsonl"
        data = []
        for i, split in enumerate(("train", "dev", "test")):
            for j in range(4):
                image = f"img{i}{j}.png"
                Image.new("RGB", (224, 224), color=(20*i+j, 0, 0)).save(self.root / image)
                data.append(dict(run_id=f"r{i}", batch_id=f"b{i}", split=split, index=j,
                                 target="ld", condition="masked_short" if i == 2 else "natural",
                                 views={k:image for k in ev.CAMERAS}, view_at_s={k:j for k in ev.CAMERAS},
                                 decision_at_s=j+.1))
        def save():
            import json
            manifest.write_text("".join(json.dumps(row)+"\n" for row in data))
        data[0]["condition"] = "masked_short"
        save()
        out = self.root / "imported"
        with self.assertRaisesRegex(ValueError, "reserved"):
            ev.import_frames(manifest, out)
        data[0]["condition"] = "natural"
        data[0]["view_at_s"]["left"] = 1
        save()
        with self.assertRaisesRegex(ValueError, "future"):
            ev.import_frames(manifest, out)
        data[0]["view_at_s"]["left"] = 0
        save()
        info = ev.import_frames(manifest, out)
        self.assertEqual(info["blind_anchors"], 2)
        self.assertEqual(info["samples"], 12)
        report = ev.score(out)
        self.assertEqual(report["scoring_scope"], "test")
        self.assertEqual(report["modes"]["single"]["belief"]["samples"], 4)
        edit(out/"predictions.csv", lambda i, r: r.update(declared=1) if i == 0 else None)
        with self.assertRaisesRegex(ValueError, "restricted"):
            ev.score(out)
        edit(out/"labels.csv", lambda i, r: r.update(source="independent", witness="test", relation=i%4))
        v.train(out, self.model, epochs=1)
        model = v.load_model(self.model)
        self.assertEqual(model.development_episodes, ["r0", "r1"])
        self.assertEqual(model.development_batches, ["b0", "b1"])
        self.assertEqual(len(model.model_id), 64)
        edit(out/"splits.csv", lambda i, r: r.update(split="dev") if i == 2 else None)
        with self.assertRaisesRegex(ValueError, "manifest"):
            v.train(out, self.root / "altered.pt")
