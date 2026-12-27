import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp import fusion

try:
    import torch
    import numpy as np
    from PIL import Image
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires torch, NumPy and Pillow")
class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/"demo"
        fusion.demo_pack(self.root)
        self.pack = self.root/"pack"
        self.mapping = self.root/"feedback.json"
        self.output = self.root/"train"

    def data(self, wrench="force"):
        return fusion.Dataset(self.pack, self.mapping, max_age_s=.1, wrench=wrench)

    def labels(self, change):
        path = self.pack/"labels.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows):
            change(i, row)
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    def test_complete_windows_and_test_only(self):
        d = self.data()
        result = fusion.train(d, self.output, epochs=1)
        self.assertEqual(result["normalization"]["n"], 12)
        self.assertEqual(result["class_counts"], [2, 2, 2, 2])
        self.assertEqual(result["normalization"]["mean"][0], 53.5)
        self.assertEqual(result["normalization"]["mean"][8], 66.5)
        self.assertTrue(result["synthetic"])
        scores = fusion.evaluate(d, self.output, self.root/"test")
        self.assertEqual(set(scores["modes"]), set(fusion.MODES))
        for mode in scores["modes"].values():
            self.assertEqual(mode["scored"], 8)
            self.assertEqual(mode["runs"], 2)
        with self.assertRaises(FileExistsError):
            fusion.train(d, self.output)
        with self.assertRaisesRegex(ValueError, "changed"):
            fusion.evaluate(self.data("zero_force"), self.output, self.root/"test2")
        (self.output/"M4.pt").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            fusion.evaluate(d, self.output, self.root/"test3")

    def test_test_labels_cannot_change_weights(self):
        before = fusion.train(self.data(), self.output, epochs=1)
        self.labels(lambda i, r: r.update(relation=1) if i >= 18 else None)
        after = fusion.train(self.data(), self.root/"second", epochs=1)
        self.assertEqual(before, after)

    def test_no_independent_training_labels(self):
        self.labels(lambda i, r: r.update(source="same_source"))
        with self.assertRaisesRegex(ValueError, "no independent"):
            fusion.train(self.data(), self.output)
        self.assertFalse(self.output.exists())

    def test_future_state_and_bad_mapping(self):
        path = self.root/"demo0/feedback.npz"
        with np.load(path) as source:
            data = dict(source)
        data["received_at_s"] += .02  # before decision but after labelled picture
        np.savez(path, **data)
        with self.assertRaisesRegex(ValueError, "future or stale state"):
            self.data()
        body = json.loads(self.mapping.read_text())
        body["sessions"]["demo0"] = "demo2"
        self.mapping.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError, "session"):
            self.data()

    def test_future_image_or_stale_state(self):
        fp = self.pack/"index.json"
        data = json.loads(fp.read_text())
        data["samples"][0]["view_at_s"]["left"] = 999.
        fp.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "future or stale image"):
            self.data()

    def test_contrast_subsets_and_causal_inputs(self):
        d = self.data()
        tr = d.archive.train_labels("multi")
        stats = d.stats(tr)
        with self.assertRaisesRegex(ValueError, "training frames"):
            d.stats(d.archive.subset("test", "multi"))
        for i, (cameras, state, steps) in enumerate(((1, False, 1), (1, False, 3),
                                                   (3, False, 3), (0, True, 3), (3, True, 3)), 1):
            model = fusion._build(f"M{i}", d.archive.history, stats)
            x, y = d.batch(model, [next(iter(tr))])
            if cameras:
                self.assertEqual(tuple(x.shape[:3]), (1, steps, cameras))
            else:
                self.assertIsNone(x)
            if state:
                self.assertEqual(tuple(y.shape), (1, steps, 14))
            else:
                self.assertIsNone(y)

    def test_reject_batch_and_split_tampering(self):
        path = self.pack/"splits.csv"
        path.write_text(path.read_text().replace("batch3", "batch0"))
        with self.assertRaisesRegex(ValueError, "batch"):
            self.data()

    def test_status_and_origin_required(self):
        path = self.root/"demo0/feedback_status.json"
        body = json.loads(path.read_text())
        body["synthetic"] = False
        path.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError, "mix synthetic"):
            self.data()
        body.update(synthetic=True, all_valid_callbacks_retained=False)
        path.write_text(json.dumps(body))
        with self.assertRaisesRegex(ValueError, "missing or unordered"):
            self.data()

    def test_optional_force_ablation_blinds_only_six_channels(self):
        d = self.data()
        cfg = fusion.train(d, self.output, epochs=1, no_force=True)
        self.assertEqual(cfg["training"]["M5"]["parameters"],
                         cfg["training"][fusion.NO_FORCE]["parameters"])
        self.assertIn(fusion.NO_FORCE, fusion.evaluate(d, self.output, self.root/"test")["modes"])
        model = fusion._build(fusion.NO_FORCE, d.archive.history, cfg["normalization"])
        ids = [next(iter(d.archive.train_labels("multi")))]
        image, state = d.batch(model, ids)
        with torch.no_grad():
            reference = model(image, state)
            state[..., 8:] += 1000
            self.assertTrue(torch.equal(reference, model(image, state)))
            state[..., :8] += 1000
            self.assertFalse(torch.equal(reference, model(image, state)))


@unittest.skipIf(torch is None, "requires torch, NumPy and Pillow")
class CaptureImportTests(unittest.TestCase):
    def setUp(self):
        from pinexp import capture_import
        self.convert = capture_import.convert
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw, self.out = self.root/"raw", self.root/"imported"
        self.groups = self.root/"groups.csv"
        self.groups.write_text("episode_id,batch_id,split,condition\n"
                               "p1,b1,train,natural\np2,b2,test,natural\np3,b3,exclude,natural\n")
        for i in range(1, 3):
            self.fake_recording(f"p{i}", i)

    def fake_recording(self, eid, n):
        folder = self.raw/eid/"predict"
        video = folder/"video"
        video.mkdir(parents=True)
        capture = dict(schema="rm75-feedback-1", mode="predict", task="pull_out_lu",
                       requested_observations=4, episode_id=eid)
        fusion._write(folder/"config.json", dict(capture=capture, policy=dict(checkpoint_step=135000),
                                                 robot=dict(feedback_hz=10)))
        fusion._write(folder/"server_metadata.json", dict(checkpoint_step=135000))
        fusion._write(folder/"logging_status.json", dict(dropped_events=0, writer_error=None,
                                                         writer_stopped=True))
        fusion._write(folder/"completion.json", dict(failure=None, cleanup_errors=[],
                                                     sdk_workers_stopped=True))
        (folder/"events.jsonl").write_text("")
        stamps = np.arange(4, dtype=float) + 11.
        state = np.tile((np.arange(56) + n * 100)[None, :], (4, 1)).astype(np.float32)
        state[:, 1] += np.arange(4)
        fusion._write(folder/"feedback_status.json", dict(**capture, synthetic=True, retained=4,
                    timestamps_increasing=True, all_valid_callbacks_retained=True, valid_callback_count=4,
                    invalid_callback_count=0, overwritten=0, error=None, force_coordinate=0,
                    columns_start_stop=dict(joint_position=[0,7], plus_position=[7,13], force=[13,19])))
        np.savez(folder/"feedback.npz", received_at_s=stamps, sequence=np.arange(1, 5), state=state)
        for cam in fusion.ev.CAMERAS:
            key = cam + "_camera"
            (video/f"{key}.mp4").write_bytes(b"stub")
            fusion._write(video/f"{key}_recording.json", dict(camera=key, recorded_frames=4,
                          dropped_frames=0, captured_frames=4, encoder_thread_stopped=True, error=None,
                          session_start_monotonic_s=10))
            (video/f"{key}_frames.csv").write_text(
                "capture_index,video_frame_index,monotonic_time_s,session_time_s\n" +
                "".join(f"{i},{i},{v+.02},{v-10+.02}\n" for i,v in enumerate(stamps)))
        for i, t in enumerate(stamps):
            views = {fusion.ev._key(c): np.full((224,224,3), i+n*10+k*50, dtype=np.uint8)
                     for k,c in enumerate(fusion.ev.CAMERAS)}
            views.update({"prompt": "Pull out the pin from the upper left.",
                          "observation.state": state[i]})
            np.savez(folder/f"{i:05d}_observation.npz", **views)
            np.savez(folder/f"{i:05d}_actions.npz", actions=np.zeros((50,13)))
            timing = dict(frame_sequences={fusion.ev._key(c):i+1 for c in fusion.ev.CAMERAS},
                          frame_age_s=.01, state_received_at_s=t, state_sequence=i+1,
                          state_image_skew_s=.02, image_skew_s=0.)
            fusion._write(folder/f"{i:05d}_prediction.json", dict(observation_timing=timing,
                          client_timing=dict(response_received_at_s=t+.55)))

    def convert_fixture(self):
        return self.convert(self.raw, self.groups, self.out, max_age_s=.1, wrench="force")

    def test_bridge_preserves_measured_cutoff_and_empty_labels(self):
        result = self.convert_fixture()
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["records"], 8)
        self.assertEqual(result["excluded"], ["p3"])
        self.assertEqual(result["windows"], dict(train=2, dev=0, test=2))
        frame = json.loads((self.out/"frames.jsonl").read_text().splitlines()[0])
        self.assertAlmostEqual(frame["decision_at_s"], 11.03)
        dataset = fusion.Dataset(self.out/"pack", self.out/"feedback.json", max_age_s=.1)
        with self.assertRaisesRegex(ValueError, "no independent"):
            fusion.train(dataset, self.root/"must-not-train")
        with self.assertRaisesRegex(ValueError, "new output"):
            self.convert_fixture()

    def test_bridge_rejects_tampering_and_does_not_publish(self):
        path = self.raw/"p1/predict/00000_prediction.json"
        row = json.loads(path.read_text())
        row["observation_timing"]["frame_age_s"] = .6
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "cutoff"):
            self.convert_fixture()
        self.assertFalse(self.out.exists())
        row["observation_timing"]["state_received_at_s"] = 777.
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "snapshot"):
            self.convert_fixture()
        self.assertFalse(self.out.exists())

    def test_bridge_checks_splits_and_masking(self):
        original = self.groups.read_text()
        self.groups.write_text(original.replace("b2", "b1"))
        with self.assertRaisesRegex(ValueError, "batch"):
            self.convert_fixture()
        self.groups.write_text(original.replace("natural", "masked_short"))
        with self.assertRaisesRegex(ValueError, "masked"):
            self.convert_fixture()
