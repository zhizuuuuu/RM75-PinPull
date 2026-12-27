"""示范初始化只读回归，不访问原始训练或保留验证视频。"""
import csv
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from pinexp.design import digest
from pinexp.v3 import history as h

_ARCHIVE = Path(__file__).resolve().parents[1] / "work/offline/20261225-18-v3-history"


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros(56)
        self.state[7] = 25
        self.rgb = np.zeros((90, 160, 3), np.uint8)
        self.model = dict(schema=h._SCHEMA, manifest_sha256=h._MANIFEST,
                          horizon_frames=24, fps=30, mean=[0.]*152,
                          fit_bounds=[[-10.]*7+[21.], [10.]*7+[203.]],
                          scale=[1.]*152, coef=[0.]*8+[.01]+[0.]*143, intercept=0.)
        self.model["version"] = digest(self.model)

    def test_crossings_and_missing_edges(self):
        self.assertEqual(h._spans([20, 21, 21, 20, 26, 19]), [(1, 3), (4, 5)])
        for bad in ([30, 1], [1, 22], [0, np.nan, 2], []):
            with self.assertRaises(ValueError):
                h._spans(bad)

    def test_partition_is_episode_level(self):
        self.assertEqual(h._partition(range(10), [17]), h._partition(range(9,-1,-1), [17]))
        self.assertEqual(list(h._partition(range(10), []).values()).count("dev"), 2)
        with self.assertRaises(ValueError):
            h._partition([1, 4], [4])
        with self.assertRaises(ValueError):
            h._partition([1, 1], [2])

    def test_current_image_and_state_only(self):
        row = h.predict(self.model, self.rgb, self.state)
        self.assertEqual(row["timing_score"], .5)
        self.assertEqual(row["close20_score"], .5)
        self.state[8:] = 123.
        self.assertEqual(h.predict(self.model, self.rgb, self.state), row)
        self.assertGreater(h.predict(self.model, self.rgb+255, self.state)["close20_score"], .5)
        self.state[7] = 20
        row = h.predict(self.model, self.rgb, self.state)
        self.assertFalse(row["in_scope"])
        self.assertIsNone(row["close20_score"])

    def test_outside_training_range_only_diagnostic(self):
        for channel, value in ((4, 20.), (7, 273.)):
            state = self.state.copy()
            state[channel] = value
            result = h.predict(self.model, self.rgb, state)
            self.assertTrue(result["in_scope"])
            self.assertFalse(result["inside_fit_range"])
            self.assertIsNotNone(result["close20_score"])
            self.assertIsNone(result["timing_score"])

    def test_invalid_and_corrupted_inputs(self):
        for s, rgb in [(self.state[:-1], self.rgb), (self.state, self.rgb[:, :, 0]),
                       (self.state, self.rgb.astype(float)), (self.state*np.nan, self.rgb)]:
            with self.assertRaises(ValueError):
                h.predict(self.model, rgb, s)
        self.model["coef"][0] = 7
        with self.assertRaises(ValueError):
            h.predict(self.model, self.rgb, self.state)

    def test_solver_and_ties(self):
        y = np.array([0, 0, 1, 1])
        x = np.array([[-2., 1.], [-1., 1.], [1., 1.], [2., 1.]])
        pred = h._score(h._fit(x, y), x)
        self.assertLess(pred[1], .5)
        self.assertGreater(pred[2], .5)
        self.assertEqual(h._metrics(y, np.zeros(4), y)["auc"], .5)

    @unittest.skipUnless((_ARCHIVE/"results/model.json").is_file(), "未带本次归档")
    def test_archived_evaluation_replay(self):
        model = h.load_model(_ARCHIVE/"results/model.json")
        rows, x, _ = h._load_inputs(_ARCHIVE/"inputs")
        dev = np.array([r["group"] == "dev" for r in rows])
        self.assertEqual(len({r["episode"] for r in rows}), 316)
        self.assertFalse(set(model["train_ids"]) & {int(r["episode"]) for r in rows if r["group"]=="dev"})
        with (_ARCHIVE/"results/dev.csv").open(encoding="utf-8-sig") as f:
            saved = [float(r["wrist_state"]) for r in csv.DictReader(f)]
        np.testing.assert_allclose(h._score(model, x[dev]), saved, rtol=0, atol=1e-12)
        # 验证全尺寸原始图和统一特征提取路径一致，不加载硬件。
        sample = next(i for i,r in enumerate(rows) if r["episode"]=="30" and r["frame"]=="216")
        frame = h._PREVIOUS/"frames/030/hand_0216.png"
        if frame.is_file():
            with Image.open(frame) as im:
                rgb = np.asarray(im.convert("RGB"))
            state = self.state.copy()
            state[:8] = x[sample,:8]
            score = h.predict(model, rgb, state)["close20_score"]
            self.assertAlmostEqual(score, h._score(model, x[sample]), places=10)
