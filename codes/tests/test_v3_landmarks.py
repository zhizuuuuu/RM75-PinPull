"""轻量模板基线的合成与归档契约回归。不接设备。"""
from copy import deepcopy
import json
from pathlib import Path
import unittest

import numpy as np

from pinexp.design import digest, load_json
from pinexp.v3 import landmarks as lm

SYN = Path(__file__).resolve().parents[1]/"work/offline/20261225-19-v3-transition/results/synthetic"
CONFIG = dict(synthetic=True, radius=4, min_ncc=.85, min_gap=.06)


def example(i):
    rng = np.random.default_rng(i+30)
    images = {}
    points = dict(centers={}, axes={})
    for j, cam in enumerate(lm.CAMERAS):
        rgb = rng.integers(15,45,(68,96,3),dtype=np.uint8)
        x, y = 20+2*i+j, 22+i+j
        ax, ay = x+18-j, y+9+j
        points["centers"][cam] = [x,y]
        points["axes"][cam] = [ax,ay]
        rgb[y-1:y+2,x-4:x+5] = 210
        rgb[y-4:y+5,x-1:x+2] = 210
        rgb[ay-3:ay+4,ax-3:ax+4] = 190
        rgb[ay-1:ay+2,ax-1:ax+2] = 12
        images[cam] = rgb
    episode = "sim-lm-"+str(i)
    record = dict(episode_id=episode, phase="preclose",stage="captured", feedback_seq=91,
                  cutoff_s=1., synthetic=True, signals={k:dict(last_index=8) for k in lm.CAMERAS},
                  limits=dict(max_frame_age_s=.05), sha256={"transition_input.npz":digest(episode)})
    candidate = dict(record=record, episode_id=episode, synthetic=True, cutoff_s=1., frames=images,
                     frame_times_s={k:.99 for k in lm.CAMERAS})
    labels = dict(**lm._identity(candidate), status="marked", target="pull_out_lu",
                  same_point_confirmed=True, reason=None, **points)
    return candidate, labels


def examples():
    return [("batch-"+str(i//2), "train" if i<4 else "dev", *example(i)) for i in range(6)]


class LandmarksTests(unittest.TestCase):
    def setUp(self):
        self.items = examples()
        self.report = lm._fit(self.items, **CONFIG)
        self.model = self.report["model"]

    def test_three_views_and_direction(self):
        self.assertEqual((self.report["training"],self.report["dev_predicted"]), (4,2))
        self.assertEqual(max(self.report["mean_error"].values()), 0)
        self.assertFalse(self.report["control_released"] or self.report["eligible_for_rl"])
        c, labels = example(7)
        pred = lm.predict(self.model, c)
        for field in lm.FIELDS:
            self.assertEqual(pred[field], labels[field])
        reverse = dict(labels, axes=labels["centers"], centers=labels["axes"])
        self.assertAlmostEqual(lm._errors(pred, reverse)["hand"]["angle_deg"],180.)

    def test_no_label_leakage(self):
        cand, labels = self.items[-1][2:]
        before = lm.predict(self.model, cand)
        labels["centers"]["hand"][0] += 7
        updated = lm._fit(self.items, **CONFIG)
        self.assertEqual(self.model, updated["model"])
        self.assertEqual(before, lm.predict(updated["model"],cand))
        self.assertGreater(updated["mean_error"]["center_px"],0.)

    def test_missing_abstained_wrong_identity_and_batch(self):
        with self.assertRaises(ValueError):
            lm._fit([], **CONFIG)
        for delta in ({"input_sha256":"wrong"}, {"axes":{}}, {"same_point_confirmed":False},
                      {"synthetic":False}, {"online":True}, {"target":"other"}):
            data = deepcopy(self.items)
            data[0][-1].update(delta)
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                lm._fit(data, **CONFIG)
        with self.assertRaisesRegex(ValueError,"批次"):
            lm._fit(self.items[:4]+[("batch-0",*self.items[4][1:])], **CONFIG)
        with self.assertRaisesRegex(ValueError,"重复"):
            lm._fit(self.items+[self.items[0]], **CONFIG)

    def test_reject_unsupported_frames(self):
        for case in ("future","missing","blank","duplicate","source","postclose"):
            c, _ = example(7)
            if case == "future":
                c["frame_times_s"]["hand"] = 1.01
            elif case == "missing":
                c["frames"].pop("right")
            elif case == "blank":
                c["frames"]["left"][:] = 0
            elif case == "duplicate":
                img = c["frames"]["hand"]
                img[46:55,69:78] = img[25:34,30:39]
            elif case == "source":
                c["synthetic"] = c["record"]["synthetic"] = False
            else:
                c["record"]["phase"] = "postclose"
            with self.subTest(case=case), self.assertRaises(ValueError):
                lm.predict(self.model,c)
        with self.assertRaises(ValueError):
            lm.predict(self.model, self.items[0][2])
        self.model["min_gap"] = 0
        with self.assertRaises(ValueError):
            lm.predict(self.model,example(8)[0])

    def test_rejections_count_in_denominator(self):
        self.items[4][2]["frames"]["right"][:] = 0
        output = lm._fit(self.items, **CONFIG)
        self.assertEqual((output["dev"],output["dev_predicted"],output["dev_rejected"]),(2,1,1))

    @unittest.skipUnless((SYN/"test_abstained.json").exists(),"第 19 项归档缺失")
    def test_archive19_annotation_and_missing_training(self):
        c = lm.load_candidate(next((SYN/"SIM_preclose").glob("*_run_*")), phase="preclose")
        labels = load_json(SYN/"test_abstained.json")
        self.assertFalse(lm._annotation(c, labels))
        with self.assertRaisesRegex(ValueError,"训练批次"):
            lm._fit([("b1","train",c,labels)], **CONFIG)
        marked = dict(labels, status="marked", same_point_confirmed=True, reason=None,
                      target="pull_out_lu", centers={k:[30,20] for k in lm.CAMERAS},
                      axes={k:[50,60] for k in lm.CAMERAS})
        self.assertTrue(lm._annotation(c, marked))
