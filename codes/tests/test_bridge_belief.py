"""No hardware, sensor labels or field thresholds. All fixtures are synthetic."""
from copy import deepcopy
import json
import unittest

from pinexp.rl_bridge.belief import fit_calibration, resolve


def _observation(perception, episode_id, score):
    return dict(episode_id=episode_id, synthetic=True, perception=perception,
                constraint=dict(confirmed=True, independent=True,
                                ref=episode_id+"/socket", at_s=3.95),
                grip=dict(score=score, ref=episode_id+"/binary", at_s=3.97), four_state=None)


def _rows(perception):
    result = []
    for split, n, positives in (("calibration", 8, (0, 4, 8)), ("validation", 10, (1, 5, 9))):
        for score, hits in zip((.2, .5, .8), positives):
            for i in range(n):
                episode = f"toy-{split}-{score}-{i}"
                result.append(dict(observation=_observation(perception, episode, score),
                                   closure_s=3.92, cutoff_s=4, batch="toy-"+split, split=split,
                                   independent=True, witness_ref=episode+"/label", relation=int(i < hits)))
    return result


def _settings(perception):
    return dict(synthetic=True, perception=perception, model_batches=["toy-score-fit"],
                max_age_s=.5, bins=3, min_count=8, max_brier=.15, max_gap=.02)


def synthetic_calibration(perception):
    return fit_calibration(_rows(perception), **_settings(perception))


class BeliefTests(unittest.TestCase):
    def setUp(self):
        self.perception = "toy-camera"
        self.obs = _observation(self.perception, "trial", .8)
        self.model = synthetic_calibration(self.perception)
        self.kwargs = dict(synthetic=True, perception=self.perception, episode_id="trial",
                           batch="toy-rl", closure_s=3.92, cutoff_s=4, max_age_s=.1)

    def decision(self, **overrides):
        return resolve(self.obs, self.model, **(self.kwargs | overrides))

    def test_independent_validation_and_json_replay(self):
        self.assertEqual(self.model["failures"], [])
        self.assertAlmostEqual(self.model["brier"], (.09 + .25 + .09) / 3)
        self.assertAlmostEqual(self.model["gap"], 0)
        self.model = json.loads(json.dumps(self.model))
        for score, probability in ((0, .1), (.5, .5), (1, .9)):
            self.obs["grip"]["score"] = score
            self.assertEqual(self.decision(), dict(belief=[1-probability, probability, 0., 0.],
                                                   calibrated_by=self.model["version"]))

    def test_four_state_is_never_clipped_or_projected(self):
        for released in ([1e-12, 0], [0, 1e-12], [.5, .5]):
            self.obs["four_state"] = [1-sum(released), 0, *released]
            saved = deepcopy(self.obs)
            with self.assertRaisesRegex(ValueError, "outside_constrained_support"):
                self.decision()
            self.assertEqual(saved, self.obs)
        self.obs["four_state"] = [1, 0, 0, 0]
        self.assertAlmostEqual(self.decision()["belief"][1], .9)
        self.obs["grip"] = None
        with self.assertRaises(ValueError):
            self.decision()

    def test_unconfirmed_stale_future_and_label_leakage(self):
        for key in ("confirmed", "independent"):
            for v in (False, None, 1, "unknown"):
                self.obs["constraint"][key] = v
                with self.assertRaises(ValueError):
                    self.decision()
            self.obs["constraint"][key] = True
        for key in ("constraint", "grip"):
            original = self.obs[key].copy()
            for at_s in (3.91, 4.00001, None, True, float("nan")):
                self.obs[key]["at_s"] = at_s
                with self.assertRaises(ValueError):
                    self.decision()
            self.obs[key] = original
        with self.assertRaises(ValueError):
            self.decision(max_age_s=.02)
        with self.assertRaises(ValueError):
            self.decision(max_age_s=10, cutoff_s=5)
        self.obs["grip"]["relation"] = 1
        with self.assertRaises(ValueError):
            self.decision()
        del self.obs["grip"]["relation"]
        self.obs["constraint"]["ref"] = self.obs["grip"]["ref"]
        with self.assertRaises(ValueError):
            self.decision()

    def test_wrong_source_version_batch_episode_and_changed_calibration(self):
        for change in (dict(synthetic=False), dict(perception="new"), dict(episode_id="other"),
                       dict(batch="toy-score-fit"), dict(batch="toy-validation"),
                       dict(batch="toy-calibration")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.decision(**change)
        self.obs["episode_id"] = self.model["episodes"][0]
        with self.assertRaises(ValueError):
            self.decision(episode_id=self.obs["episode_id"])
        self.obs["episode_id"] = "trial"
        self.model["table"][-1]["probability"] = .1
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.decision()
        self.model = None
        with self.assertRaises(ValueError):
            self.decision()

    def test_validation_failure_is_reported_and_cannot_be_used(self):
        params = _settings(self.perception)
        rows = _rows(self.perception)
        for change, failure in ((dict(min_count=9), "calibration_low_support"),
                                (dict(max_brier=.1), "validation_brier")):
            self.model = fit_calibration(rows, **(params | change))
            self.assertIn(failure, self.model["failures"])
            with self.assertRaises(ValueError):
                self.decision()
        rows[-1]["relation"] = 1
        self.model = fit_calibration(rows, **params)
        self.assertIn("validation_gap", self.model["failures"])
        with self.assertRaises(ValueError):
            self.decision()
        self.model = fit_calibration(rows[:-10], **params)
        self.assertIn("validation_low_support", self.model["failures"])
        self.assertIsNone(self.model["brier"])

    def test_calibration_rejects_unknown_labels_mixed_splits_and_sources(self):
        params = _settings(self.perception)
        for change in (dict(batch="toy-calibration"), dict(batch="toy-score-fit"),
                       dict(independent=False), dict(split="test"), dict(relation=2),
                       dict(relation=True), dict(relation=None), dict(witness_ref=None),
                       dict(cutoff_s=3.94)):
            rows = _rows(self.perception)
            rows[-1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_calibration(rows, **params)
        for change in (dict(synthetic=False), dict(perception="other"), dict(grip=None)):
            rows = _rows(self.perception)
            rows[-1]["observation"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_calibration(rows, **params)
        rows = _rows(self.perception)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            fit_calibration(rows + rows, **params)


if __name__ == "__main__":
    unittest.main()
