from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from pinexp.rl_bridge.capture import CAMERAS, freeze


def packets(port):
    frames = {}
    for i, c in enumerate(CAMERAS):
        frames[f"observation.images.{c}_camera"] = [
            SimpleNamespace(sequence=1, captured_at_s=.30+i*.01,
                            rgb=np.full((2, 3, 3), i, dtype=np.uint8))]
    states = []
    for row in port.opening["proof"]["events"]:
        if "seq" in row:
            x = np.zeros(56)
            x[7], x[13], x[32] = row["opening"], 1, row["speed"]
            states.append(SimpleNamespace(raw_state=x, sequence=row["seq"],
                                          received_at_s=row["time_s"]))
    return frames, states


def capture(port, folder, data=None):
    return freeze(folder/(port.episode+".npz"), *(data or packets(port)),
                  episode_id=port.episode, synthetic=True, cutoff_s=.32,
                  max_gap_s=.05, max_image_skew_s=.05, max_state_image_skew_s=.05)


class FreezeTests(unittest.TestCase):
    def setUp(self):
        from tests.test_bridge_runtime import ToyPort
        self.port = ToyPort("sim")
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_exact_inputs_roundtrip(self):
        data = packets(self.port)
        arrays, signals = capture(self.port, self.root, data)
        data[1][0].raw_state[7] = 200
        with np.load(self.root/"sim.npz", allow_pickle=False) as archive:
            for k in arrays:
                self.assertFalse(arrays[k].flags.writeable)
                np.testing.assert_array_equal(archive[k], arrays[k])
        self.assertEqual(arrays["state56"][0,7], 1)
        self.assertEqual(signals["gripper"]["last_index"], 17)
        with self.assertRaises(FileExistsError):
            capture(self.port, self.root)

    def test_bad_inputs_not_substituted(self):
        for issue in ("future", "gap", "skew", "force"):
            frames, states = packets(self.port)
            if issue == "future":
                states[-1].received_at_s = .321
            if issue == "gap":
                states.pop(3)
            if issue == "skew":
                frames["observation.images.hand_camera"][0].captured_at_s = .1
            if issue == "force":
                states[1].raw_state[13] = 0
            with self.subTest(issue=issue), self.assertRaises(ValueError):
                capture(self.port, self.root, (frames, states))
