"""Synthetic SDK packet and sidecar tests only."""
import ctypes
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.feedback_capture import capture_config, save_feedback
from client.robot_io import PlusStatus, RM75StateBuffer, RobotSnapshot, parse_raw_state
from tests.test_hardware import packet


def config():
    return dict(robot=dict(feedback_hz=100, feedback_history_capacity=2, force_coordinate=0,
                           record_plus_status=True), capture=dict(schema="rm75-feedback-1"))


def example():
    data = packet()
    data["plus_state_info"].update(sys_state=0, dof_state=[3, 9], dof_err=[0, 9])
    data["rm_plus_state"] = 2
    return data


class PlusStatusTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.buffer = RM75StateBuffer(2)

    def test_legacy_snapshot_and_packets_have_unknown_status(self):
        snap = RobotSnapshot(parse_raw_state(packet()), 1., 1)
        self.assertEqual(snap.plus_status, PlusStatus())
        self.buffer.callback(packet())
        self.assertIsNone(self.buffer.history()[0].plus_status.dof_error)

    def test_system_zero_and_error_zero_recorded_without_changing_state56(self):
        data = example()
        self.buffer.callback(data)
        snap, = self.buffer.history()
        data["plus_state_info"]["dof_state"][0] = -1
        self.assertEqual(snap.plus_status, PlusStatus(0, 3, 0, 2))
        with self.assertRaises(FrozenInstanceError):
            snap.plus_status.dof_state = 4
        np.testing.assert_array_equal(snap.raw_state, parse_raw_state(packet()))

    def test_sdk_wrappers_are_materialized_once_and_only_first_axis_retained(self):
        data = example()
        fields = data["plus_state_info"]
        fields.update(sys_state=ctypes.c_int(8), dof_state=(ctypes.c_int * 6)(1, 2, 3, 4, 5, 6),
                      dof_err=np.array([4294967295], dtype=np.uint32))
        wrapper = SimpleNamespace(to_dict=Mock(return_value=fields))
        data.update(plus_state_info=wrapper, rm_plus_state=ctypes.c_int(-1))
        self.buffer.callback(SimpleNamespace(**data))
        wrapper.to_dict.assert_called_once_with()
        self.assertEqual(self.buffer.history()[0].plus_status, PlusStatus(8, 1, 4294967295, -1))

    def test_bad_optional_values_are_unknown_and_bad_state56_still_latches(self):
        data = example()
        data["plus_state_info"].update(sys_state=np.nan, dof_state=[], dof_err=["0"])
        data["rm_plus_state"] = 1.25
        self.buffer.callback(data)
        self.assertEqual(self.buffer.history()[0].plus_status, PlusStatus())
        self.assertEqual(self.buffer.stats()["invalid_callback_count"], 0)
        del data["plus_state_info"]["current"]
        self.buffer.callback(data)
        with self.assertRaisesRegex(RuntimeError, "Invalid RM75 feedback"):
            self.buffer.get_state(0, 1.)

    def test_sidecar_matches_retained_feedback_and_marks_partial_samples(self):
        self.buffer.callback(example())
        self.buffer.callback(example())
        partial = packet()
        partial["plus_state_info"]["dof_state"] = [0]
        self.buffer.callback(partial)
        status = save_feedback(self.root, self.buffer, config())
        self.assertEqual(status["overwritten"], 1)
        self.assertEqual(status["plus_status"]["present_counts"],
                         dict(system=1, dof_state=2, dof_error=1, online_code=1))
        self.assertEqual(json.loads((self.root / "feedback_status.json").read_text()), status)
        with np.load(self.root / "feedback.npz", allow_pickle=False) as raw, \
                np.load(self.root / "plus_status.npz", allow_pickle=False) as codes:
            self.assertEqual(set(raw.files), {"received_at_s", "sequence", "state"})
            self.assertEqual(raw["state"].shape, (2, 56))
            np.testing.assert_array_equal(codes["sequence"], [2, 3])
            for key in ("sequence", "received_at_s"):
                np.testing.assert_array_equal(codes[key], raw[key])
            for name, expected in dict(system=[0., np.nan], dof_state=[3., 0.],
                                       dof_error=[0., np.nan], online_code=[2., np.nan]).items():
                self.assertEqual(codes[name].dtype, np.float64)
                self.assertEqual(codes[name+"_present"].dtype, np.bool_)
                np.testing.assert_array_equal(codes[name], expected)
                np.testing.assert_array_equal(codes[name+"_present"], np.isfinite(expected))

    def test_sidecar_absent_by_default(self):
        settings = config()
        del settings["robot"]["record_plus_status"]
        self.buffer.callback(example())
        status = save_feedback(self.root, self.buffer, settings)
        self.assertNotIn("plus_status", status)
        self.assertFalse((self.root / "plus_status.npz").exists())

    def test_empty_buffer_still_exports_empty_arrays(self):
        status = save_feedback(self.root, self.buffer, config())
        self.assertEqual(status["retained"], 0)
        with np.load(self.root / "plus_status.npz", allow_pickle=False) as data:
            self.assertTrue(all(arr.shape == (0,) for arr in data.values()))

    def test_invalid_flag_is_rejected_before_admission(self):
        settings = config()
        settings["robot"]["record_plus_status"] = "false"
        args = SimpleNamespace(capture_dir=self.root, episode_id="mock")
        with self.assertRaisesRegex(ValueError, "record_plus_status"):
            capture_config(settings, args)
        with self.assertRaisesRegex(ValueError, "record_plus_status"):
            save_feedback(self.root, self.buffer, settings)
        self.assertFalse(list(self.root.iterdir()))

    def test_existing_sidecar_is_never_overwritten_or_committed(self):
        old = self.root / "plus_status.npz"
        old.write_bytes(b"previous sidecar")
        with self.assertRaises(FileExistsError):
            save_feedback(self.root, self.buffer, config())
        self.assertEqual(old.read_bytes(), b"previous sidecar")
        self.assertFalse((self.root / "feedback_status.json").exists())


if __name__ == "__main__":
    unittest.main()
