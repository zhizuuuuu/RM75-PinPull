"""Independent checks for the offline audit. No device or network access."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scripts import audit_capture as ac


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clip = self.root / "phone.mp4"
        self.clip.touch()

    def test_missing_config_and_malformed_log_leave_review(self):
        self.assertEqual(ac.audit(self.root)["status"], "review")
        (self.root / "config.json").write_text('{"policy":{"checkpoint_step":135000}}')
        for name, content in (("events.jsonl", "{}"), ("server_metadata.json", "[]"),
                              ("completion.json", "{}"), ("logging_status.json", "{}")):
            (self.root / name).write_text(content)
        check = ac.audit(self.root)
        self.assertEqual(check["status"], "review")
        self.assertIsNone(check["physical_result"])
        self.assertIsNone(check["verified_server_step"])
        for message in ("events:", "server:", "incomplete event log", "incomplete shutdown"):
            self.assertIn(message, str(check["errors"]))

    def test_phone_pts_both_ffprobe_versions(self):
        for key in ("pts_time", "pkt_pts_time"):
            reply = json.dumps({"frames": [{key: str(t)} for t in (.2, .3, .5)]})
            with patch.object(ac.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0, reply, "")) as run:
                self.assertEqual(ac.phone_pts(self.clip), [.2, .3, .5])
                run.assert_called_once()

    def test_ambiguous_phone_timings_are_rejected(self):
        for frames in ([], [{"pts_time": "1"}], [{"pts_time": "1"}, {"pkt_dts_time": "2"}],
                       [{"pts_time": "1"}, {"pts_time": "1"}],
                       [{"pts_time": "2"}, {"pts_time": "1"}]):
            reply = json.dumps({"frames": frames})
            with patch.object(ac.subprocess, "run",
                              return_value=subprocess.CompletedProcess([], 0, reply, "")):
                with self.assertRaises(ValueError):
                    ac.phone_pts(self.clip)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_phone_hevc_with_audio_variable_rate_nonzero_start(self):
        encoders = subprocess.check_output(["ffmpeg", "-v", "error", "-encoders"], text=True)
        if "libx265" not in encoders:
            self.skipTest("requires HEVC encoder")
        # Shift start by 200ms and omit the 600ms frame while audio starts at zero.
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
                        "color=c=0x333333:s=96x64:r=10:d=1", "-f", "lavfi", "-i",
                        "anullsrc=r=8000:cl=mono", "-vf", "setpts='PTS+2+gte(N,4)'",
                        "-vsync", "vfr", "-c:v", "libx265", "-x265-params",
                        "pools=none:frame-threads=1:log-level=error", "-c:a", "aac",
                        "-t", "1.4", "-threads", "1", str(self.clip)], check=True, timeout=25)
        self.assertEqual(ac.phone_pts(self.clip), [.2, .3, .4, .5, .7, .8, .9, 1., 1.1, 1.2])

    def marker_map(self, times, pts):
        sync = self.root / "markers.csv"
        with sync.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode_id", "clip_id", "camera", "video_frame_index", "phone_pts_s"])
            for i, stamp in enumerate(times):
                writer.writerow(["demo", "phone", "left_camera", i, stamp])
        return ac.align_phone(sync, "demo", {"left_camera": [110., 110.1, 110.3]}, pts)

    def test_phone_markers_use_decoded_timestamps(self):
        aligned = self.marker_map([1., 1.1, 1.3], [.8, 1., 1.1, 1.25, 1.3])
        self.assertTrue(aligned["phone_pts_verified"])
        self.assertEqual(aligned["phone_frame_indices"], [1, 2, 4])
        self.assertAlmostEqual(aligned["interior_residual_s"][0], 0.)
        self.assertFalse(aligned["independently_verified"])
        guessed = self.marker_map([1., 1.101, 1.3], [.8, 1., 1.1, 1.25, 1.3])
        self.assertFalse(guessed["phone_pts_verified"])

    def test_unmapped_phone_markers(self):
        for stamps in ([1., 1.1, 1.5], [1., 1.01, 1.1]):
            with self.assertRaises(ValueError):
                self.marker_map(stamps, [1., 1.1, 1.3])

    def check_returns(self, targets, seq=(1, 2, 3), drift=False):
        obs = np.zeros((4, 56), np.float32)
        if drift:
            obs[2, 0] = .5
        np.savez(self.root / "joint_commands.npz", returned_at_s=[1.01, 1.02, 1.03],
                 state_sequence=seq, target_joints_deg=np.repeat(np.asarray(targets)[:, None], 7, axis=1),
                 errors=0, overwritten=0)
        events = [dict(event="prediction_feedback", monotonic_s=1.005)]
        for i, stamp in enumerate((1.011, 1.031)):
            events.append(dict(event="model_action", monotonic_s=stamp, model_step=i,
                               measured_joints_deg=[0.]*7, target_joints_deg=[float(i)]*7))
        return ac.read_commands(self.root, (np.array([1., 1.01, 1.02, 1.04]), obs), events,
                                stop_between_chunks=True)

    def test_all_repeated_returns_match(self):
        checked = self.check_returns([0, 0, 1])
        self.assertEqual(checked["returned"], 3)
        self.assertEqual(checked["matched_model_steps"], 2)
        self.assertTrue(checked["repeated_targets_checked"])

    def test_changed_first_or_repeated_target_is_detected(self):
        for bad in ([1, 0, 1], [0, 1, 1], [0, 0, 0]):
            with self.assertRaises(ValueError):
                self.check_returns(bad)

    def test_command_measurement_or_timestamp_change_is_detected(self):
        with self.assertRaisesRegex(ValueError, "measured joints"):
            self.check_returns([0, 0, 1], drift=True)
        with self.assertRaisesRegex(ValueError, "absent or later"):
            self.check_returns([0, 0, 1], seq=[1, 2, 4])


if __name__ == "__main__":
    unittest.main()
