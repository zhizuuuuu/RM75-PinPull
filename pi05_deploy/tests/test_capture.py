"""No SDK, hardware, network, motion or real data required."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_client
from client.cameras import CameraFrame
from client.feedback_capture import capture_config, save_feedback, CAPACITY, CommandTrace
from client.robot_io import RM75StateBuffer, RM75Robot
from client.settings import validate_hardware_config
from scripts.audit_capture import CAMERAS, audit, align_phone, events_audit, read_commands
from shared.contract import IMAGE_KEYS, ROOT


def data():
    return {
        "joint_status": {"joint_position": [0.] * 7, "joint_speed": [1.] * 7},
        "force_sensor": {"force": [2.] * 6, "zero_force": [3.] * 6},
        "plus_state_info": {"pos": [10., 0, 0, 0, 0, 0], "speed": [0.] * 6,
                            "angle": [0.] * 6, "current": [0.] * 6, "force": [0.] * 6},
    }


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = json.loads((ROOT / "configs/deployment.json").read_text(encoding="utf-8"))
        # Synthetic fixtures only. Simulate inspection before model acceptance.
        self.config["confirmations"] = {k: True for k in self.config["confirmations"]}
        self.config["confirmations"]["autodl_inference"] = False
        self.config["logging"]["root"] = str(self.root / "original")
        self.argv = ["inspect", "--task", "pull_out_lu", "--capture-dir", str(self.root),
                     "--episode-id", "demo-01"]
        self.args = run_client.parser().parse_args(self.argv)

    def test_explicit_activation_only_no_mutation_no_reuse(self):
        no = run_client.parser().parse_args(self.argv[:3])
        self.assertIs(capture_config(self.config, no), self.config)
        with self.assertRaises(ValueError):
            capture_config(self.config, run_client.parser().parse_args(self.argv[:-2]))
        self.args.episode_id = "../bad"
        with self.assertRaises(ValueError):
            capture_config(self.config, self.args)
        self.args.episode_id = "demo_01"
        config = capture_config(self.config, self.args)
        self.assertEqual(config["robot"]["feedback_history_capacity"], CAPACITY)
        self.assertNotIn("capture", self.config)
        with self.assertRaises(FileExistsError):
            capture_config(self.config, self.args)

    def test_excessive_static_duration(self):
        for secs in [-1, 61, float("nan")]:
            self.args.inspect_seconds = secs
            with self.assertRaises(ValueError):
                capture_config(self.config, self.args)

    def test_pending_model_still_blocks_predict_and_motion(self):
        for mode, limit in [("predict", "--requests"), ("run", "--chunks")]:
            args = run_client.parser().parse_args([mode, "--task", "pull_out_lu", limit, "1"])
            with self.subTest(mode=mode), patch.object(run_client, "client_for") as client:
                with self.assertRaisesRegex(ValueError, "autodl_inference"):
                    run_client.hardware(self.config, args)
                client.assert_not_called()
        # A caller cannot bypass the motion requirement by setting inference=False.
        with self.assertRaisesRegex(ValueError, "autodl_inference"):
            validate_hardware_config(self.config, motion=True, inference=False)
        with self.assertRaisesRegex(ValueError, "autodl_inference"):
            validate_hardware_config(self.config)

    def test_inspection_still_requires_windows_network_and_cameras(self):
        for key in ("windows_client", "hardware_network", "camera_mapping"):
            with self.subTest(item=key), patch.dict(self.config["confirmations"], {key: False}):
                with self.assertRaisesRegex(ValueError, key):
                    run_client.hardware(self.config, self.args)
        with patch.object(run_client.platform, "system", return_value="Linux"):
            with self.assertRaisesRegex(RuntimeError, "Windows"):
                run_client.hardware(self.config, self.args)
        self.config["cameras"]["left_camera"]["serial"] = self.config["cameras"]["right_camera"]["serial"]
        with self.assertRaisesRegex(ValueError, "serial"):
            run_client.hardware(self.config, self.args)

    def test_export_raw_sdk_overflow_invalid_packet_and_gaps(self):
        config = capture_config(self.config, self.args)
        config["robot"]["feedback_history_capacity"] = 2
        buffer = RM75StateBuffer(2)
        with patch("client.robot_io.clock.monotonic", side_effect=[1., 1.01, 1.06, 1.07]):
            for i in range(3):
                pkt = data()
                pkt["force_sensor"]["force"][3] = i
                buffer.callback(pkt)
            buffer.callback({})
        buffer.close()
        status = save_feedback(self.root, buffer, config)
        self.assertEqual(status["overwritten"], 1)
        self.assertEqual(status["invalid_callback_count"], 1)
        self.assertEqual(status["intervals_over_two_periods"], 1)
        self.assertFalse(status["all_valid_callbacks_retained"])
        with np.load(self.root / "feedback.npz", allow_pickle=False) as f:
            np.testing.assert_array_equal(f["received_at_s"], [1.01, 1.06])
            np.testing.assert_array_equal(f["sequence"], [2, 3])
            np.testing.assert_array_equal(f["state"][:, 16], [1, 2])
            np.testing.assert_array_equal(f["state"][:, 26:32], np.full((2, 6), 3.))
        with self.assertRaises(FileExistsError):
            save_feedback(self.root, buffer, config)

    def inspect_fixture(self):
        # Use production session orchestration with two fake peripherals.
        arm = None

        def robot(config, motion_enabled):
            nonlocal arm
            self.assertFalse(motion_enabled)
            arm = RM75Robot(config, motion_enabled=False)
            arm.connect = lambda: arm.state_buffer.callback(data())
            return arm

        class Cameras:
            def __init__(self, *args, **kwargs):
                self.dir = kwargs["recording_dir"]

            def open(self):
                self.dir.mkdir()

            def read_frames(self, timeout_s):
                arm.state_buffer.callback(data())
                now = arm.state_buffer.history()[-1].received_at_s
                for cam in CAMERAS:
                    # Stub file. The summary must state decoded=False.
                    (self.dir / f"{cam}.mp4").write_bytes(b"stub")
                    (self.dir / f"{cam}_frames.csv").write_text(
                        "capture_index,video_frame_index,monotonic_time_s,session_time_s\n"
                        f"0,0,{now-0.03},0\n1,1,{now},0.03\n", encoding="utf-8")
                    (self.dir / f"{cam}_recording.json").write_text(json.dumps(dict(
                        camera=cam, captured_frames=2, recorded_frames=2, dropped_frames=0,
                        error=None, session_start_monotonic_s=now-0.03, encoder_thread_stopped=True)))
                return {k: CameraFrame(np.zeros((5, 6, 3), np.uint8), now, 2) for k in IMAGE_KEYS}

            def close(self):
                pass

        with (patch.object(run_client.platform, "system", return_value="Windows"),
              patch("client.robot_io.RM75Robot", side_effect=robot),
              patch("client.cameras.CameraRig", Cameras),
              patch.object(run_client, "client_for", side_effect=AssertionError("unexpected network"))):
            run_client.hardware(self.config, self.args)
        session, = (self.root / self.args.episode_id).iterdir()
        return session

    def test_inspect_record_and_crosscheck_exact_sequences(self):
        session = self.inspect_fixture()
        result = audit(session)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["episode_id"], "demo-01")
        self.assertEqual(result["feedback"]["samples"], 2)
        self.assertEqual(result["observation_count"], 1)
        self.assertFalse(result["cameras"]["left_camera"]["decoded"])
        self.assertIsNone(result["physical_result"])
        with np.load(session / "feedback.npz") as values:
            copied = dict(values)
        copied["state"][-1, 13] += 1
        np.savez(session / "feedback.npz", **copied)
        self.assertIn("state snapshot", " ".join(audit(session)["errors"]))

    def test_missing_video_and_drop(self):
        session = self.inspect_fixture()
        meta = session / "video/left_camera_recording.json"
        changed = json.loads(meta.read_text())
        changed.update(captured_frames=3, dropped_frames=1)
        meta.write_text(json.dumps(changed))
        (session / "video/right_camera.mp4").write_bytes(b"")
        result = audit(session)
        self.assertEqual(result["status"], "review")
        errors = " ".join(result["errors"])
        self.assertIn("dropped video frames", errors)
        self.assertIn("missing video", errors)

    def test_timestamp_order_and_callback_loss(self):
        session = self.inspect_fixture()
        with np.load(session / "feedback.npz") as values:
            copied = dict(values)
        copied["sequence"][-1] += 1
        np.savez(session / "feedback.npz", **copied)
        self.assertIn("invalid feedback", " ".join(audit(session)["errors"]))
        copied["received_at_s"] = copied["received_at_s"][::-1]
        np.savez(session / "feedback.npz", **copied)
        self.assertIn("timestamp order", " ".join(audit(session)["errors"]))

    def test_phone_requires_real_matching_markers(self):
        path = self.root / "sync.csv"
        times = {"left_camera": [100., 105.2, 110.1]}
        header = "episode_id,clip_id,camera,video_frame_index,phone_pts_s\n"
        rows = ["a,phone,left_camera,0,10\n", "a,phone,left_camera,1,15\n",
                "a,phone,left_camera,2,20\n"]
        path.write_text(header + "".join(rows))
        result = align_phone(path, "a", times)
        self.assertAlmostEqual(result["slope"], 1.01)
        self.assertAlmostEqual(result["interior_residual_s"][0], .15)
        self.assertFalse(result["independently_verified"])
        with self.assertRaises(ValueError):
            align_phone(path, "b", times)
        path.write_text(header + rows[0] + rows[0])
        with self.assertRaises(ValueError):
            align_phone(path, "a", times)

    def test_repeated_returned_targets_join_by_exact_feedback_id(self):
        from tests.test_execution import FakeRobot, actions, configuration
        from client.execution import ExecutionController
        from shared import clock

        robot, real_trace = FakeRobot(), CommandTrace()
        controller = ExecutionController(robot, FakeRobot(),
                                         configuration(stop_between_chunks=True, execute_steps=5),
                                         command_trace=real_trace)
        controller.start()
        try:
            observation = controller.freeze_for_observation()
            controller.execute_chunk(actions(), observation, clock.monotonic())
        finally:
            controller.stop()
        self.assertGreater(len(robot.commands), 5)
        self.assertEqual(real_trace.count, len(robot.commands))
        np.testing.assert_array_equal([target for _, _, target in real_trace.rows], robot.commands)

        trace = CommandTrace()
        buffer = RM75StateBuffer(2)
        buffer.callback(data())
        snapshot = buffer.history()[0]
        for _ in range(2):
            trace.returned(np.arange(7, dtype=np.float32), snapshot)
        trace.save(self.root)
        result = read_commands(self.root, (np.array([snapshot.received_at_s]), None))
        self.assertEqual(result["returned"], 2)
        with self.assertRaises(ValueError):
            read_commands(self.root, (np.array([result["end_s"] + 1]), None))

    def test_command_and_prediction_matching(self):
        actions = np.zeros((50, 13), dtype=np.float32)
        samples = [(22, 1., actions)]
        events = [dict(event="prediction_feedback", observation_sequence=22),
                  dict(event="model_action", model_step=0, target_joints_deg=[0.] * 7,
                       gripper_target=0., measured_joints_deg=[0.] * 7, monotonic_s=1.5),
                  dict(event="gripper_command", requested=0., sent=1., monotonic_s=1.7),
                  dict(event="chunk_complete", index=0, executed_steps=1)]
        self.assertEqual(events_audit(events, samples, 1, (np.array([1., 2.]), None)), 1)
        with self.assertRaises(ValueError):
            events_audit(events, samples, 1, (np.array([1., 1.6]), None))
        with self.assertRaises(ValueError):
            events_audit(events[:-1], samples, 1, None)
        actions[0, 0] = 1.
        with self.assertRaises(ValueError):
            events_audit(events, samples, 1, None)


if __name__ == "__main__":
    unittest.main()
