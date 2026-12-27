"""Separate clock origins expose mixing hidden by Linux's usual shared origin.

All devices, robot commands, network traffic, and video encoding are synthetic.
"""
import csv
from pathlib import Path
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.cameras import LatestFrameCapture
from client.execution import ExecutionController
from client.observation import build_observation
from client.policy_client import PolicyClient, decode, encode
from client.robot_io import RM75StateBuffer
from client.video_recorder import AsyncVideoRecorder
from cloud.serve_pi05 import make_metadata
from shared.contract import IMAGE_KEYS, MODEL_SHA256, TASK_PROMPTS
from tests.test_execution import FakeRobot, actions, configuration
from tests.test_hardware import packet


class SyntheticCamera:
    def __init__(self):
        self.closed = threading.Event()

    def read_rgb(self):
        self.closed.wait(0.005)
        return np.full((8, 8, 3), 127, dtype=np.uint8)

    def close(self):
        self.closed.set()


class SyntheticSocket:
    first = True
    request = None

    def recv(self, timeout=None):
        if self.first:
            self.first = False
            return encode(make_metadata({'checkpoint_model_sha256': MODEL_SHA256}))
        return encode({'request_id': self.request['request_id'], 'actions': actions()})

    def send(self, payload):
        self.request = decode(payload)

    def close(self):
        pass


class ClockDomainTests(unittest.TestCase):
    def setUp(self):
        # Preserve the real function before replacing time-module attributes.
        # Patch the wrapper's dependency, so every imported wrapper uses it.
        self.real_perf = time.perf_counter
        self.offset = 1_000_000.0
        perf_patch = patch('shared.clock.time.perf_counter',
                           side_effect=lambda: self.real_perf() + self.offset)
        legacy_patch = patch('time.monotonic',
                             side_effect=lambda: self.real_perf() - 1_000_000.0)
        perf_patch.start()
        self.addCleanup(perf_patch.stop)
        legacy_patch.start()
        self.addCleanup(legacy_patch.stop)

    def assert_shared_timestamp(self, timestamp, earliest_real):
        self.assertGreaterEqual(timestamp, earliest_real + self.offset)
        self.assertLessEqual(timestamp, self.real_perf() + self.offset)

    def test_feedback_and_capture_share_observation_clock_and_expire(self):
        earliest = self.real_perf()
        buffer = RM75StateBuffer()
        buffer.callback(packet())
        snapshot = buffer.get_state(timeout_s=0, max_age_s=1)
        capture = LatestFrameCapture(SyntheticCamera(), 'synthetic-clock')
        try:
            frame = capture.latest(1)
            self.assert_shared_timestamp(snapshot.received_at_s, earliest)
            self.assert_shared_timestamp(frame.captured_at_s, earliest)
            frames = {key: frame for key in IMAGE_KEYS}
            observation, info = build_observation(
                snapshot, frames, 'pull_out_lu', max_frame_age_s=1,
                max_image_skew_s=1, max_state_image_skew_s=1)
            self.assertEqual(observation['observation.state'].shape, (56,))
            self.assertGreaterEqual(info['frame_age_s'], 0)
            self.assertLess(info['frame_age_s'], 1)
            self.assertGreaterEqual(buffer.stats()['latest_age_s'], 0)
            self.assertLess(buffer.stats()['latest_age_s'], 1)
        finally:
            capture.close()

        # Advance only the shared domain; consumers must reject both old inputs.
        self.offset += 5
        try:
            with self.assertRaises(TimeoutError):
                buffer.get_state(timeout_s=0, max_age_s=1)
            with self.assertRaisesRegex(ValueError, 'frame_age'):
                build_observation(snapshot, frames, 'pull_out_lu', max_frame_age_s=1)
        finally:
            buffer.close()

    def test_policy_response_clock_is_accepted_by_execution_and_logs(self):
        robot = FakeRobot()
        events = []
        controller = ExecutionController(robot, FakeRobot(), configuration(), events.append)
        client = PolicyClient('ws://127.0.0.1:8000', timeout_s=1)
        earliest = self.real_perf()
        controller.start()
        try:
            snapshot = controller.freeze_for_observation()
            observation = {
                'observation.state': snapshot.raw_state,
                'prompt': TASK_PROMPTS['pull_out_lu'],
                **{key: np.zeros((224, 224, 3), dtype=np.uint8) for key in IMAGE_KEYS},
            }
            with patch('websockets.sync.client.connect', return_value=SyntheticSocket()):
                client.connect()
                reply = client.infer(observation)
            received = reply['client_timing']['response_received_at_s']
            self.assert_shared_timestamp(received, earliest)
            self.assertGreaterEqual(received, snapshot.received_at_s)
            self.assertGreaterEqual(reply['client_timing']['roundtrip_ms'], 0)
            self.assertLess(reply['client_timing']['roundtrip_ms'], 1000)
            result = controller.execute_chunk(reply['actions'], snapshot, received)
            self.assertEqual(result['executed_steps'], 20)
            self.assertGreaterEqual(result['duration_s'], 20 / 30)
            self.assertLess(result['duration_s'], 2)
            self.assertGreaterEqual(result['observation_age_at_start_s'], 0)
            self.assertLess(result['observation_age_at_start_s'], 1)
        finally:
            client.close()
            controller.stop()
        self.assertTrue(events)
        for event in events:
            self.assert_shared_timestamp(event['monotonic_s'], earliest)
        self.assertEqual(robot.stops, ['slow_stop'])

    def test_camera_recording_relative_times_use_default_session_clock(self):
        class Writer:
            def __init__(self):
                self.frames = []
                self.released = False

            def isOpened(self):
                return True

            def write(self, frame):
                self.frames.append(frame.copy())

            def release(self):
                self.released = True

        writer = Writer()
        cv2 = types.SimpleNamespace(
            VideoWriter=lambda *args: writer, VideoWriter_fourcc=lambda *args: 0,
            COLOR_RGB2BGR=1, cvtColor=lambda rgb, code: rgb[:, :, ::-1].copy())
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {'cv2': cv2}):
            earliest = self.real_perf()
            recorder = AsyncVideoRecorder(camera_name='synthetic-clock',
                                          output_path=Path(directory) / 'camera.mp4', fps=30)
            capture = LatestFrameCapture(SyntheticCamera(), 'synthetic-clock', recorder=recorder)
            try:
                frame = capture.latest(1)
                self.assert_shared_timestamp(recorder.session_start_monotonic_s, earliest)
                self.assert_shared_timestamp(frame.captured_at_s, earliest)
            finally:
                capture.close()
            self.assertTrue(writer.released)
            self.assertIsNone(recorder.stats().error)
            with recorder.timestamps_path.open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertEqual(len(rows), len(writer.frames))
            self.assertTrue(any(abs(float(row['monotonic_time_s']) - frame.captured_at_s)
                                < 1e-7 for row in rows))
            for row in rows:
                stamp = float(row['monotonic_time_s'])
                relative = float(row['session_time_s'])
                self.assertGreaterEqual(relative, 0)
                self.assertLess(relative, 1)
                self.assertAlmostEqual(relative, stamp - recorder.session_start_monotonic_s,
                                       places=7)


if __name__ == '__main__':
    unittest.main()
