"""Raw camera inputs resize locally to224 before upload; no hardware access.

The raw_observation helper also supports the server's optional raw-wire test.
"""
from argparse import Namespace
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_client
from client.cameras import CameraFrame
from client.observation import build_observation
from client.policy_client import PolicyClient, decode, encode
from client.robot_io import RobotSnapshot
from client.settings import load_settings
from cloud.serve_pi05 import ContractPolicy, make_metadata
from shared import clock
from shared.contract import IMAGE_KEYS, MODEL_SHA256, TASK_PROMPTS, load_observation, save_observation


def raw_observation():
    """Different, nonuniform RGB pixels distinguish resizing or channel swaps."""
    rng = np.random.default_rng(20261204)
    state = np.zeros(56, np.float32)
    state[:8] = [10, 20, 30, 40, 50, 60, 70, 80]
    return {'observation.state': state, 'prompt': TASK_PROMPTS['pull_out_ru'],
            **{key: rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
               for key in IMAGE_KEYS}}


class RecordingPolicy:
    def __init__(self):
        self.calls = []

    def infer(self, observation):
        self.calls.append(observation)
        return {'actions': np.zeros((50, 13), np.float32)}


class ContractSocket:
    """Real codec and cloud input validation around an in-memory transport."""
    def __init__(self):
        self.first = True
        self.sent = []
        self.closed = False
        self.policy = RecordingPolicy()
        self.response = None

    def recv(self, timeout=None):
        if self.first:
            self.first = False
            return encode(make_metadata({'checkpoint_model_sha256': MODEL_SHA256}))
        return self.response

    def send(self, payload):
        self.sent.append(payload)
        self.response = encode(ContractPolicy(self.policy).infer(decode(payload)))

    def close(self):
        self.closed = True


def expected_224(raw):
    path = ROOT.parent / 'rm75_pi05_final_135000_20261215/files/code/openpi/packages/openpi-client/src/openpi_client/image_tools.py'
    spec = importlib.util.spec_from_file_location('training_image_tools_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {**raw, **{key: module.resize_with_pad(raw[key], 224, 224) for key in IMAGE_KEYS}}


class Local224UploadTests(unittest.TestCase):
    def assert_uploaded_images_equal(self, actual, expected):
        for key in IMAGE_KEYS:
            with self.subTest(camera=key):
                self.assertEqual(actual[key].shape, (224, 224, 3))
                self.assertEqual(actual[key].dtype, np.uint8)
                np.testing.assert_array_equal(actual[key], expected[key])

    def test_camera_to_cloud_uploads_training_224_pixels_instead_of_raw_images(self):
        raw = raw_observation()
        expected = expected_224(raw)
        now = clock.monotonic()
        snapshot = RobotSnapshot(expected['observation.state'], now, 1)
        frames = {key: CameraFrame(raw[key], now, 1) for key in IMAGE_KEYS}
        observation, _ = build_observation(snapshot, frames, 'pull_out_ru')
        self.assert_uploaded_images_equal(observation, expected)
        socket = ContractSocket()
        with patch('websockets.sync.client.connect', return_value=socket):
            client = PolicyClient('ws://127.0.0.1:8000', timeout_s=5)
            try:
                client.connect()
                response = client.infer(observation)
            finally:
                client.close()
        self.assertEqual(response['actions'].shape, (50, 13))
        self.assertEqual(len(socket.sent), 1)
        payload = socket.sent[0]
        self.assertGreater(len(payload), 3 * 224 * 224 * 3)
        self.assertLess(len(payload), 500_000)
        self.assertEqual(response['client_timing']['request_bytes'], len(payload))
        self.assertEqual(response['client_timing']['uploaded_image_shapes'],
                         {key: [224, 224, 3] for key in IMAGE_KEYS})
        self.assert_uploaded_images_equal(decode(payload), expected)
        self.assert_uploaded_images_equal(socket.policy.calls[0], expected)
        for key in IMAGE_KEYS:
            np.testing.assert_array_equal(frames[key].rgb, raw[key])
        self.assertEqual(socket.policy.calls[0]['prompt'], TASK_PROMPTS['pull_out_ru'])
        np.testing.assert_array_equal(socket.policy.calls[0]['observation.state'], expected['observation.state'])

    def test_replay_resizes_full_resolution_input_before_upload_and_logging(self):
        raw = raw_observation()
        expected = expected_224(raw)
        socket = ContractSocket()
        config = load_settings(ROOT / 'configs/deployment.json')
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / 'raw.npz'
            save_observation(source, raw)
            config['logging']['root'] = str(directory / 'logs')
            with patch('websockets.sync.client.connect', return_value=socket):
                run_client.replay(config, Namespace(observation=source, requests=1))
            session, = (directory / 'logs').iterdir()
            saved = load_observation(session / '00000_observation.npz')
            self.assert_uploaded_images_equal(saved, expected)
        self.assertEqual(len(socket.policy.calls), 1)
        self.assert_uploaded_images_equal(socket.policy.calls[0], expected)
        self.assertTrue(socket.closed)


if __name__ == '__main__':
    unittest.main()
