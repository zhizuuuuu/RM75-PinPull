import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from client.policy_client import PolicyClient, encode, decode
from client.observation import preprocess_observation, build_observation
from client.settings import load_settings, validate_hardware_config
from client.robot_io import RobotSnapshot
from client.cameras import CameraFrame
from shared.contract import IMAGE_KEYS, MODEL_SHA256, TASK_PROMPTS, validate_actions, validate_metadata, validate_state
from cloud.serve_pi05 import ContractPolicy, make_metadata


def observation():
    return {'observation.state': np.zeros(56, dtype=np.float32),
            'prompt': TASK_PROMPTS['pull_out_lu'],
            **{key: np.zeros((224, 224, 3), dtype=np.uint8) for key in IMAGE_KEYS}}


class Socket:
    def __init__(self, *, wrong_request=False, timeout=False):
        self.first = True
        self.closed = False
        self.sent = []
        self.wrong_request = wrong_request
        self.timeout = timeout

    def recv(self, timeout=None):
        if self.first:
            self.first = False
            return encode(make_metadata({'checkpoint_model_sha256': MODEL_SHA256}))
        if self.timeout: raise TimeoutError('late model')
        request = decode(self.sent[-1])
        actions = np.zeros((50, 13), np.float32)
        actions[:, :7] = [1, 2, 3, 4, 5, 6, 7]
        return encode({'request_id': 'wrong' if self.wrong_request else request['request_id'], 'actions': actions})

    def send(self, payload): self.sent.append(payload)
    def close(self): self.closed = True


class ProtocolTests(unittest.TestCase):
    def test_handshake_and_absolute_actions_no_reset(self):
        ws = Socket()
        with patch('websockets.sync.client.connect', return_value=ws):
            client = PolicyClient('ws://127.0.0.1:8000', timeout_s=1)
            client.connect()
            obs = observation()
            obs['observation.state'][:7] = 30
            result = client.infer(obs)
            np.testing.assert_equal(result['actions'][0, :7], [1, 2, 3, 4, 5, 6, 7])
            self.assertNotIn('reset', decode(ws.sent[0]))
            self.assertEqual(len(ws.sent), 1)
            client.close()

    def test_late_or_wrong_response_closes_stream(self):
        for kwargs in ({'wrong_request': True}, {'timeout': True}):
            ws = Socket(**kwargs)
            with patch('websockets.sync.client.connect', return_value=ws):
                client = PolicyClient('ws://127.0.0.1:8000', timeout_s=1)
                client.connect()
                with self.assertRaises((RuntimeError, TimeoutError)): client.infer(observation())
                self.assertTrue(ws.closed)
                with self.assertRaises(RuntimeError): client.infer(observation())

    def test_cloud_wrapper_contract_roundtrip(self):
        class FakePolicy:
            def infer(self, obs):
                return {'actions': np.zeros((50, 13), np.float32)}
        request = {**observation(), 'request_id': 'sample-42'}
        output = ContractPolicy(FakePolicy()).infer(decode(encode(request)))
        self.assertEqual(output['request_id'], 'sample-42')
        self.assertEqual(decode(encode(output))['actions'].shape, (50, 13))

    def test_selected_checkpoint_identity(self):
        meta = make_metadata({'checkpoint_model_sha256': MODEL_SHA256})
        validate_metadata(meta)
        meta['wire_action_representation'] = 'delta'
        with self.assertRaises(ValueError): validate_metadata(meta)

    def test_reject_wrong_shapes_reserved_channels_and_nan(self):
        with self.assertRaises(ValueError): validate_state(np.zeros(13))
        state = np.zeros(56); state[8] = 1
        with self.assertRaises(ValueError): validate_state(state)
        for shape in ((49, 13), (50, 32)):
            with self.assertRaises(ValueError): validate_actions(np.zeros(shape))
        a = np.zeros((50, 13)); a[0, 0] = np.nan
        with self.assertRaises(ValueError): validate_actions(a)

    def test_resize_matches_pinned_training_code(self):
        path = ROOT.parent / 'rm75_pi05_final_135000_20261215/files/code/openpi/packages/openpi-client/src/openpi_client/image_tools.py'
        spec = importlib.util.spec_from_file_location('training_image_tools', path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        obs = observation()
        rng = np.random.default_rng(3)
        for key in IMAGE_KEYS: obs[key] = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
        result = preprocess_observation(obs)
        for key in IMAGE_KEYS:
            np.testing.assert_array_equal(result[key], module.resize_with_pad(obs[key], 224, 224))
            np.testing.assert_array_equal(result[key], preprocess_observation(result)[key])

    def test_old_images_are_rejected(self):
        snap = RobotSnapshot(np.zeros(56), 10.0, 1)
        frames = {key: CameraFrame(np.zeros((224,224,3),np.uint8), 9.0, 1) for key in IMAGE_KEYS}
        with patch('client.observation.clock.monotonic', return_value=10.1):
            with self.assertRaisesRegex(ValueError, 'frame_age'):
                build_observation(snap, frames, 'pull_out_lu', max_frame_age_s=0.2)

    def test_pending_configuration_cannot_enable_motion(self):
        # The operator's live configuration is now confirmed. Make the pending
        # state explicit rather than assuming the deployment has not progressed.
        for flag in ('motion_limits', 'control_and_stop', 'gripper_mapping'):
            with self.subTest(pending=flag):
                config = load_settings(ROOT / 'configs/deployment.json')
                config['confirmations'][flag] = False
                with self.assertRaisesRegex(ValueError, flag):
                    validate_hardware_config(config, motion=True)


if __name__ == '__main__': unittest.main()
