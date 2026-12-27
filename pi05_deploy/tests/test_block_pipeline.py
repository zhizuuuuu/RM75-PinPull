"""Exercise the real hardware orchestration with no SDK, devices, or network."""
from argparse import Namespace
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_client
from client.cameras import CameraFrame
from client.robot_io import RobotSnapshot
from client.settings import load_settings
from shared import clock
from shared.contract import IMAGE_KEYS, ROOT, load_observation


class FakeHardware:
    """Shared trace for the independent arm, gripper, camera, and policy calls."""

    def __init__(self):
        self.lock = threading.RLock()
        self.events = []
        self.joints = np.full(7, 10., dtype=np.float32)
        self.stop_acks = 0
        self.state_sequence = 0
        self.frame_sequence = 0
        self.predictions = []
        self.observations = []

    def record(self, event, **fields):
        with self.lock:
            self.events.append(dict(event=event, at_s=clock.monotonic(), **fields))

    def robot_factory(self, config, *, motion_enabled=False, enable_realtime_push=True):
        hardware = self
        role = 'arm' if enable_realtime_push else 'gripper'

        class Robot:
            def connect(self):
                hardware.record('connect', role=role)

            def get_state(self, timeout_s=0, max_age_s=None):
                with hardware.lock:
                    raw = np.zeros(56, dtype=np.float32)
                    raw[:7] = hardware.joints
                    raw[7] = 100
                    # A changing sensor channel identifies feedback taken after
                    # each stop ACK. Nonzero velocity deliberately does not
                    # satisfy a hypothetical physical-stillness condition.
                    raw[13] = hardware.stop_acks
                    raw[19:26] = 3.5
                    hardware.state_sequence += 1
                    return RobotSnapshot(raw, clock.monotonic(), hardware.state_sequence)

            def command_joints(self, target):
                if role != 'arm' or not motion_enabled:
                    raise AssertionError('CANFD must use the motion-enabled arm connection')
                with hardware.lock:
                    hardware.joints = np.array(target, dtype=np.float32, copy=True)
                    hardware.record('canfd', target=np.array(target, copy=True))

            def command_gripper(self, target):
                if role != 'gripper' or not motion_enabled:
                    raise AssertionError('Gripper commands must use the separate connection')
                hardware.record('gripper', target=target)
                return min(1000, max(1, int(round(target))))

            def stop_arm(self, mode):
                if role != 'arm' or mode != 'slow_stop':
                    raise AssertionError('Expected the configured arm slow-stop')
                hardware.record('stop_requested')
                # Keep the SDK call pending for several command periods, so an
                # observation/inference started before its return is visible.
                time.sleep(.06)
                with hardware.lock:
                    hardware.stop_acks += 1
                    hardware.record('stop_ack', number=hardware.stop_acks)

            def close(self):
                hardware.record('close', role=role)

        return Robot()

    def camera_factory(self, config, **kwargs):
        hardware = self

        class Cameras:
            def open(self):
                hardware.record('camera_open')

            def read_frames(self, timeout_s):
                with hardware.lock:
                    hardware.frame_sequence += 1
                    sequence = hardware.frame_sequence
                    hardware.record('frames', stop_acks=hardware.stop_acks)
                    stamp = clock.monotonic()
                    return {key: CameraFrame(np.full((12, 16, 3), hardware.stop_acks,
                                                    dtype=np.uint8), stamp, sequence)
                            for key in IMAGE_KEYS}

            def close(self):
                hardware.record('camera_close')

        return Cameras()

    def gripper_factory(self, config, **kwargs):
        robot = self.robot_factory(config, motion_enabled=True, enable_realtime_push=False)
        robot.status = lambda: {'alive': False, 'pid': 1234, 'parent_pid': 5678}
        return robot

    def policy_factory(self, uri, *, timeout_s, checkpoint_step):
        hardware = self

        class Policy:
            def connect(self):
                hardware.record('policy_connect')
                return {'offline_test': True}

            def infer(self, observation):
                index = len(hardware.observations)
                hardware.observations.append(observation)
                hardware.record('infer_started', index=index)
                # Let the real arm worker tick while the fake network waits.
                time.sleep(.08)
                values = np.zeros((50, 13), dtype=np.float32)
                values[:, :7] = (20. + index * 20. + np.arange(50) * .1)[:, None]
                values[:, 7] = 100
                hardware.predictions.append(values.copy())
                hardware.record('infer_returned', index=index)
                return {'actions': values,
                        'client_timing': {'roundtrip_ms': 80.,
                                          'response_received_at_s': clock.monotonic()}}

            def close(self):
                hardware.record('policy_close')
                return {'closed': True}

        return Policy()


class BlockPipelineTests(unittest.TestCase):
    def test_two_chunks_observe_after_stop_ack_and_wait_without_canfd(self):
        config = load_settings(ROOT / 'configs/deployment.json')
        # This test uses a fake policy and never contacts the managed service.
        config['confirmations']['autodl_inference'] = True
        execution = config['execution']
        self.assertEqual(execution['execute_steps'], 40)
        self.assertEqual(execution['model_hz'], 30)
        self.assertTrue(execution['stop_between_chunks'])
        self.assertFalse(execution['motion_thresholds_enabled'])
        # Allow scheduling jitter on the test host without changing action
        # timing or enabling the deliberately disabled motion thresholds.
        execution['max_command_lag_s'] = .3
        execution['max_state_age_s'] = .5
        execution['thread_join_timeout_s'] = 2.
        for key in ('max_frame_age_s', 'max_image_skew_s', 'max_state_image_skew_s'):
            config['observation'][key] = .5
        hardware = FakeHardware()
        args = Namespace(command='run', task='pull_out_ld', chunks=2)

        with tempfile.TemporaryDirectory() as directory:
            config['logging']['root'] = directory
            with (patch.object(run_client.platform, 'system', return_value='Windows'),
                  patch('client.robot_io.RM75Robot', side_effect=hardware.robot_factory),
                  patch('client.gripper_process.GripperProcess', side_effect=hardware.gripper_factory),
                  patch('client.cameras.CameraRig', side_effect=hardware.camera_factory),
                  patch.object(run_client, 'PolicyClient', side_effect=hardware.policy_factory)):
                # ExecutionController, observation building, file logging, and
                # resource cleanup all run through the production entry point.
                run_client.hardware(config, args)

            session, = Path(directory).iterdir()
            logged = [json.loads(line) for line in (session / 'events.jsonl').read_text().splitlines()]
            completed = [entry for entry in logged if entry['event'] == 'chunk_complete']
            self.assertEqual([entry['executed_steps'] for entry in completed], [40, 40])
            self.assertTrue(all(entry['stop_acknowledged'] for entry in completed))
            self.assertTrue(all(entry['physical_stop_confirmed'] is False for entry in completed))
            self.assertTrue(all(entry['duration_s'] >= 40 / 30 for entry in completed))
            model_steps = [entry['model_step'] for entry in logged if entry['event'] == 'model_action']
            self.assertEqual(model_steps, list(range(40)) * 2)

            for index in range(2):
                saved = load_observation(session / f'{index:05d}_observation.npz')
                self.assertEqual(saved['observation.state'][13], index + 1)
                np.testing.assert_array_equal(saved['observation.state'][19:26], np.full(7, 3.5))
                for key in IMAGE_KEYS:
                    self.assertEqual(saved[key].shape, (224, 224, 3))
                    self.assertEqual(saved[key].max(), index + 1)
                with np.load(session / f'{index:05d}_actions.npz') as saved_actions:
                    np.testing.assert_array_equal(saved_actions['actions'], hardware.predictions[index])

            completion = json.loads((session / 'completion.json').read_text())
            self.assertIsNone(completion['failure'])
            self.assertEqual(completion['cleanup_errors'], [])
            self.assertTrue(completion['sdk_workers_stopped'])
            timing_report = json.loads((session / 'control_timing.json').read_text())
            self.assertTrue(timing_report['complete'])
            self.assertTrue(timing_report['workers_stopped'])
            self.assertIsNone(timing_report['execution_fault'])
            self.assertGreater(len(timing_report['ticks']), 80)
            self.assertEqual(sum(call['operation'] == 'stop_arm'
                                 for call in timing_report['calls']), 3)
            logging_status = json.loads((session / 'logging_status.json').read_text())
            self.assertEqual(logging_status['dropped_events'], 0)
            self.assertIsNone(logging_status['writer_error'])
            self.assertTrue(logging_status['writer_stopped'])

        # An ACK opens the observation/inference interval; the next CANFD
        # closes it. Any hold command, early observation, or resumed streaming
        # during the SDK stop or policy wait violates this trace.
        events = hardware.events
        stop_positions = [i for i, event in enumerate(events) if event['event'] == 'stop_requested']
        ack_positions = [i for i, event in enumerate(events) if event['event'] == 'stop_ack']
        self.assertEqual(len(stop_positions), 3)  # Startup plus two completed blocks.
        self.assertEqual(len(ack_positions), 3)   # Shutdown must not stop twice.
        self.assertEqual(len(hardware.observations), 2)
        self.assertFalse(any(event['event'] == 'canfd' for event in events[:ack_positions[0]]))
        for request, ack in zip(stop_positions, ack_positions):
            self.assertLess(request, ack)
            self.assertFalse(any(event['event'] in ('canfd', 'frames', 'infer_started')
                                 for event in events[request:ack]))
        for index in range(2):
            start = next(i for i, event in enumerate(events)
                         if event['event'] == 'infer_started' and event['index'] == index)
            end = next(i for i, event in enumerate(events)
                       if event['event'] == 'infer_returned' and event['index'] == index)
            self.assertLess(ack_positions[index], start)
            self.assertFalse(any(event['event'] == 'canfd' for event in events[ack_positions[index]:end + 1]))
            segment = events[end + 1:stop_positions[index + 1]]
            commands = [event['target'] for event in segment if event['event'] == 'canfd']
            distinct = [target for i, target in enumerate(commands)
                        if i == 0 or not np.array_equal(target, commands[i - 1])]
            np.testing.assert_array_equal(distinct, hardware.predictions[index][:40, :7])
        self.assertFalse(any(event['event'] == 'canfd' for event in events[ack_positions[-1]:]))
        self.assertEqual([event['role'] for event in events if event['event'] == 'close'], ['gripper', 'arm'])
        self.assertEqual(sum(event['event'] == 'camera_close' for event in events), 1)
        self.assertEqual(sum(event['event'] == 'policy_close' for event in events), 1)


if __name__ == '__main__':
    unittest.main()
