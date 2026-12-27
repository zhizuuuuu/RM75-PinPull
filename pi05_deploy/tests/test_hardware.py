"""Hardware adapter tests use only synthetic feedback and mocked SDK objects."""
import copy
from pathlib import Path
import sys
import threading
import types
import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import clock
from client.robot_io import RM75Robot, RM75StateBuffer, RobotSnapshot, feedback_cycle, parse_raw_state
from client.cameras import CameraFrame, CameraRig, LatestFrameCapture, _OpenCVCamera


def packet():
    return {
        "joint_status": {"joint_position": list(range(7)), "joint_speed": [1.] * 7},
        "force_sensor": {"force": [2.] * 6, "zero_force": [3.] * 6},
        "plus_state_info": {"pos": [10., 0, 0, 0, 0, 0], "speed": [4., 0, 0, 0, 0, 0],
                            "angle": [0.] * 6, "current": [5., 0, 0, 0, 0, 0], "force": [0.] * 6},
    }


def robot_config():
    return dict(ip="192.0.2.1", port=8080, local_push_ip="192.0.2.2", push_port=8089,
                feedback_hz=100., force_coordinate=0, canfd_follow=False, canfd_expand=0.,
                canfd_trajectory_mode=0, canfd_radio=0, gripper_min=1, gripper_max=1000)


class StateTests(unittest.TestCase):
    def test_full_packet_order_and_snapshot_copy(self):
        data = packet()
        state = parse_raw_state(data)
        self.assertEqual(state.shape, (56,))
        np.testing.assert_array_equal(state[13:19], [2.] * 6)
        np.testing.assert_array_equal(state[19:26], [1.] * 7)
        np.testing.assert_array_equal(state[26:32], [3.] * 6)
        self.assertEqual(state[32], 4.)
        self.assertEqual(state[44], 5.)
        self.assertFalse(state.flags.writeable)
        snap = RobotSnapshot(state, clock.monotonic(), 1)
        self.assertFalse(np.shares_memory(snap.raw_state, state))
        self.assertEqual(snap.gripper_position, 10.)

    def test_missing_or_malformed_active_channels_are_not_filled(self):
        data = packet()
        del data['joint_status']['joint_speed']
        with self.assertRaisesRegex(ValueError, "Missing SDK"):
            parse_raw_state(data)
        data = packet()
        data['force_sensor']['force'] = [0.] * 5
        with self.assertRaises(ValueError):
            parse_raw_state(data)
        data = packet()
        data['plus_state_info']['current'][0] = float('nan')
        with self.assertRaises(ValueError):
            parse_raw_state(data)

    def test_reserved_channel_change_is_rejected(self):
        data = packet()
        data['plus_state_info']['force'][0] = 1.
        with self.assertRaisesRegex(ValueError, "discarded"):
            parse_raw_state(data)

    def test_callback_latches_errors_and_never_returns_stale(self):
        buffer = RM75StateBuffer()
        buffer.callback(packet())
        state = buffer.get_state(0, .5)
        self.assertEqual(state.sequence, 1)
        with patch('client.robot_io.clock.monotonic', return_value=state.received_at_s + 1):
            with self.assertRaises(TimeoutError):
                buffer.get_state(0, .5)
        bad = packet()
        del bad['force_sensor']
        buffer.callback(bad)
        buffer.callback(packet())
        with self.assertRaisesRegex(RuntimeError, "Invalid RM75 feedback"):
            buffer.get_state(0, .5)

    def test_sdk_cycle_units(self):
        self.assertEqual(feedback_cycle(100), 2)
        self.assertEqual(feedback_cycle(200), 1)
        with self.assertRaises(ValueError):
            feedback_cycle(30)


class RobotTests(unittest.TestCase):
    def setUp(self):
        # Synthetic SDK modules must not inherit the initialization state of a
        # previous test. Real sessions keep it for the lifetime of the process.
        state = patch('client.robot_io._initialized_sdk', None)
        state.start()
        self.addCleanup(state.stop)
        mode = patch('client.robot_io._initialized_sdk_thread_mode', None)
        mode.start()
        self.addCleanup(mode.stop)

    def make_sdk(self):
        arm = MagicMock()
        arm.rm_create_robot_arm.return_value = types.SimpleNamespace(id=1)
        for name in ('rm_set_realtime_push', 'rm_delete_robot_arm', 'rm_movej_canfd',
                     'rm_set_gripper_position', 'rm_set_arm_slow_stop'):
            getattr(arm, name).return_value = 0
        sdk = types.SimpleNamespace(
            RoboticArm=MagicMock(return_value=arm),
            rm_thread_mode_e=types.SimpleNamespace(RM_DUAL_MODE_E=2, RM_TRIPLE_MODE_E=3),
            rm_realtime_arm_state_callback_ptr=lambda callback: callback,
            rm_udp_custom_config_t=lambda **kw: types.SimpleNamespace(**kw),
            rm_realtime_push_config_t=lambda **kw: types.SimpleNamespace(**kw),
        )
        return sdk, arm

    def test_push_cycle_and_readonly_connection(self):
        sdk, arm = self.make_sdk()
        robot = RM75Robot(robot_config())
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            robot.connect()
        self.assertEqual(arm.rm_set_realtime_push.call_args.args[0].cycle, 2)
        with self.assertRaisesRegex(RuntimeError, "Motion is disabled"):
            robot.command_joints(np.zeros(7))
        robot.close()
        arm.rm_set_arm_slow_stop.assert_not_called()
        arm.rm_movej_canfd.assert_not_called()

    def test_gripper_connection_never_replaces_callback(self):
        sdk, arm = self.make_sdk()
        robot = RM75Robot(robot_config(), motion_enabled=True, enable_realtime_push=False)
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            robot.connect()
        arm.rm_realtime_arm_state_call_back.assert_not_called()
        arm.rm_set_realtime_push.assert_not_called()
        self.assertEqual(robot.command_gripper(50.2), 50)
        with self.assertRaises(ValueError):
            robot.command_gripper(-3.)
        robot.close()

    def test_gripper_setting_ack_requires_explicit_boolean(self):
        sdk, arm = self.make_sdk()
        config = dict(robot_config(), gripper_setting_ack=True)
        robot = RM75Robot(config, motion_enabled=True, enable_realtime_push=False)
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            robot.connect()
        try:
            self.assertEqual(robot.command_gripper(29), 29)
            robot.config["gripper_setting_ack"] = "false"
            with self.assertRaises(ValueError):
                robot.command_gripper(29)
            arm.rm_set_gripper_position.assert_called_once_with(29, False, 1)
            arm.rm_movej_canfd.assert_not_called()
        finally:
            robot.close()

    def test_arm_and_gripper_initialize_sdk_threads_only_once(self):
        sdk, arm = self.make_sdk()
        robot = RM75Robot(robot_config())
        gripper = RM75Robot(robot_config(), motion_enabled=True, enable_realtime_push=False)
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            robot.connect()
            gripper.connect()
            self.assertEqual(sdk.RoboticArm.call_args_list, [call(3), call()])
            gripper.close()
            robot.close()
            # Connection teardown does not call rm_destroy, so reconnecting
            # must also reuse the already-initialized process-wide threads.
            robot.connect()
            self.assertEqual(sdk.RoboticArm.call_args_list, [call(3), call(), call()])
            robot.close()

    def test_dual_gripper_initializes_without_udp_and_preserves_command_arguments(self):
        sdk, arm = self.make_sdk()
        config = robot_config()
        config['gripper_clip_to_range'] = True
        gripper = RM75Robot(config, motion_enabled=True,
                            enable_realtime_push=False, sdk_thread_mode='dual')
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            gripper.connect()
            self.assertEqual(gripper.command_gripper(0), 1)
            self.assertEqual(gripper.command_gripper(50.2), 50)
            self.assertEqual(gripper.command_gripper(1001), 1000)
            gripper.close()
            gripper.connect()
            gripper.close()
        self.assertEqual(sdk.RoboticArm.call_args_list, [call(2), call()])
        self.assertEqual(arm.rm_set_gripper_position.call_args_list,
                         [call(1, False, 0), call(50, False, 0), call(1000, False, 0)])
        arm.rm_realtime_arm_state_call_back.assert_not_called()
        arm.rm_set_realtime_push.assert_not_called()
        arm.rm_set_arm_slow_stop.assert_not_called()
        arm.rm_movej_canfd.assert_not_called()

    def test_dual_process_rejects_later_feedback_connection_without_reinitializing(self):
        sdk, arm = self.make_sdk()
        gripper = RM75Robot(robot_config(), enable_realtime_push=False, sdk_thread_mode='dual')
        robot = RM75Robot(robot_config())
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            gripper.connect()
            with self.assertRaisesRegex(RuntimeError, 'already initialized in dual mode'):
                robot.connect()
            gripper.close()
        self.assertEqual(sdk.RoboticArm.call_args_list, [call(2)])
        arm.rm_create_robot_arm.assert_called_once()
        arm.rm_realtime_arm_state_call_back.assert_not_called()
        arm.rm_set_realtime_push.assert_not_called()
        self.assertIsNone(robot.robot)

    def test_triple_process_reuses_initialized_threads_for_dual_connection(self):
        sdk, arm = self.make_sdk()
        robot = RM75Robot(robot_config())
        gripper = RM75Robot(robot_config(), enable_realtime_push=False, sdk_thread_mode='dual')
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            robot.connect()
            gripper.connect()
            gripper.close()
            robot.close()
        self.assertEqual(sdk.RoboticArm.call_args_list, [call(3), call()])
        arm.rm_realtime_arm_state_call_back.assert_called_once()

    def test_invalid_thread_modes_rejected_before_sdk_import(self):
        with patch('client.robot_io.importlib.import_module') as sdk_import:
            with self.assertRaisesRegex(ValueError, 'requires triple'):
                RM75Robot(robot_config(), sdk_thread_mode='dual')
            with self.assertRaisesRegex(ValueError, 'must be'):
                RM75Robot(robot_config(), sdk_thread_mode='single')
        sdk_import.assert_not_called()

    def test_concurrent_connections_do_not_initialize_threads_twice(self):
        sdk, arm = self.make_sdk()
        robots = [RM75Robot(robot_config(), enable_realtime_push=False) for _ in range(2)]
        errors = []
        start = threading.Barrier(2)
        def connect(robot):
            try:
                start.wait(timeout=1)
                robot.connect()
            except BaseException as exc:
                errors.append(exc)
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            threads = [threading.Thread(target=connect, args=(robot,)) for robot in robots]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=2)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            self.assertEqual(sdk.RoboticArm.call_args_list, [call(3), call()])
        for robot in robots:
            robot.close()

    def test_constructor_failure_does_not_mark_sdk_initialized(self):
        sdk, arm = self.make_sdk()
        sdk.RoboticArm.side_effect = [RuntimeError('initialization failed'), arm]
        robot = RM75Robot(robot_config(), enable_realtime_push=False)
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, 'initialization failed'):
                robot.connect()
            robot.connect()
        self.assertEqual(sdk.RoboticArm.call_args_list, [call(3), call(3)])
        robot.close()

    def test_failed_connect_cleans_handle(self):
        sdk, arm = self.make_sdk()
        arm.rm_create_robot_arm.return_value = types.SimpleNamespace(id=-1)
        robot = RM75Robot(robot_config())
        with patch('client.robot_io.importlib.import_module', return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, "connection failed"):
                robot.connect()
        arm.rm_delete_robot_arm.assert_called_once()
        self.assertIsNone(robot.robot)


class CameraTests(unittest.TestCase):
    def test_repeat_frame_retains_timestamp_and_sequence(self):
        released = threading.Event()
        class FakeCamera:
            calls = 0
            def read_rgb(self):
                self.calls += 1
                if self.calls > 1:
                    released.wait(1)
                return np.zeros((4, 4, 3), dtype=np.uint8)
            def close(self):
                released.set()
        capture = LatestFrameCapture(FakeCamera(), "fake")
        try:
            first = capture.latest(.5)
            second = capture.latest(0)
            self.assertIs(first, second)
            self.assertEqual(first.sequence, 1)
            self.assertFalse(first.rgb.flags.writeable)
        finally:
            released.set()
            capture.close()

    def test_camera_failure_propagates(self):
        class BadCamera:
            def read_rgb(self):
                raise RuntimeError('disconnected')
            def close(self):
                pass
        capture = LatestFrameCapture(BadCamera(), "fake")
        try:
            with self.assertRaisesRegex(RuntimeError, 'disconnected'):
                capture.latest(.5)
        finally:
            capture.close()

    def test_close_serializes_release_after_read_on_capture_thread(self):
        reading = threading.Event()
        unblock = threading.Event()
        calls = {}
        class BlockingCamera:
            active = False
            def read_rgb(self):
                self.active = True
                calls['read_thread'] = threading.get_ident()
                reading.set()
                unblock.wait(2)
                self.active = False
                return np.zeros((4, 4, 3), dtype=np.uint8)
            def close(self):
                if self.active:
                    raise AssertionError('Native camera release raced with read')
                calls['close_thread'] = threading.get_ident()
        recorder = MagicMock()
        camera = BlockingCamera()
        recorder.close.side_effect = lambda: self.assertFalse(camera.active)
        capture = LatestFrameCapture(camera, 'blocking', recorder=recorder)
        self.assertTrue(reading.wait(.5))
        release_timer = threading.Timer(.03, unblock.set)
        release_timer.start()
        try:
            capture.close()
            self.assertEqual(calls['read_thread'], calls['close_thread'])
            recorder.submit.assert_not_called()
            recorder.close.assert_called_once()
        finally:
            unblock.set()
            release_timer.join()
            capture._thread.join(1)

    def test_close_timeout_does_not_force_release_or_close_recorder(self):
        reading = threading.Event()
        unblock = threading.Event()
        camera = MagicMock()
        def blocked_read():
            reading.set()
            unblock.wait(2)
            return np.zeros((4, 4, 3), dtype=np.uint8)
        camera.read_rgb.side_effect = blocked_read
        recorder = MagicMock()
        capture = LatestFrameCapture(camera, 'blocked', recorder=recorder)
        self.assertTrue(reading.wait(.5))
        try:
            # Simulate join reaching its deadline without waiting three real
            # seconds; the capture thread remains blocked in its read call.
            with patch.object(capture._thread, 'join', return_value=None):
                with self.assertRaisesRegex(RuntimeError, 'did not stop within 3 seconds'):
                    capture.close()
            camera.close.assert_not_called()
            recorder.close.assert_not_called()
        finally:
            unblock.set()
            capture._thread.join(1)
        camera.close.assert_called_once()
        recorder.close.assert_called_once()

    def test_config_requires_distinct_explicit_camera_serials(self):
        config = {'hand_camera': {}, 'left_camera': {'index': None}, 'right_camera': {'index': 1}}
        with self.assertRaisesRegex(ValueError, 'serial'):
            CameraRig(config).open()

    def test_runtime_uses_fresh_serial_resolution(self):
        cv2 = MagicMock()
        with patch.dict(sys.modules, {'cv2': cv2}), \
             patch('client.cameras.resolve_serial', return_value={'index':9,'device_path':'left-device'}) as resolve:
            camera = _OpenCVCamera({'serial':'SN00000000001','backend':'dshow',
                                  'width':1280,'height':720,'warmup_frames':0})
            camera.close()
        cv2.VideoCapture.assert_called_once_with(9, cv2.CAP_DSHOW)
        self.assertEqual(resolve.call_count, 2)

    def test_runtime_missing_serial_does_not_open_camera(self):
        cv2 = MagicMock()
        with patch.dict(sys.modules, {'cv2':cv2}), \
             patch('client.cameras.resolve_serial', side_effect=ValueError('unmatched serial')):
            with self.assertRaisesRegex(ValueError, 'unmatched serial'):
                _OpenCVCamera({'serial':'missing','backend':'dshow'})
        cv2.VideoCapture.assert_not_called()

    def test_partial_open_closes_already_opened_camera(self):
        released = threading.Event()
        fake = MagicMock()
        def read():
            released.wait(.05)
            return np.zeros((4, 4, 3), dtype=np.uint8)
        fake.read_rgb.side_effect = read
        fake.close.side_effect = released.set
        config = {'left_camera': {'serial': 'left', 'type': 'opencv'},
                  'right_camera': {'serial': 'right', 'type': 'opencv'},
                  'hand_camera': {'type': 'realsense'}}
        with patch('client.cameras._OpenCVCamera', side_effect=[fake, RuntimeError('open failed')]), \
             patch('client.cameras.enumerate_cameras', return_value=[]), \
             patch('client.cameras.resolve_serial', side_effect=lambda serial, devices=None: {'device_path':serial}):
            with self.assertRaisesRegex(RuntimeError, 'open failed'):
                CameraRig(config).open()
        fake.close.assert_called_once()


if __name__ == '__main__':
    unittest.main()
