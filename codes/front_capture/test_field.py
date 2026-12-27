"""Windows adapter with synthetic SDK, sensors and service. No site configuration.

Exercise the actual dual-mode RM75Robot, kinematics adapter, settings checks
and wire preprocessing, replacing only the hardware and network boundaries.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

from front_capture import field
from client import robot_io
from pinexp.v3.geometry import _standard_fk, _to_pose
from shared.contract import IMAGE_KEYS, TASK_PROMPTS


# A synthetic seven-axis chain. Paired twists cancel at the test position.
DH = dict(d=[.24, 0, .26, 0, .21, 0, .18], a=[0]*7,
          alpha=[-90, 90, -90, 90, -90, 90, 0], offset=[0]*7)
Q = [0., 0., 0., 0., 0., 0., 30.]


class _Algo:
    def __init__(self, model, force_type):
        self.dh = None

    def rm_algo_set_dh(self, dh):
        self.dh = dh

    def rm_algo_get_dh(self):
        return self.dh

    def rm_algo_get_curr_workframe(self):
        return {"pose": [0.]*6}

    rm_algo_get_curr_toolframe = rm_algo_get_curr_workframe

    def rm_algo_forward_kinematics(self, q, flag):
        return _to_pose(_standard_fk(np.asarray(q), tuple(np.asarray(v) for v in self.dh.values())))


class FieldTests(unittest.TestCase):
    def _replace(self, obj, name, value):
        p = patch.object(obj, name, value)
        p.start()
        self.addCleanup(p.stop)

    def _module(self, name, module):
        if name in sys.modules:
            self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            self.addCleanup(sys.modules.pop, name)
        sys.modules[name] = module

    def setUp(self):
        # Do not import the actual Recorder here. Its old capture module
        # looks up the local wrist serial at import time.
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.configs = root/"configs"
        self.configs.mkdir()
        example = field.DEPLOY/"configs/deployment.json.example"
        self.cfg = json.loads(example.read_text(encoding="utf-8"))
        self.cfg["confirmations"] = {k: k != "autodl_inference" for k in self.cfg["confirmations"]}
        self.cfg["execution"]["motion_thresholds_enabled"] = True
        self.site = dict(axes_verified=True, attended_motion_verified=True,
                         axes=np.eye(3).tolist(), max_translation_mm=10, max_speed=50)
        self._replace(field, "DEPLOY", root)
        self._replace(field, "sys", NS(platform="win32"))

        self.state = dict(err={"err": ["0"], "err_len": 1}, joint=Q.copy(),
                          pose=[0., 0., .89, 0., 0., np.pi/6])
        limits = self.cfg["execution"]
        self.arm = NS(
            rm_create_robot_arm=Mock(return_value=NS(id=5)),
            rm_delete_robot_arm=Mock(return_value=0),
            rm_get_robot_info=lambda: (0, dict(arm_model="RM_75", arm_dof=7)),
            rm_get_arm_run_mode=lambda: (0, 1),
            rm_get_rm_plus_mode=lambda: (0, 115200),
            rm_get_rm_plus_base_info=lambda: (0, dict(manu="ZX", type=1, id=1, dof=1, sv="V1.154")),
            rm_get_DH_data=lambda: (0, deepcopy(DH)),
            rm_get_joint_min_pos=lambda: (0, limits["joint_min_deg"]),
            rm_get_joint_max_pos=lambda: (0, limits["joint_max_deg"]),
            rm_get_joint_max_speed=lambda: (0, [100]*6 + [200]),
            rm_get_collision_stage=lambda: (0, 3),
            rm_get_self_collision_enable=lambda: (0, True),
            rm_get_current_work_frame=lambda: (0, dict(name="World", pose=[0.]*6)),
            rm_get_current_tool_frame=lambda: (0, dict(name="Arm_Tip", pose=[0.]*6)),
            rm_get_arm_current_trajectory=lambda: dict(return_code=0, trajectory_type=0),
            rm_get_current_arm_state=lambda: (0, self.state),
            rm_movej=Mock(return_value=0), rm_movej_canfd=Mock(return_value=0),
            rm_set_arm_slow_stop=Mock(return_value=0), rm_set_gripper_position=Mock(return_value=0))
        # No UDP entry points exist on the controller SDK double.
        self.sdk = NS(RoboticArm=Mock(return_value=self.arm), rm_thread_mode_e=NS(RM_DUAL_MODE_E=2),
                      Algo=_Algo, rm_dh_t=dict, rm_inverse_kinematics_params_t=object,
                      rm_force_type_e=NS(RM_MODEL_RM_ISFV_E=1), rm_robot_arm_model_e=NS(RM_MODEL_RM_75_E=7))
        self._module("Robotic_Arm", NS(rm_robot_interface=self.sdk))
        self._module("Robotic_Arm.rm_robot_interface", self.sdk)
        self._replace(robot_io, "_initialized_sdk", None)
        self._replace(robot_io, "_initialized_sdk_thread_mode", None)
        self._replace(robot_io, "importlib", NS(import_module=Mock(return_value=self.sdk)))

        values = np.zeros(56)
        values[:8], values[13:19], values[26:32] = Q + [137], np.arange(1, 7), -np.arange(1, 7)
        self.packet = dict(row=dict(state=values.tolist(), seq=23, time_s=1.5), scale=.001,
                           depth=np.ones((180, 320), np.uint16),
                           **{k: np.full((180, 320, 3), i, np.uint8)
                              for i, k in enumerate(("left", "hand", "right"), 1)})
        link = ("ip", "port", "push_port", "local_push_ip", "feedback_hz", "force_coordinate")
        self.rec = Mock(folder=root/"raw"/"example", cfg=dict(robot={k: self.cfg["robot"][k] for k in link}))
        self.rec.capture.return_value = self.packet
        self.rec.latest.return_value = self.packet["row"]
        self.rec.mark.return_value = 1.4
        self.factory = Mock(return_value=self.rec)
        self._module("front_capture.recorder", NS(Recorder=self.factory))
        self.policy = Mock()
        self.actions = np.zeros((50, 13), np.float32)
        self.policy.infer.return_value = dict(actions=self.actions)
        self._replace(field, "PolicyClient", Mock(return_value=self.policy))

    def _prepare(self, motion=False):
        (self.configs/"deployment.json").write_text(json.dumps(self.cfg), encoding="utf-8")
        if self.site is not None:
            (self.configs/"front.local.json").write_text(json.dumps(self.site), encoding="utf-8")
        device = field.Field(motion=motion)
        device.authorize()
        return device

    def _no_commands(self):
        for call in (self.arm.rm_movej, self.arm.rm_movej_canfd,
                     self.arm.rm_set_arm_slow_stop, self.arm.rm_set_gripper_position):
            call.assert_not_called()

    def test_platform_and_per_window_authorization(self):
        with patch.object(field.sys, "platform", "linux"), self.assertRaises(RuntimeError):
            field.Field()
        field.Field().authorize()
        with self.assertRaisesRegex(RuntimeError, "许可"):
            field.Field().open()
        self.factory.assert_not_called()
        self.sdk.RoboticArm.assert_not_called()
        field.PolicyClient.assert_not_called()

    def test_single_use_no_stale_authorization_or_handshake(self):
        f = self._prepare()
        f.open()
        f.infer(f.capture())
        with self.assertRaises(RuntimeError):
            f.open()
        f.close()
        self.assertFalse(f.connected)
        with self.assertRaises(RuntimeError):
            f.infer(self.packet)
        f.authorize()
        with self.assertRaises(RuntimeError):
            f.open()
        self.factory.assert_called_once()
        self.policy.connect.assert_called_once_with()
        self._no_commands()

    def test_precheck_wire_contract_and_no_motion_even_when_called_directly(self):
        self.site = None
        self.cfg["confirmations"].update(motion_limits=False, control_and_stop=False, gripper_mapping=False)
        f = self._prepare()
        f.open()
        self.assertIsNone(f.planner)
        self.assertFalse(f.robot.motion_enabled)
        self.assertFalse(f.robot.enable_realtime_push)
        self.sdk.RoboticArm.assert_called_once_with(self.sdk.rm_thread_mode_e.RM_DUAL_MODE_E)
        self.arm.rm_create_robot_arm.assert_called_once_with(self.cfg["robot"]["ip"], self.cfg["robot"]["port"])
        self.rec.open.assert_called_once_with()
        self.assertEqual(f.folder, self.rec.folder)
        self.assertEqual(f.latest(), self.packet["row"])
        self.assertEqual(f.mark("batch"), 1.4)
        self.rec.mark.assert_called_once_with("batch")
        field.PolicyClient.assert_called_once_with("ws://127.0.0.1:8000", timeout_s=10., checkpoint_step=135000)
        self.policy.connect.assert_not_called()
        self.assertIs(f.infer(f.capture()), self.actions)
        wire = self.policy.infer.call_args.args[0]
        self.assertEqual(set(wire), {"prompt", "observation.state", *IMAGE_KEYS})
        self.assertEqual(wire["prompt"], TASK_PROMPTS["pull_out_lu"])
        self.assertEqual(wire["observation.state"].shape, (56,))
        np.testing.assert_array_equal(wire["observation.state"], self.packet["row"]["state"])
        for i, key in enumerate(IMAGE_KEYS, 1):
            self.assertEqual(wire[key].shape, (224, 224, 3))
            self.assertTrue(np.all(wire[key][112, 112] == i))
        self.assertTrue(f.settings["confirmations"]["autodl_inference"])
        self.assertFalse(json.loads((self.configs/"deployment.json").read_text())["confirmations"]["autodl_inference"])
        for method, args in ((f.movej, (Q, 1)), (f.canfd, (Q,)), (f.grip, (200,)), (f.halt, ())):
            with self.subTest(method=method.__name__), self.assertRaises(RuntimeError):
                method(*args)
        f.close()
        self._no_commands()
        self.arm.rm_delete_robot_arm.assert_called_once_with()
        self.rec.close.assert_called_once_with()
        self.policy.close.assert_called_once_with()

    def test_motion_adapter_uses_verified_limits_and_ack(self):
        f = self._prepare(motion=True)
        f.open()
        self.assertEqual(f.inspect_idle(), Q)
        self.assertIsNotNone(f.planner)
        self.assertTrue(f.robot.motion_enabled)
        self.assertFalse(f.robot.enable_realtime_push)
        self.assertEqual(f.max_speed, 15)
        with self.assertRaises(RuntimeError):
            f.movej(Q, 16)
        self._no_commands()
        f.movej(Q, 2)
        self.arm.rm_movej.assert_called_once_with(Q, 2, 0, 0, 0)
        f.canfd(Q)
        self.arm.rm_movej_canfd.assert_called_once_with(Q, False, 0., 0, 0)
        f.grip(75)
        self.arm.rm_set_gripper_position.assert_called_once_with(75, False, 1)
        f.halt()
        self.arm.rm_set_arm_slow_stop.assert_called_once_with()
        f.close()

    def test_invalid_site_config_rejected_before_recorder(self):
        for group, key, value in (
                (self.cfg["policy"], "checkpoint_step", 30000),
                (self.cfg["policy"], "uri", "ws://example.invalid"),
                (self.cfg["confirmations"], "control_and_stop", False),
                (self.cfg["confirmations"], "camera_mapping", False),
                (self.cfg["robot"], "canfd_follow", True),
                (self.cfg["execution"], "stop_between_chunks", False),
                (self.site, "axes_verified", False), (self.site, "attended_motion_verified", False),
                (self.site, "max_translation_mm", 20), (self.site, "max_speed", True)):
            with self.subTest(key=key), patch.dict(group, {key: value}), self.assertRaises(ValueError):
                self._prepare(motion=True).open()
        self.factory.assert_not_called()
        self.sdk.RoboticArm.assert_not_called()

    def test_mismatched_feedback_device_never_connected(self):
        self.rec.cfg["robot"]["ip"] = "192.0.2.34"
        with self.assertRaisesRegex(ValueError, "同一台设备"):
            self._prepare().open()
        self.rec.open.assert_not_called()
        self.sdk.RoboticArm.assert_not_called()

    def test_pose_axis_and_limit_checks_before_policy(self):
        for i, reason in ((0, "位置"), (4, "姿态")):
            with self.subTest(axis=i):
                f = self._prepare(motion=True)
                self.state["pose"][i] += .01
                with self.assertRaisesRegex(RuntimeError, reason):
                    f.open()
                self.state["pose"][i] -= .01
                f.close()
        with patch.object(self.arm, "rm_get_joint_min_pos", lambda: (0, [-177]*7)):
            f = self._prepare()
            with self.assertRaisesRegex(ValueError, "限位"):
                f.open()
            f.close()
        self.site["axes"][1] = self.site["axes"][0]
        f = self._prepare(motion=True)
        with self.assertRaisesRegex(ValueError, "方向|正交"):
            f.open()
        f.close()
        self._no_commands()
        field.PolicyClient.assert_not_called()

    def test_inference_failure_never_automatically_replays(self):
        f = self._prepare()
        f.open()
        self.policy.infer.side_effect = [TimeoutError("offline"), dict(actions=self.actions)]
        with self.assertRaises(TimeoutError):
            f.infer(f.capture())
        self.policy.infer.assert_called_once()
        self.policy.close.assert_called_once()
        self.assertFalse(f.connected)
        self.assertIs(f.infer(f.capture()), self.actions)
        self.assertEqual(self.policy.connect.call_count, 2)
        f.close()
        self._no_commands()

    def test_cleanup_not_skipped_on_sdk_release_error(self):
        f = self._prepare()
        f.open()
        self.arm.rm_delete_robot_arm.return_value = -2
        with self.assertRaisesRegex(RuntimeError, "cleanup"):
            f.close()
        self.rec.close.assert_called_once()
        self.policy.close.assert_called_once()
        self._no_commands()

    def test_service_cleanup_error_is_reported(self):
        f = self._prepare()
        f.open()
        self.policy.close.return_value = dict(io_worker_finished=True, close_worker_finished=False)
        with self.assertRaisesRegex(RuntimeError, "关闭"):
            f.close()
        self.arm.rm_delete_robot_arm.assert_called_once_with()
        self.rec.close.assert_called_once()

    def test_alarm_or_unfinished_controller_plan_prevents_inference(self):
        with patch.object(self.arm, "rm_get_arm_current_trajectory",
                          lambda: dict(return_code=0, trajectory_type=2)):
            device = self._prepare()
            with self.assertRaisesRegex(RuntimeError, "轨迹"):
                device.open()
            device.close()
        self.state["err"] = dict(err=["4105"], err_len=1)
        device = self._prepare()
        with self.assertRaisesRegex(ValueError, "4105"):
            device.open()
        device.close()
        field.PolicyClient.assert_not_called()
        self._no_commands()
