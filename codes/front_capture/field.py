"""Real Windows adapters. Explicit connect only. No writes during static checks."""
from __future__ import annotations

import json
import sys

import numpy as np

from . import DEPLOY
from .kinematics import Planner, RM75Backend
from client.coordinated import verify_probe_tool
from client.observation import preprocess_observation
from client.policy_client import PolicyClient
from client.robot_io import RM75Robot
from client.settings import load_settings, validate_hardware_config
from jog_capture_v2.preflight import inspect_device, _frame, _read, _no_alarm, _vector
from shared.contract import TASK_PROMPTS


def request(packet):
    return preprocess_observation({
        'prompt': TASK_PROMPTS['pull_out_lu'],
        'observation.state': packet['row']['state'],
        **{'observation.images.' + key + '_camera': packet[key] for key in ('hand','left','right')}})


def site_settings(motion):
    cfg = load_settings(DEPLOY/'configs/deployment.json')
    if cfg['policy']['checkpoint_step'] != 135000 or cfg['policy']['uri'] != 'ws://127.0.0.1:8000':
        raise ValueError('只使用已核实的本地转发及 135000 步模型')
    validate_hardware_config(cfg, motion=False, inference=False)
    path = DEPLOY/'configs/front.local.json'
    local = json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else {}
    if motion:
        if (local.get('axes_verified') is not True or local.get('axes') is None or
                local.get('attended_motion_verified') is not True):
            raise ValueError('须先核对夹爪方向和现场试运行条件。可先打开无动作预检。')
        if type(local.get('max_speed')) is not int or not 1 <= local['max_speed'] <= 100:
            raise ValueError('未设置人工步进速度上限')
        if local.get('max_translation_mm') not in (5, 10, 50):
            raise ValueError('未设置已核对的平移档位上限')
        r = cfg['robot']
        if (r.get('canfd_follow') is not False or r.get('canfd_expand') != 0 or
                r.get('canfd_trajectory_mode') != 0 or r.get('canfd_radio') != 0 or
                cfg['execution'].get('stop_between_chunks') is not True):
            raise ValueError('关节控制配置与原采集链不符')
    return cfg, local


class Field:
    simulated = False

    def __init__(self, motion=False):
        if sys.platform != 'win32':
            raise RuntimeError('现场模式须使用 Windows 采集环境')
        self.motion = motion
        self.mode = '现场 · 本人启动' if motion else '现场 · 无动作预检'
        self.robot = self.source = self.planner = self.policy = self.folder = None
        self.geometry = None
        self.max_speed = 2
        self.connected = self.used = self.closed = False

    def authorize(self):
        # Set only by this window's explicit connection dialog, per instance.
        self.authorized = True

    def open(self):
        from .recorder import Recorder
        if not getattr(self,'authorized',False):
            raise RuntimeError('当前窗口未获得本人连接与模型推理许可')
        if self.used or self.closed:
            raise RuntimeError('采集会话不可重复使用')
        self.used = True
        self.authorized = False
        self.settings, site = site_settings(self.motion)
        # This is a per-session confirmation, not a deployment file edit.
        self.settings['confirmations']['autodl_inference'] = True
        validate_hardware_config(self.settings, motion=self.motion)
        self.site = site
        cfg = self.settings
        self.source = Recorder()
        self.folder = self.source.folder
        if any(cfg['robot'][k] != v for k,v in self.source.cfg['robot'].items()):
            raise ValueError('采集与控制必须使用同一台设备')
        self.source.open()
        self.robot = RM75Robot(dict(cfg['robot'], gripper_setting_ack=True),
                               motion_enabled=self.motion, enable_realtime_push=False,
                               sdk_thread_mode='dual')
        self.robot.connect()
        arm = self.robot.robot
        identity = inspect_device(arm)
        verify_probe_tool(identity['tool'])
        dh = _read(arm.rm_get_DH_data, 'DH')
        limits = cfg['execution']
        for key, fn in [('joint_min_deg', arm.rm_get_joint_min_pos), ('joint_max_deg', arm.rm_get_joint_max_pos)]:
            if not np.array_equal(limits[key], _read(fn, key)):
                raise ValueError('实际关节限位与配置不符')
        speeds = np.array(_vector(_read(arm.rm_get_joint_max_speed,'速度'),7,'关节速度'))
        if min(speeds) <= 0:
            raise ValueError('关节速度上限错误')
        if self.motion:
            self.max_speed = min(site['max_speed'], int(100*limits['max_joint_speed_deg_s']/max(speeds)))
            if self.max_speed < 1:
                raise ValueError('未确认规划速度范围')
        self.geometry = dict(dh=dh, device=identity, axes=site.get('axes'),
                             axes_verified=site.get('axes_verified') is True,
                             max_speed=self.max_speed, max_translation_mm=site.get('max_translation_mm'),
                             collision=_read(arm.rm_get_collision_stage, '碰撞防护'),
                             self_collision=_read(arm.rm_get_self_collision_enable, '自碰撞防护'))
        self.backend = RM75Backend(dh)
        if self.geometry['axes_verified']:
            self.planner = Planner(self.backend, site['axes'], limits)
        self.inspect_idle()
        p = cfg['policy']
        self.policy = PolicyClient(p['uri'], timeout_s=p['transport_timeout_s'],
                                   checkpoint_step=p['checkpoint_step'])

    def inspect_idle(self):
        arm = self.robot.robot
        _frame(arm.rm_get_current_work_frame, ('World','Base'), '工作坐标')
        _frame(arm.rm_get_current_tool_frame, ('Arm_Tip',), '工具坐标')
        if _read(arm.rm_get_arm_current_trajectory, '轨迹', trajectory=True)['trajectory_type'] != 0:
            raise RuntimeError('控制器仍有未完轨迹')
        state = _read(arm.rm_get_current_arm_state, '状态')
        _no_alarm(state['err'])
        q = _vector(state['joint'],7,'当前关节')
        pose = _vector(state['pose'],6,'当前法兰')
        fk = self.backend.fk(q)
        rx,ry,rz = pose[3:]
        from .kinematics import _rot
        r = _rot(2,rz) @ _rot(1,ry) @ _rot(0,rx)
        if np.linalg.norm(r - fk[:3,:3]) > .005:
            raise RuntimeError('实测法兰姿态和 SDK 正解不一致')
        if np.linalg.norm(fk[:3,3]-pose[:3]) > .001:
            raise RuntimeError('实测法兰位置和 SDK 正解不一致')
        return q

    def capture(self):
        return self.source.capture()

    def latest(self):
        return self.source.latest()

    def mark(self, batch):
        return self.source.mark(batch)

    def infer(self, packet):
        if self.closed:
            raise RuntimeError("本次会话已结束")
        if not self.connected:
            self.policy.connect()  # handshake checks checkpoint, protocol and task mapping
            self.connected = True
        try:
            result = self.policy.infer(request(packet))
            if self.motion:
                validate_hardware_config(self.settings, motion=True)
            return result['actions']
        except Exception:
            self.connected = False
            self.policy.close()
            raise

    def canfd(self, q):
        self.robot.command_joints(q)

    def movej(self, q, speed):
        if not self.motion or not 1 <= speed <= self.max_speed:
            raise RuntimeError('未授权步进或速度超限')
        rc = self.robot.robot.rm_movej(np.asarray(q, np.float32).tolist(), speed, 0, 0, 0)
        self.robot._check_ret(rc, 'rm_movej')

    def grip(self, target):
        if self.robot.command_gripper(target) != target:
            raise RuntimeError('夹爪实发与请求不符')

    def halt(self):
        self.robot.stop_arm('slow_stop')

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.authorized = self.connected = False
        errors = []
        for device in (self.robot, self.source, self.policy):
            if device is None:
                continue
            try:
                report = device.close()
                if isinstance(report, dict) and (report.get("io_worker_finished") is False or
                        report.get("close_worker_finished") is False or report.get("errors")):
                    raise RuntimeError('服务连接关闭待核实')
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            raise RuntimeError(' / '.join(errors))

    def discard(self, folder):
        from .recorder import discard
        return discard(folder)

    def restore(self, deleted):
        from .recorder import restore
        return restore(deleted)
