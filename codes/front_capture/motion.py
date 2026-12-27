"""Sole dispatch owner. Hand-over never queues another command or replays a block."""
from __future__ import annotations

from time import perf_counter as now, sleep

import numpy as np

from client.coordinated import CoordinatedBlock
from client.execution import ExecutionConfig
from client.robot_io import RobotSnapshot, PlusStatus
from jog_capture_v2.preflight import check_sample
from .recorder import RetryFrame


SHORT = 6
TOLERANCE = 5


class Wait(Exception):
    """Recoverable before dispatch. Keep recording, require another operator intent."""


class Stopped(Exception):
    """This trial has no more motion."""


def snapshot(row):
    grip = PlusStatus(row['system'],row['dof_state'],row['dof_error'],row['online_code'])
    return RobotSnapshot(row['state'],row['time_s'],row['seq'],grip,row['arm_mode'],
                         row.get('grip_idle_since'))


def close_pose(a, b, tol=.12):
    return max(abs(np.asarray(a[:7])-b[:7])) <= tol


def quiet(row, after):
    start = row['guard']['idle_since_s']
    return (start is not None and row['time_s'] - max(after, start) >= .10
            and row['arm_mode'] == 0 and row['dof_state'] == 2
            and not any(row['state'][19:26]) and row['state'][32] == 0)


class _OpeningFeedback:
    """For this collector only. An ACK still needs fresh, stable position feedback."""
    def __init__(self, target, returned):
        self.target = target
        self.since = self.last = None
        self.after = returned

    def settled(self, state, actual):
        if state.received_at_s <= self.after:
            return False
        self.after = state.received_at_s
        if (state.plus_status.dof_state != 2 or state.raw_state[32] != 0
                or abs(actual-self.target) > TOLERANCE):
            self.since = None
            return False
        if self.since is None or self.last != (actual,state.grip_idle_since):
            self.since = self.after
            self.last = (actual,state.grip_idle_since)
        return self.after - self.since >= .04


class AssistedBlock(CoordinatedBlock):
    """Use the five-count setting only here. Never modify the SFT deployment."""
    def _merge_reason(self, step, actual, state):
        if (step.send and state.plus_status.dof_state==2 and state.raw_state[32]==0
                and abs(step.target-actual)<=TOLERANCE):
            return 'already_within_five_counts'
        return None

    def acknowledged(self, sent, now):
        super().acknowledged(sent, now)
        self.position_report = _OpeningFeedback(sent, now)


class Motion:
    """No command pipe. At most one non-blended move or one streaming tick in flight."""

    def __init__(self, device, stop, takeover, monitor):
        self.d, self.stop, self.takeover, self.monitor = device, stop, takeover, monitor
        self.limits = device.settings['execution']
        self.calls = []
        self.arm_pending = False
        self.active = False
        self.trip = None

    def poll(self):
        if self.stop.is_set():
            raise Stopped("已请求停止，已发夹爪设置不可撤回")
        self.monitor()

    def sample(self):
        self.poll()
        row = self.d.latest()
        check_sample(row, now(), idle=False)
        g = row['guard']
        if row['dof_state'] == 3 or g.get('force_seq') is not None:
            raise Stopped('夹爪报告力停，保留接触记录，需现场核实')
        if self.active and self.trip != g['trips']:
            raise Stopped('执行期反馈中断或设备状态异常')
        q = np.asarray(row['state'][:7])
        if (q < self.limits['joint_min_deg']).any() or (q > self.limits['joint_max_deg']).any():
            raise Stopped('实测关节超限')
        return row

    def settle(self, after, *, target=None, grip=None, timeout=4., initial=None):
        """Elapsed time alone can never count as a settled actuator."""
        deadline = now()+timeout
        while now() < deadline:
            try:
                row = self.sample()
            except RetryFrame:
                if self.active:
                    raise Stopped("执行中缺少有效反馈")
                sleep(.01)
                continue
            x = row['state']
            if target is not None:
                if row['arm_mode'] not in (0,2) or x[7] != initial[7] or row['dof_state'] != 2:
                    raise Stopped('步进时夹爪或运动模式异常')
                lo, hi = np.minimum(initial[:7],target), np.maximum(initial[:7],target)
                if np.any(x[:7] < lo-.5) or np.any(x[:7] > hi+.5):
                    raise Stopped("实测关节偏离当前步进段")
            # Only a standalone aperture command has a fixed arm pose. At a
            # mid-block handover the last streamed arm target can still settle.
            if grip is not None and initial is not None and (
                    row['arm_mode'] != 0 or not close_pose(x,initial)):
                raise Stopped("夹爪动作期间机械臂姿态变化")
            # A very small target may lie in the old endpoint's tolerance.
            # A fresh quiet interval without directional progress does not suffice.
            if target is not None:
                delta = target-np.asarray(initial[:7])
                if np.dot(np.asarray(x[:7])-initial[:7],delta)<.5*np.dot(delta,delta):
                    sleep(.009)
                    continue
            if (quiet(row, after) and (target is None or close_pose(x, target,.08))
                    and (grip is None or abs(x[7]-grip) <= TOLERANCE)):
                return row
            sleep(.009)
        if self.active:
            raise Stopped('未核实动作到位及连续静止，保留记录并锁定后续动作')
        raise Wait("尚未确认停稳，保留记录。待反馈恢复后再刷新")

    def verified(self, after=0.):
        self.settle(after)
        q = self.d.inspect_idle()
        row = self.sample()
        if not quiet(row,after) or not close_pose(q, row['state']):
            raise Wait('控制器和实时反馈还未同时确认停稳，请稍后刷新')
        return row

    def begin(self, row):
        self.calls = []
        self.trip = row['guard']['trips']
        self.active = False

    def call(self, kind, before, target, *, speed=None, point=None, interruptible=False):
        if not self.d.motion:
            raise Stopped("无动作模式")
        arm = kind != 'grip'
        value = np.asarray(target,np.float32).tolist() if arm else int(target)
        meta = dict(kind=kind, target=value, speed=speed, point=point,
                    feedback_seq=before['seq'], feedback_s=before['time_s'],
                    measured=before['state'][:8])
        self.poll()
        if interruptible and self.takeover.is_set():
            return False
        if now()-before['time_s'] > self.limits['max_state_age_s']:
            raise Stopped('下发前反馈已过期')
        if before['guard']['trips']!=self.trip:
            raise Stopped('状态自本次选择后发生变化')
        self.calls.append(meta)
        self.active = True
        self.arm_pending |= arm
        meta['called_s'] = now()
        try:
            if kind == 'movej':
                self.d.movej(np.asarray(value),speed)
            elif kind == 'canfd':
                self.d.canfd(np.asarray(value))
            else:
                self.d.grip(value)
            meta['ack'] = True
        except BaseException as exc:
            meta.update(ack=False,error=str(exc))
            raise
        finally:
            meta['returned_s'] = now()
        return True

    def abort(self):
        # A failed SDK call may already have moved the arm. Do not repeat it.
        if self.arm_pending:
            self.arm_pending = False
            stop = dict(kind='slow_stop', called_s=now())
            self.calls.append(stop)
            try:
                self.d.halt()
                stop['ack'] = True
            except BaseException as exc:
                stop.update(ack=False,error=str(exc))
                raise
            finally:
                stop['returned_s'] = now()

    def finish(self, after):
        row = self.verified(after)
        self.arm_pending = self.active = False
        return row

    def manual(self, row, path, speed):
        cur = row
        for i,q in enumerate(path):
            if not close_pose(cur['state'], q, self.limits['max_joint_step_deg']):
                raise Stopped('当前关节离下一步过远')
            self.call('movej', cur, q, speed=speed,point=i)
            stamp = now()
            # A still packet preceding a delayed SDK movement is not an arrival.
            cur = self.settle(stamp, target=q, initial=cur['state'])
            if not close_pose(self.d.inspect_idle(), q,.10):
                raise Stopped('步进后控制器尚未到位')
            cur = self.sample()
            if not quiet(cur,stamp) or not close_pose(cur['state'],q,.10):
                raise Stopped('步进结束实测位置变化')
            self.arm_pending = False
        self.active = False
        return cur

    def set_grip(self, row, target):
        if abs(row['state'][7]-target) <= TOLERANCE:
            return row
        self.call('grip', row, target)
        stamp = now()
        self.settle(stamp, grip=target, initial=row['state'], timeout=6.)
        end = self.finish(stamp)
        if abs(end['state'][7]-target)>TOLERANCE:
            raise Stopped('稳定开度偏离目标')
        return end

    def play(self, observed, row, actions, *, coarse):
        """Use the original synchronous interpolation and tracking checks.

        Only the selected prefix can run. A takeover retires the unsent tail.
        A single native call is non-cancellable. No other thread can send.
        """
        steps = 50 if coarse else SHORT
        cfg = ExecutionConfig.from_mapping(dict(self.limits,execute_steps=steps))
        a = actions.copy()
        if not coarse:
            a[:,7] = row['state'][7]
        sync = AssistedBlock(a, snapshot(observed), snapshot(row), cfg, now(),
                                merge_one_count=True)
        next_s = now()
        period = 1/cfg.command_hz
        while True:
            if coarse and self.takeover.is_set():
                break
            if self.stop.wait(max(0., next_s-now())):
                raise Stopped("收到停止请求")
            r = self.sample()
            live = snapshot(r)
            tick = now()
            if tick > next_s + cfg.max_command_lag_s:
                raise Stopped("控制周期超时")
            history = ()
            if sync.endpoint is not None:
                history = (snapshot(item) for item in r['guard'].get('recent',()))
            q, step = sync.next_target(live,tick,history)
            if q is None:
                break
            if not self.call('canfd',r,q,point=sync.index,interruptible=coarse):
                break
            if now()-tick > cfg.max_command_lag_s:
                raise Stopped('关节调用未在控制周期允许的延迟内返回')
            sync.joint_returned(now(),live)
            if step is not None and step.send:
                if not self.call('grip',self.sample(),step.target,point=step.index,interruptible=coarse):
                    break
                sync.acknowledged(step.target,now())
            # No catch-up bursts after a slow settings ACK.
            next_s = max(tick + period, now())
        # No further data are sent. Require a new idle interval and no controller plan.
        pending = None
        if sync.grip_ack_s is not None:
            pending = sync.grip_requested.target
            # The first idle packet can still report the OLD opening. Wait for
            # the already acknowledged setting, never send it a second time.
            self.settle(sync.grip_ack_s, grip=pending, timeout=4.)
        end = self.finish(now())
        if pending is not None and abs(end['state'][7] - pending) > TOLERANCE:
            raise Stopped('交接时夹爪设置尚未核实，禁止继续下发')
        if not (coarse and self.takeover.is_set()) and not close_pose(
                end['state'], a[steps-1], min(cfg.max_joint_step_deg,cfg.max_joint_speed_deg_s/cfg.command_hz)):
            raise Stopped("段末停稳后位置偏离目标")
        return end
