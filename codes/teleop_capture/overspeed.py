"""A single operator-requested system-error clear, exclusively for a residual 4105.

The controller has no atomic compare-and-clear. Its only mutating call here is
rm_clear_system_err. Never use a saved alarm, GUI string or a previous session.
"""
import time

ALARM = {"err_len": 1, "err": ["4105"]}
NORMAL = ({"err_len": 1, "err": ["0"]}, {"err_len": 0, "err": []})
MAX_AGE = 0.10
STILL_S = 0.50
REQUEST_TTL = 0.80


class StationaryWindow:
    """Called under Telemetry's lock. Any interruption invalidates a held gesture."""
    def __init__(self):
        self.first = self.last = self.token = self.normal_since = None
        self.used = False

    def update(self, stamp, seq, *, alarm=False, normal=False):
        gap = self.last is None or not 0 < stamp - self.last <= MAX_AGE
        self.last = stamp
        if gap or not alarm:
            self.first = self.token = None
        if alarm and self.first is None:
            self.first, self.token = stamp, seq
        if gap or not normal:
            self.normal_since = None
        if normal and self.normal_since is None:
            self.normal_since = stamp

    def offer(self, now):
        if (not self.used and self.first is not None and self.last - self.first >= STILL_S
                and 0 <= now - self.last <= MAX_AGE):
            return self.token

    def recovered(self, after, now):
        return (self.normal_since is not None and self.normal_since >= after
                and self.last - self.normal_since >= 0.20 and 0 <= now - self.last <= MAX_AGE)


def stationary(meta, state):
    # The UDP subscription expressly requests mode and velocity. No stopped,
    # paused, teach/drag, moving or unknown mode is eligible.
    return (meta["arm_mode"] == 0 and meta["dof_state"] in (2, 3)
            and state[19:26] == [0.0]*7 and state[32] == 0.0)


def _check_controller(robot, expected):
    trajectory = robot.rm_get_arm_current_trajectory()
    if trajectory.get("return_code") != 0 or trajectory.get("trajectory_type") != 0:
        raise RuntimeError("无法确认没有在执行的轨迹")
    rc, status = robot.rm_get_arm_all_state()
    if (rc != 0 or status.get("joint_err_code") != [0]*7 or status.get("joint_en_flag") != [1]*7
            or status.get("err") not in expected):
        raise RuntimeError("控制器或关节报警状态不符，需在示教器核对")
    rc, state = robot.rm_get_current_arm_state()
    if rc != 0 or state.get("err") not in expected:
        raise RuntimeError("主控报警复查不一致")
    return state["err"]


def clear_once(robot, token, deadline, *, command_allowed, recovered):
    """Validate again on the receiver thread. No retry, resume, enable or motion."""
    result = dict(ok=False, sent=False)
    try:
        if type(token) is not int or token < 1 or not 0 < deadline-time.perf_counter() <= REQUEST_TTL:
            raise RuntimeError("请求过期")
        if not command_allowed(token, False):
            raise RuntimeError("当前没有可处理的静止 4105")
        result["before"] = _check_controller(robot, (ALARM,))
        if time.perf_counter() >= deadline or not command_allowed(token, True):
            raise RuntimeError("现场状态已变化或请求过期")
        result["sent"] = True
        sent_at = time.perf_counter()
        rc = robot.rm_clear_system_err()
        result["return_code"] = rc
        if type(rc) is not int or rc != 0:
            raise RuntimeError(f"系统清错返回 {rc}")
        until = time.perf_counter() + 1.2
        while not recovered(sent_at):
            if time.perf_counter() >= until:
                raise RuntimeError("未收到持续正常的静止反馈")
            time.sleep(.02)
        result["after"] = _check_controller(robot, NORMAL)
        if not recovered(sent_at):
            raise RuntimeError("复核期间反馈再次变化")
        result.update(ok=True, message="4105 已清除，已复核主控与实时反馈。仍为预录，请按现场规程核对后再开始。")
    except Exception as exc:
        prefix = "已尝试清错，结果未确认，不会重发。" if result["sent"] else "未发清错指令。"
        result["message"] = prefix + str(exc)[:140]
    return result
