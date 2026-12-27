"""RM75 单次步进前的只读核验。调用者提供已有连接及 Telemetry.latest() 的包。

这里不导入 SDK，不建连接，不执行写入或重试。单包静止只表示该次读数，
连续静止、授权有效期和动作前复查由调用者负责。
"""
from __future__ import annotations

import math


# 复用 teleop_capture/overspeed.py 的单包时效，以及 telemetry.py 的无报警格式。
MAX_AGE_S = 0.100
_NORMAL = ({"err_len": 1, "err": ["0"]}, {"err_len": 0, "err": []})


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def _code(x, expected=0):
    return type(x) is int and x == expected


def _vector(value, size, label):
    _require(isinstance(value, (list, tuple)) and len(value) == size and all(map(_number, value)),
             f"{label}必须含 {size} 个有限数值")
    return [float(v) for v in value]


def _no_alarm(err):
    _require(isinstance(err, dict) and type(err.get("err_len")) is int and err in _NORMAL,
             f"主控报警或错误状态缺失 {err!r}")


def _read(fn, label, *, trajectory=False):
    # 轨迹接口直接返回字典，其余接口返回 (状态码, 值)。
    try:
        result = fn()
    except Exception as exc:
        raise ValueError(f"{label}读取异常 {exc}") from exc
    if trajectory:
        _require(isinstance(result, dict), "轨迹读回格式错误")
        code, value = result.get("return_code"), result
    else:
        _require(isinstance(result, (tuple, list)) and len(result) == 2, f"{label}读回格式错误")
        code, value = result
    _require(_code(code), f"{label}读取失败，返回码 {code!r}")
    return value


def _frame(fn, names, label):
    frame = _read(fn, label)
    _require(isinstance(frame, dict) and frame.get("name") in names,
             f"{label}必须为 {' 或 '.join(names)}")
    # rm_frame_t 的 x/y/z 是负载质心，坐标系偏移取六维 pose。
    pose = _vector(frame.get("pose"), 6, label + "偏移")
    _require(not any(pose), f"{label}存在非零偏移")
    return frame["name"], pose


def inspect_idle(robot):
    """逐次读回坐标系、规划和当前位置。pose 用 m/rad，joint 沿用 SDK 度。"""
    work, work_pose = _frame(lambda: robot.rm_get_current_work_frame(), ("World", "Base"), "工作坐标系")
    tool, tool_pose = _frame(lambda: robot.rm_get_current_tool_frame(), ("Arm_Tip",), "工具坐标系")
    teach = _read(lambda: robot.rm_get_teach_frame(), "示教参考系")
    _require(_code(teach), "示教参考系未确认使用工作坐标系")
    plan = _read(lambda: robot.rm_get_arm_current_trajectory(), "轨迹规划", trajectory=True)
    _require(_code(plan.get("trajectory_type")), "有在执行的轨迹或规划状态不明")
    state = _read(lambda: robot.rm_get_current_arm_state(), "机械臂状态")
    _require(isinstance(state, dict), "机械臂状态读回格式错误")
    _no_alarm(state.get("err"))
    return dict(work=work, work_pose=work_pose, tool=tool, tool_pose=tool_pose,
                teach_frame=teach, trajectory_type=plan["trajectory_type"], err=state["err"],
                pose=_vector(state.get("pose"), 6, "末端位姿"),
                joint=_vector(state.get("joint"), 7, "当前关节角"))


def inspect_device(robot):
    """由调用者在授权时只读核验设备。ID、软件版本、力传感器型号仅作记录。"""
    info = _read(lambda: robot.rm_get_robot_info(), "机械臂型号")
    _require(isinstance(info, dict) and info.get("arm_model") == "RM_75"
             and _code(info.get("arm_dof"), 7), "未确认七轴 RM75")
    run = _read(lambda: robot.rm_get_arm_run_mode(), "真机运行模式")
    _require(_code(run, 1), "机械臂未处于真机模式")
    mode = _read(lambda: robot.rm_get_rm_plus_mode(), "RM+ 协议")
    # 本机 SDK 的 rm_get_rm_plus_mode 返回已启用协议的波特率，0 表示禁用。
    _require(type(mode) is int and mode in (9600, 115200, 256000, 460800),
             "RM+ 协议未开启或波特率无法识别")
    tool = _read(lambda: robot.rm_get_rm_plus_base_info(), "末端设备")
    _require(isinstance(tool, dict) and tool.get("manu") == "ZX" and _code(tool.get("type"), 1)
             and _code(tool.get("dof"), 1), "未确认 ZX 单自由度两指夹爪")
    fields = ("manu", "type", "dof", "id", "sv")
    return dict(robot=dict(info), run_mode=run,
                tool=dict(mode=mode, **{k: tool[k] for k in fields if k in tool}))


def check_sample(row, now, *, idle=True):
    """验证同一台主机 perf_counter 时间上的原始有效 UDP 反馈。

    来源 IP 由 Telemetry._decode 按本次连接配置校验。idle=False 只用于过程记录，
    包括真实力停读数，不能据此判定静止或发起下一步。
    """
    _require(type(idle) is bool, "必须明确是否要求静止")
    _require(isinstance(row, dict) and "error" not in row and not row.get("_rejected"),
             "无有效 UDP 反馈或反馈已被拒收")
    stamp = row.get("time_s")
    _require(_number(now) and _number(stamp) and 0 <= stamp <= now <= stamp + MAX_AGE_S,
             "反馈过期或收包时间异常")
    _require(type(row.get("seq")) is int and row["seq"] > 0, "无有效反馈序号")
    for key, label in (("packet_code", "反馈解析"), ("force_coordinate", "力传感器坐标系"),
                       ("online_code", "夹爪在线状态"), ("system", "夹爪系统状态"),
                       ("dof_error", "夹爪自由度状态")):
        _require(_code(row.get(key)), f"{label}异常或缺失 {row.get(key)!r}")
    _no_alarm(row.get("arm_errors"))
    errors, enabled = row.get("joint_errors"), row.get("joint_enabled")
    _require(isinstance(errors, list) and len(errors) == 7 and all(map(_code, errors)),
             "关节报警或状态缺失")
    _require(isinstance(enabled, list) and len(enabled) == 7 and all(x is True for x in enabled),
             "关节未全部使能或状态缺失")
    data = _vector(row.get("state"), 56, "实测反馈")
    _require(0 <= data[7] <= 1000, "夹爪位置超出原始读数范围")
    mode, grip = row.get("arm_mode"), row.get("dof_state")
    # 本机 rm_udp_arm_current_status_e 中 9、10、11 分别是急停、缓停、暂停。
    _require(type(mode) is int and 0 <= mode <= 17 and mode not in (9, 10, 11),
             f"机械臂停机、暂停或状态不明 {mode!r}")
    _require(type(grip) is int and grip in (0, 1, 2, 3), "未知夹爪状态")
    if idle:
        _require(mode == 0 and not any(data[19:26]), "未确认机械臂空闲且七轴静止")
        _require(grip != 3, "夹爪处于力停状态")
        _require(grip == 2 and data[32] == 0, "未确认夹爪静止")
