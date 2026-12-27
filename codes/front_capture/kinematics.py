"""First-grasp geometry, without a live SDK handle or a command transport.

The flange origin is the reference point. The caller supplies the actual
installation's right / up / forward directions, expressed in the flange frame.
This module does not predict fingertip locations, contacts, or collision clearance.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from pinexp.design import require
from pinexp.v3.geometry import OfflineRM75, array, frame


TRANSLATIONS_MM = (5, 10, 50)
ROTATIONS_RAD = (.002, .005, .010)
# Display thresholds only. No change to execution or physical tolerances.
_DIRECTION_M = .0005
_ANGLE_RAD = .001
_GRIP_COUNTS = 5
# Numerical accuracy of the model inverse, not real-world precision.
_POSITION_M = .00002
_ROTATION_RAD = .0001


def _rot(k, angle):
    r = np.eye(3)
    i, j = (k + 1) % 3, (k + 2) % 3
    r[i, i] = r[j, j] = math.cos(angle)
    r[j, i], r[i, j] = math.sin(angle), -math.sin(angle)
    return r


def _angle(rotation):
    return math.acos(np.clip((np.trace(rotation) - 1) / 2, -1., 1.))


def _frame(value):
    t = frame(value)
    require(np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), rtol=0, atol=1e-6),
            "法兰旋转矩阵无效")
    return t


class RM75Backend:
    """RM75 with measured DH and zero tool offset, SDK algorithm process only.

    Seeding the vendor's general IK with the current joints does not guarantee
    continuity on this redundant arm. Solve locally from the previous waypoint,
    checking every iterate with the SDK FK. Never try another IK branch.
    """
    def __init__(self, dh):
        require(isinstance(dh, dict), "缺少当前 RM75 的 DH 参数")
        self._arm = OfflineRM75(np.eye(4), dh=dh)
        self._dh = tuple(np.asarray(self._arm.dh[key]) for key in ("d", "a", "alpha", "offset"))

    def fk(self, joints_deg):
        return self._arm.fk(joints_deg)

    def _jacobian(self, q, end):
        # Standard DH. A revolute joint acts around the preceding Z axis.
        d, a, alpha, offset = self._dh
        p, r = np.zeros(3), np.eye(3)
        axes, origins = [], []
        for i in range(7):
            origins.append(p)
            axes.append(r[:, 2])
            r = r @ _rot(2, math.radians(q[i] + offset[i]))
            p = p + r[:, 0] * a[i] + r[:, 2] * d[i]
            r = r @ _rot(0, math.radians(alpha[i]))
        return np.vstack((np.cross(axes, end - origins).T, np.asarray(axes).T))

    def ik(self, seed_deg, target):
        q = array(seed_deg, (7,), "逆解起点错误")
        target = _frame(target)
        for _ in range(12):
            actual = self.fk(q)
            dp = target[:3, 3] - actual[:3, 3]
            dr = target[:3, :3] @ actual[:3, :3].T
            theta = _angle(dr)
            require(theta < .05 and np.linalg.norm(dp) < .005, "超出局部逆解范围")
            if np.linalg.norm(dp) < 2e-6 and theta < 1e-5:
                return q
            # The spatial residual is small for adjacent waypoints. Solve in
            # metres and radians then convert the increment to joint degrees.
            skew = (dr - dr.T) / 2
            error = np.r_[dp, skew[2, 1], skew[0, 2], skew[1, 0]]
            j = self._jacobian(q, actual[:3, 3])
            step = np.rad2deg(j.T @ np.linalg.solve(j @ j.T + 1e-6 * np.eye(6), error))
            q += step / max(1., np.max(np.abs(step)) / .5)
        raise ValueError("局部逆解未收敛，未生成轨迹")


class DemoBackend:
    """Synthetic Cartesian fixture, never for robot planning.

    For repeatable UI exercises only, joints 1..3 scale by 5 mm/degree and
    4..6 are roll, pitch and yaw in degrees. Joint 7 is held constant.
    """
    def fk(self, joints_deg):
        q = array(joints_deg, (7,), "模拟关节错误")
        t = np.eye(4)
        t[:3, 3] = q[:3] * .005
        x, y, z = np.deg2rad(q[3:6])
        t[:3, :3] = _rot(2, z) @ _rot(1, y) @ _rot(0, x)
        return t

    def ik(self, seed_deg, target):
        q = array(seed_deg, (7,), "模拟起点错误")
        t = _frame(target)
        q[:3] = t[:3, 3] / .005
        pitch = math.asin(np.clip(-t[2, 0], -1., 1.))
        require(abs(math.cos(pitch)) > 1e-6, "模拟姿态奇异")
        xyz = np.rad2deg([math.atan2(t[2, 1], t[2, 2]), pitch, math.atan2(t[1, 0], t[0, 0])])
        q[3:6] += (xyz - q[3:6] + 180) % 360 - 180
        return q


def _trend(values, threshold, reversal_threshold=None):
    """Signed net trend and any reversal larger than the deadband."""
    rev = threshold if reversal_threshold is None else reversal_threshold
    rise = (values - np.minimum.accumulate(values)).max() > rev
    fall = (np.maximum.accumulate(values) - values).max() > rev
    delta = values[-1] - values[0]
    return int(delta > threshold) - int(delta < -threshold), bool(rise and fall)


class Planner:
    """Pure geometry for a single fresh observation and one explicit intent.

    axes[:, 0:3] are the unit right, up and forward vectors in flange
    coordinates. These three display labels need not form a right-handed basis.
    Rotation controls always use the real flange Rx/Ry/Rz, right-handed.
    limits is the deployment execution dict. No defaults for joint bounds.
    """
    def __init__(self, backend, axes, limits):
        self.backend = backend
        self.axes = array(axes, (3, 3), "需要明确指定夹爪右、上、前方向")
        require(np.allclose(self.axes.T @ self.axes, np.eye(3), rtol=0, atol=1e-6),
                "夹爪方向需要相互正交的单位向量")
        self.axes.setflags(write=False)
        self.low = array(limits.get("joint_min_deg"), (7,), "缺少关节下限")
        self.high = array(limits.get("joint_max_deg"), (7,), "缺少关节上限")
        step = limits.get("max_joint_step_deg", 1.)
        require(np.all(self.low < self.high) and type(step) in (int, float)
                and math.isfinite(step) and step > 0, "关节限位或步幅无效")
        self.step = min(step, 1.)

    def _check(self, q):
        require(np.all((q >= self.low) & (q <= self.high)), "关节超出限位")

    def _state(self, current):
        state = array(current, (56,), "需要当前 56 维反馈")
        self._check(state[:7])
        require(0 <= state[7] <= 1000, "夹爪开度反馈无效")
        return state

    def describe(self, current, actions):
        """Describe the provided SFT horizon only. No control decision here."""
        state = self._state(current)
        raw = np.asarray(actions)
        require(raw.ndim == 2 and 1 <= len(raw) <= 50, "预测长度错误")
        a = array(raw, (len(raw), 13), "预测动作格式错误")
        require(not a[:, 8:].any(), "预测保留通道非零")
        self._check(a[:, :7])
        poses = np.stack([_frame(self.backend.fk(q)) for q in np.vstack((state[:7], a[:, :7]))])
        r0 = poses[0, :3, :3]
        # All projected points use the same basis, including after a turn.
        local = (poses[:, :3, 3] - poses[0, :3, 3]) @ r0 @ self.axes
        # Avoid calling sub-millimetre wiggles on a secondary axis a reversal
        # of the entire motion. Short returns remain visible on a short move.
        peak = np.max(np.abs(local))
        text = ""
        reverse = False
        for i, pos, neg in ((1, "上", "下"), (0, "右", "左"), (2, "前", "后")):
            trend, rev = _trend(local[:, i], max(_DIRECTION_M, .15*peak), max(.001, .5*peak))
            text += pos if trend > 0 else neg if trend < 0 else ""
            reverse |= rev
        turning = any(_angle(r0.T @ p[:3, :3]) > _ANGLE_RAD for p in poses[1:])
        if reverse:
            text = text + "（有折返）" if text else "平移有折返"
        if turning:
            text = text + "并转腕" if text else "仅转腕"
        grip, rev = _trend(np.r_[state[7], a[:, 7]], _GRIP_COUNTS)
        grip_text = "开合有反向" if rev else "张开" if grip > 0 else "闭合" if grip < 0 else "保持"
        return "预测：" + (text or "法兰基本不动") + "，夹爪" + grip_text

    def plan(self, current, kind, axis, amount):
        """Return geometric (N,7) absolute degree waypoints, excluding start.

        Translation amounts are signed millimetres, rotations signed radians.
        This is not a timed trajectory. The owner must validate time, speed,
        feedback, site clearance, and authority before any actual execution.
        """
        state = self._state(current)
        require(kind in ("translate", "rotate") and axis in ("X", "Y", "Z"),
                "只接受单轴平移或姿态调整")
        translating = kind == "translate"
        options = TRANSLATIONS_MM if translating else ROTATIONS_RAD
        require(isinstance(amount, Real) and not isinstance(amount, bool)
                and abs(amount) in options, "请使用界面指定步长")
        k = "XYZ".index(axis)
        seed = state[:7]
        start = _frame(self.backend.fk(seed))
        n = math.ceil(abs(amount) / (1 if translating else .002))
        path = []

        def pose(frac):
            desired = start.copy()
            if translating:
                desired[:3, 3] += (start[:3, :3] @ self.axes[:, k]) * (amount * frac / 1000)
            else:
                desired[:3, :3] = start[:3, :3] @ _rot(k, amount * frac)
            return desired

        def solve(prev, left, right, depth=0):
            target = pose(right)
            q = array(self.backend.ik(prev.copy(), target.copy()), (7,), "逆解关节无效")
            self._check(q)
            jump = np.max(np.abs(q - prev))
            if jump > self.step:
                # Subdivide the Cartesian increment only. Never smooth an IK
                # branch jump by interpolating between unrelated solutions.
                require(depth < 4 and jump <= 2., "逆解关节跳变过大，未生成轨迹")
                mid = (left + right) / 2
                return solve(solve(prev, left, mid, depth + 1), mid, right, depth + 1)
            actual = _frame(self.backend.fk(q))
            require(np.linalg.norm(actual[:3, 3] - target[:3, 3]) <= _POSITION_M and
                    _angle(actual[:3, :3].T @ target[:3, :3]) <= _ROTATION_RAD,
                    "逆解未通过法兰正解复核")
            path.append(q)
            return q

        for i in range(n):
            seed = solve(seed, i / n, (i + 1) / n)
        return np.stack(path)
