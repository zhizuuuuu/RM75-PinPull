"""RM75 recorder. UDP reporting plus an explicit manual 4105 request. No motion API."""
from __future__ import annotations

import copy
import importlib
import json
import math
from pathlib import Path
import queue
import socket
import threading
import time
import overspeed


# SDK initialization and the C callback are process-global. Keep the last
# callback alive until it is replaced, even after the Python session closes.
_sdk_lock = threading.Lock()
_initialized = None
_registered_callback = None


def _new_robot(sdk):
    global _initialized
    if _initialized is sdk:
        return sdk.RoboticArm()
    robot = sdk.RoboticArm(sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E)
    _initialized = sdk
    return robot


def _check(rc, operation):
    if type(rc) is not int or rc != 0:
        raise RuntimeError(f"{operation} returned {rc!r}")


def _read(method):
    rc, value = method()
    _check(rc, method.__name__)
    return value


def _number(value):
    if type(value) is not int:
        raise ValueError(f"Invalid status code {value!r}")
    return value


def describe_invalid(meta, fallback):
    """Prefer actual controller codes over a generic invalid-packet message."""
    reasons = []
    arm = meta.get("arm_errors")
    if isinstance(arm,dict) and isinstance(arm.get("err"),(list,tuple)):
        codes = [str(k) for k in arm["err"] if str(k)!="0"]
        if codes:
            reasons.append("主控制器报警 " + "、".join(
                "4105（超速度限制）" if k=="4105" else k for k in codes))
    joints = [f"J{i} 错误码 {v}" for i,v in enumerate(meta.get("joint_errors",[]),1) if v]
    reasons.extend(joints)
    disabled = [f"J{i}" for i,v in enumerate(meta.get("joint_enabled",[]),1) if not v]
    if disabled:
        reasons.append("未使能 " + "、".join(disabled))
    for k, title in (("packet_code","反馈解析码"),("online_code","RM+ 在线码"),
                     ("system","夹爪系统状态"),("dof_error","夹爪错误码")):
        if meta.get(k):
            reasons.append(f"{title} {meta[k]}")
    return "，".join(reasons) or str(fallback)


def _decode(data, ip, stamp, seq, meta):
    # Read ctypes fields while still in the SDK callback. Never retain a view
    # of native memory or fabricate missing values for the training layout.
    source = data.arm_ip.decode("ascii")
    meta.update(packet_code=_number(data.errCode), arm_ip=source)
    if data.errCode != 0 or source != ip:
        raise ValueError(f"Unexpected source or parser status {source}, {data.errCode}")
    j, p, f = data.joint_status, data.plus_state_info, data.force_sensor
    meta.update(force_coordinate=_number(f.coordinate), online_code=_number(data.rm_plus_state), system=_number(p.sys_state),
                dof_state=_number(p.dof_state[0]), dof_error=_number(p.dof_err[0]),
                arm_mode=_number(data.arm_current_status), arm_errors=data.err.to_dict(),
                joint_errors=list(j.joint_err_code), joint_enabled=list(j.joint_en_flag))
    if meta["force_coordinate"] != 0:
        raise ValueError("Unexpected external wrench coordinate")
    if (meta["online_code"] or meta["system"] or meta["dof_error"]
            or meta["dof_state"] not in (0, 1, 2, 3)):
        raise ValueError("RM+ offline or invalid device status")
    if meta["joint_errors"] != [0]*7 or meta["joint_enabled"] != [True]*7:
        raise ValueError("Fault or missing arm/joint status")
    # Keep all native channels, even those unused by SFT. Force-stop status
    # 3 is relevant to teleoperation. It does not establish a successful grasp.
    state = []
    for obj, name, n in ((j, "joint_position", 7), (p, "pos", 6), (f, "force", 6),
                         (j, "joint_speed", 7), (f, "zero_force", 6), (p, "speed", 6),
                         (p, "angle", 6), (p, "current", 6), (p, "force", 6)):
        values = getattr(obj, name)
        if len(values) != n or not all(math.isfinite(x) for x in values):
            raise ValueError(f"Invalid vector {name}")
        state.extend(map(float, values))
    if not 0 <= state[7] <= 1000:
        raise ValueError(f"Invalid gripper position {state[7]}")
    if meta["arm_errors"] not in overspeed.NORMAL:
        if meta["arm_errors"] == overspeed.ALARM:
            meta.update(stationary_4105=overspeed.stationary(meta, state),
                        joint_speed=state[19:26], gripper_speed=state[32])
        raise ValueError("Fault or missing arm/joint status")
    return dict(time_s=stamp, seq=seq, state=state, **meta)


class Telemetry:
    def __init__(self, config: dict, folder: Path):
        self.cfg = dict(config)
        self.folder = Path(folder)
        self._lock = threading.Lock()
        self._life = threading.RLock()
        self._active = self._started = self._closed = self._owned = False
        self._has_sdk_lock = False
        self._robot = self._callback_ref = self._writer = None
        self._latest = self._first = self._last = self._error = self._io_error = None
        self._seq = self._invalid = self._count = self._written = 0
        self._tool = {}
        self._restore_result = None
        self._still = overspeed.StationaryWindow()
        self._queue = queue.SimpleQueue()

    def latest(self):
        with self._lock:
            row = self._latest
        return copy.deepcopy(row)

    def summary(self):
        with self._lock:
            hz = ((self._count-1)/(self._last-self._first)
                  if self._count > 1 and self._last > self._first else None)
            offer = self._still.offer(time.perf_counter()) if self._active and self._still.first is not None else None
            return dict(tool=dict(self._tool), push_restore=self._restore_result, valid_count=self._count, written_count=self._written,
                        clear_offer=offer, clear_attempted=self._still.used,
                        invalid_count=self._invalid, last_error=self._io_error or self._error,
                        observed_hz=hz, first_time_s=self._first, last_time_s=self._last)

    def clear_4105(self, token, deadline):
        def allowed(request, consume):
            with self._lock:
                if not self._active or self._io_error or self._still.offer(time.perf_counter()) != request:
                    return False
                if consume:
                    self._still.used = True
                return True

        def recovered(after):
            with self._lock:
                return self._active and self._still.recovered(after, time.perf_counter())

        return overspeed.clear_once(self._robot, token, deadline, command_allowed=allowed, recovered=recovered)

    def _receive(self, packet):
        stamp = time.perf_counter()
        with self._lock:
            if not self._active:
                return
            self._seq += 1
            meta = {}
            try:
                row = _decode(packet, self.cfg["ip"], stamp, self._seq, meta)
                if self._last is not None and stamp <= self._last:
                    raise ValueError("Non-increasing receive time")
            except Exception as exc:
                self._still.update(stamp, self._seq, alarm=meta.get("stationary_4105", False))
                self._invalid += 1
                self._error = describe_invalid(meta, exc)
                self._latest = None
                self._queue.put(dict(time_s=stamp, seq=self._seq, error=str(exc), diagnostic=self._error, **meta))
                return
            self._still.update(stamp, self._seq, normal=overspeed.stationary(meta, row["state"]))
            if not self._count:
                self._first = stamp
            self._count += 1
            self._last = stamp
            self._latest = row
            self._queue.put(row)

    def _drain(self, samples, errors):
        try:
            with samples, errors:
                while True:
                    item = self._queue.get()
                    if item is None:
                        return
                    stream = errors if "error" in item else samples
                    stream.write(json.dumps(item, allow_nan=False, separators=(",", ":"))+"\n")
                    if stream is samples:
                        with self._lock:
                            self._written += 1
        except Exception as exc:
            with self._lock:
                self._io_error = f"Feedback write failed: {exc}"
                self._active = False
                self._latest = None

    def _config(self, values):
        fields = dict(values)
        fields["custom_config"] = self._sdk.rm_udp_custom_config_t(**fields["custom_config"])
        return self._sdk.rm_realtime_push_config_t(**fields)

    def connect(self):
        with self._life:
            if self._started or self._closed:
                raise RuntimeError("Telemetry instances are single-use")
            self._started = True
            try:
                self._connect()
            except BaseException as exc:
                with self._lock:
                    self._error = str(exc)
                self.close()
                raise

    def _connect(self):
        global _registered_callback
        if not _sdk_lock.acquire(blocking=False):
            raise RuntimeError("Another telemetry session owns the SDK callback")
        self._has_sdk_lock = True
        cfg = self.cfg
        if cfg["feedback_hz"] != 100 or cfg["force_coordinate"] != 0:
            raise ValueError("Expected 100 Hz and sensor force coordinates")
        port = int(cfg["push_port"])
        if not 1 <= port <= 65535:
            raise ValueError("Invalid UDP port")
        custom = dict(joint_speed=1, lift_state=0, expand_state=0, arm_current_status=1,
                      hand_state=1, aloha_state=0, plus_base=1, plus_state=1)
        self._request = dict(cycle=2, enable=True, port=port, force_coordinate=0,
                             ip=cfg["local_push_ip"], custom_config=custom)
        self.folder.mkdir(exist_ok=True, parents=True)
        # Hold an exclusive test socket until the SDK needs to bind its own.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            probe.bind(("0.0.0.0", port))
            sdk = self._sdk = importlib.import_module("Robotic_Arm.rm_robot_interface")
            robot = _new_robot(sdk)
            handle = robot.rm_create_robot_arm(cfg["ip"], int(cfg["port"]))
            if getattr(handle, "id", -1) <= 0:
                raise RuntimeError("Cannot open RM75 connection")
            self._robot = robot
            mode = _read(robot.rm_get_rm_plus_mode)
            if not mode:
                raise RuntimeError("RM+ protocol is disabled")
            info = _read(robot.rm_get_rm_plus_base_info)
            with self._lock:
                self._tool = dict(mode=mode, **{k: info[k] for k in ("manu","type","id","dof","sv")})
            if info["type"] != 1 or info["dof"] != 1:
                raise RuntimeError("Expected a one-axis two-finger gripper")
            self._prior = _read(robot.rm_get_realtime_push)
            if self._prior.get("enable") is not False:
                raise RuntimeError("Existing UDP push must not be replaced")
            self._restore = self._config(self._prior)
            self._push_log = dict(prior=self._prior, requested=self._request)
            (self.folder/"push_before.json").write_text(
                json.dumps(self._push_log, indent=2), encoding="utf-8")
            requested = self._config(self._request)
            self._callback_ref = sdk.rm_realtime_arm_state_callback_ptr(self._receive)
            robot.rm_realtime_arm_state_call_back(self._callback_ref)
            _registered_callback = self._callback_ref
            samples = (self.folder/"feedback.jsonl").open("x", encoding="utf-8", buffering=1)
            try:
                errors = (self.folder/"feedback_errors.jsonl").open("x", encoding="utf-8", buffering=1)
            except BaseException:
                samples.close()
                raise
            self._writer = threading.Thread(target=self._drain, args=(samples, errors), daemon=True)
            try:
                self._writer.start()
            except BaseException:
                samples.close()
                errors.close()
                raise
            if _read(robot.rm_get_realtime_push) != self._prior:
                raise RuntimeError("UDP configuration changed during preflight")
            with self._lock:
                self._active = True
        _check(robot.rm_set_realtime_push(requested), "Enable UDP")
        self._owned = True
        if _read(robot.rm_get_realtime_push) != self._request:
            raise RuntimeError("Unexpected UDP readback")

    def close(self):
        with self._life:
            if self._closed:
                return
            self._closed = True
            with self._lock:
                self._active = False
                self._queue.put(None)
            errors = []
            robot = self._robot
            if robot is not None:
                if self._owned:
                    try:
                        current = _read(robot.rm_get_realtime_push)
                        if current != self._request:
                            raise RuntimeError("UDP ownership changed, left configuration untouched")
                        # A missing reply can accompany an applied setting.
                        # Read it back, never repeat the setting on uncertainty.
                        code = robot.rm_set_realtime_push(self._restore)
                        self._restore_result = dict(set_return=code, verified=False)
                        if code not in (0, -2):
                            _check(code, "Restore disabled UDP")
                        restored = _read(robot.rm_get_realtime_push)
                        self._restore_result.update(verified=restored == self._prior)
                        (self.folder/"push_after.json").write_text(
                            json.dumps(restored, indent=2), encoding="utf-8")
                        if restored != self._prior:
                            raise RuntimeError(f"UDP restoration not confirmed (return {code})")
                    except Exception as exc:
                        errors.append(str(exc))
                try:
                    _check(robot.rm_delete_robot_arm(), "Release RM75 connection")
                except Exception as exc:
                    errors.append(str(exc))
                self._robot = None
            if self._has_sdk_lock:
                _sdk_lock.release()
                self._has_sdk_lock = False
            if self._writer is not None and self._writer.ident is not None:
                self._writer.join()
            if self._io_error:
                errors.append(self._io_error)
            if errors:
                with self._lock:
                    self._error = " / ".join(errors)
                raise RuntimeError(self._error)
