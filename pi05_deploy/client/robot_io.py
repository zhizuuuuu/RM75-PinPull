"""RM75 feedback and command adapter. Importing this module never opens a device.

State order follows datasets/get_data_codes/collect_vla_data.py. SDK quantities
are preserved without unit conversion. The realtime-push cycle uses 5 ms units:
https://develop.realman-robotics.com/en/robot/apipython/classes/udpConfig/
"""
from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import importlib
import math
import socket
import threading
from typing import Any

import numpy as np

from shared import clock


ZERO_STATE_INDICES = tuple(range(8, 13)) + tuple(range(33, 44)) + tuple(range(45, 56))

_SDK_INIT_LOCK = threading.Lock()
_initialized_sdk: Any | None = None
_initialized_sdk_thread_mode: str | None = None


def _new_sdk_robot(sdk: Any, thread_mode: str = "triple"):
    """Initialize the process-wide SDK threads once, then create more handles.

    Only the first instance sets the SDK's process-wide thread mode. DUAL
    receives TCP responses; TRIPLE also listens for UDP feedback. A gripper
    child process uses DUAL so it never competes for the arm's UDP listener.
    Deleting a connection does not destroy or change those global threads.
    """
    global _initialized_sdk, _initialized_sdk_thread_mode
    if thread_mode not in ("dual", "triple"):
        raise ValueError("SDK thread mode must be 'dual' or 'triple'")
    with _SDK_INIT_LOCK:
        if _initialized_sdk is not sdk:
            mode = (sdk.rm_thread_mode_e.RM_DUAL_MODE_E if thread_mode == "dual"
                    else sdk.rm_thread_mode_e.RM_TRIPLE_MODE_E)
            robot = sdk.RoboticArm(mode)
            _initialized_sdk = sdk
            _initialized_sdk_thread_mode = thread_mode
            return robot
        if thread_mode == "triple" and _initialized_sdk_thread_mode != "triple":
            raise RuntimeError("SDK is already initialized in dual mode in this process; "
                               "UDP feedback requires a separate triple-mode process")
        return sdk.RoboticArm()


def _mapping(value: Any, name: str) -> dict:
    if hasattr(value, "to_dict"):
        value = value.to_dict()
    if not isinstance(value, dict):
        raise ValueError(f"Missing or invalid SDK feedback group: {name}")
    return value


def _vector(group: dict, key: str, size: int) -> np.ndarray:
    if key not in group:
        raise ValueError(f"Missing SDK feedback field: {key}; no zero substitution is allowed")
    values = np.asarray(group[key], dtype=np.float32)
    if values.shape != (size,) or not np.isfinite(values).all():
        raise ValueError(f"SDK {key} must contain {size} finite values, got {values.shape}")
    return values


@dataclass(frozen=True)
class PlusStatus:
    """Optional RM+ status codes from the same callback as the measured pose."""

    system: int | None = None
    dof_state: int | None = None
    dof_error: int | None = None
    online_code: int | None = None


def _status_code(value: Any, *, first=False) -> int | None:
    """Retain explicit zero codes. Missing or malformed telemetry is unknown."""
    if first:
        if isinstance(value, (bytes, str, dict)):
            return None
        try:
            value = value[0]
        except (TypeError, IndexError, KeyError):
            return None
    value = getattr(value, "value", value)  # ctypes scalars and enum members
    if isinstance(value, (int, np.integer)) and abs(int(value)) <= 2**53:
        return int(value)  # exact in the optional float64 sidecar
    return None


def parse_raw_state(data: Any) -> np.ndarray:
    """Convert a complete SDK callback into the original, unnormalized state56."""
    def field(name):
        return data.get(name) if isinstance(data, dict) else getattr(data, name, None)

    joint = _mapping(field("joint_status"), "joint_status")
    plus = _mapping(field("plus_state_info"), "plus_state_info")
    sensor = _mapping(field("force_sensor"), "force_sensor")
    state = np.concatenate((
        _vector(joint, "joint_position", 7),
        _vector(plus, "pos", 6),
        _vector(sensor, "force", 6),
        _vector(joint, "joint_speed", 7),
        _vector(sensor, "zero_force", 6),
        _vector(plus, "speed", 6),
        _vector(plus, "angle", 6),
        _vector(plus, "current", 6),
        _vector(plus, "force", 6),
    )).astype(np.float32, copy=False)
    if np.any(state[list(ZERO_STATE_INDICES)] != 0):
        raise ValueError("A training-discarded state channel is nonzero; review the hardware/data mapping")
    state.setflags(write=False)
    return state


def _parse_feedback(data: Any) -> tuple[np.ndarray, PlusStatus]:
    """Read SDK groups once. Keep status fields outside the model state."""
    def field(name):
        return data.get(name) if isinstance(data, dict) else getattr(data, name, None)

    plus = field("plus_state_info")
    if hasattr(plus, "to_dict"):
        plus = plus.to_dict()
    state = parse_raw_state(dict(joint_status=field("joint_status"), plus_state_info=plus,
                                 force_sensor=field("force_sensor")))
    plus = plus or {}
    return state, PlusStatus(
        system=_status_code(plus.get("sys_state")),
        dof_state=_status_code(plus.get("dof_state"), first=True),
        dof_error=_status_code(plus.get("dof_err"), first=True),
        online_code=_status_code(field("rm_plus_state")),
    )


@dataclass(frozen=True)
class RobotSnapshot:
    raw_state: np.ndarray
    received_at_s: float
    sequence: int
    plus_status: PlusStatus = PlusStatus()
    arm_mode: int | None = None
    # First sequence of the current uninterrupted idle position, outside state56.
    grip_idle_since: int | None = None

    def __post_init__(self):
        state = np.array(self.raw_state, dtype=np.float32, copy=True)
        if state.shape != (56,) or not np.isfinite(state).all():
            raise ValueError("RobotSnapshot requires a finite state56")
        if not math.isfinite(self.received_at_s) or self.sequence < 1:
            raise ValueError("Invalid feedback timestamp or sequence")
        state.setflags(write=False)
        object.__setattr__(self, "raw_state", state)

    @property
    def joints(self) -> np.ndarray:
        return self.raw_state[:7]

    @property
    def gripper_position(self) -> float:
        return float(self.raw_state[7])


def verify_arm_packet(data, expected_ip):
    """Check SDK metadata for the attended joint probe, outside state56."""
    if data.errCode != 0 or data.arm_ip.decode('ascii') != expected_ip:
        raise ValueError('Invalid feedback packet or unexpected arm')
    errors = data.err.to_dict()
    if errors != {'err_len': 1, 'err': ['0']}:
        raise ValueError(f'Controller error or missing status: {errors}')
    codes = list(data.joint_status.joint_err_code)
    enabled = list(data.joint_status.joint_en_flag)
    if codes != [0]*7 or enabled != [True]*7:
        raise ValueError(f'Joint fault or disabled drive: {codes}, enabled={enabled}')
    # SDK rm_udp_arm_current_status_e: idle, joint passthrough, slow stop.
    if data.arm_current_status not in (0, 5, 10):
        raise ValueError(f'Unexpected arm mode: {data.arm_current_status}')


class RM75StateBuffer:
    def __init__(self, history_capacity: int = 0, *, verify_arm_ip=None, verify_plus=False):
        if isinstance(history_capacity, bool) or not isinstance(history_capacity, int) or history_capacity < 0:
            raise ValueError("history_capacity must be a nonnegative integer")
        self._condition = threading.Condition()
        self._latest: RobotSnapshot | None = None
        self._error: Exception | None = None
        self._active = True
        self._count = 0
        self._first_received_at_s: float | None = None
        self._history = deque(maxlen=history_capacity)
        self._invalid_count = 0
        self._verify_arm_ip = verify_arm_ip
        self._verify_plus = verify_plus
        self._recent = deque(maxlen=32)

    def callback(self, data: Any) -> None:
        received_at_s = clock.monotonic()
        try:
            if self._verify_arm_ip is not None:
                verify_arm_packet(data, self._verify_arm_ip)
            state, plus_status = _parse_feedback(data)
            if self._verify_plus and (plus_status.system != 0 or plus_status.online_code != 0
                    or plus_status.dof_error != 0 or plus_status.dof_state not in (0, 1, 2)):
                raise ValueError(f'RM+ fault or force stop during endpoint prediction: {plus_status}')
            with self._condition:
                if not self._active:
                    return
                self._count += 1
                if self._first_received_at_s is None:
                    self._first_received_at_s = received_at_s
                idle_since = None
                if self._verify_plus and plus_status.dof_state == 2 and state[32] == 0:
                    previous = self._latest
                    idle_since = (previous.grip_idle_since if previous is not None
                                  and previous.grip_idle_since is not None
                                  and previous.raw_state[7] == state[7] else self._count)
                self._latest = RobotSnapshot(state, received_at_s, self._count, plus_status,
                                             data.arm_current_status if self._verify_arm_ip is not None else None,
                                             idle_since)
                self._history.append(self._latest)
                self._recent.append(self._latest)
                self._condition.notify_all()
        except Exception as exc:
            # Never raise through a ctypes callback. Latch the error for the
            # normal control thread; later packets do not silently clear it.
            with self._condition:
                if self._active:
                    if self._error is None:
                        self._error = exc
                    self._invalid_count += 1
                    self._condition.notify_all()

    def get_state(self, timeout_s: float, max_age_s: float) -> RobotSnapshot:
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("max_age_s must be finite and positive")
        deadline = clock.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._error is not None:
                    raise RuntimeError(f"Invalid RM75 feedback: {self._error}") from self._error
                if not self._active:
                    raise RuntimeError("RM75 state buffer is closed")
                now = clock.monotonic()
                if self._latest is not None and now - self._latest.received_at_s <= max_age_s:
                    return self._latest
                remaining = deadline - now
                if remaining <= 0:
                    age = None if self._latest is None else now - self._latest.received_at_s
                    raise TimeoutError(f"RM75 feedback unavailable or stale: age={age}, limit={max_age_s}s")
                self._condition.wait(remaining)

    def stats(self) -> dict:
        with self._condition:
            span = (self._latest.received_at_s - self._first_received_at_s
                    if self._latest is not None and self._first_received_at_s is not None else 0.0)
            return {
                "valid_callback_count": self._count,
                "invalid_callback_count": self._invalid_count,
                "observed_feedback_hz": (self._count - 1) / span if span > 0 else None,
                "latest_age_s": clock.monotonic() - self._latest.received_at_s if self._latest else None,
                "error": str(self._error) if self._error else None,
            }

    def history(self) -> list[RobotSnapshot]:
        """Return retained snapshots; recording is disabled by default."""
        with self._condition:
            return list(self._history)

    def recent(self):
        """Bounded tail for quiet-window checks, even when recording is off."""
        with self._condition:
            return tuple(self._recent)

    def close(self) -> None:
        with self._condition:
            self._active = False
            self._condition.notify_all()


def feedback_cycle(feedback_hz: float) -> int:
    """Return the SDK integer cycle (5 ms units), with no implicit rounding."""
    if not math.isfinite(feedback_hz) or feedback_hz <= 0:
        raise ValueError("feedback_hz must be finite and positive")
    units = 200.0 / feedback_hz
    if units < 1 or not math.isclose(units, round(units), abs_tol=1e-9):
        raise ValueError("Requested feedback rate is not representable in SDK 5 ms units")
    return int(round(units))


def infer_local_ip(robot_ip: str) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((robot_ip, 1))
        address = sock.getsockname()[0]
    if address == "0.0.0.0":
        raise RuntimeError("Cannot determine the local interface for RM75 feedback")
    return address


def _required(config: dict, name: str):
    if name not in config or config[name] is None:
        raise ValueError(f"Robot configuration {name!r} requires confirmation")
    return config[name]


class RM75Robot:
    def __init__(self, config: dict, *, motion_enabled: bool = False,
                 enable_realtime_push: bool = True, sdk_thread_mode: str = "triple"):
        if sdk_thread_mode not in ("dual", "triple"):
            raise ValueError("SDK thread mode must be 'dual' or 'triple'")
        if enable_realtime_push and sdk_thread_mode != "triple":
            raise ValueError("Realtime UDP feedback requires triple SDK thread mode")
        self.config = dict(config)
        self.motion_enabled = motion_enabled
        self.enable_realtime_push = enable_realtime_push
        self.sdk_thread_mode = sdk_thread_mode
        self.robot: Any | None = None
        self.state_buffer = RM75StateBuffer(self.config.get("feedback_history_capacity", 0))
        self._sdk: Any = None
        self._callback_ref: Any = None
        self._push_ip: str | None = None
        self._push_enabled = False
        self._io_lock = threading.RLock()

    @staticmethod
    def _check_ret(ret: Any, operation: str) -> None:
        if ret != 0:
            raise RuntimeError(f"{operation} failed with SDK return code {ret!r}")

    def connect(self) -> None:
        if self.robot is not None:
            raise RuntimeError("RM75 connection is already open")
        ip = str(_required(self.config, "ip"))
        port = int(_required(self.config, "port"))
        if not 1 <= port <= 65535:
            raise ValueError("Invalid robot TCP port")
        if self.enable_realtime_push:
            feedback_cycle(float(_required(self.config, "feedback_hz")))
            _required(self.config, "local_push_ip")
            _required(self.config, "push_port")
            _required(self.config, "force_coordinate")
        self._sdk = importlib.import_module("Robotic_Arm.rm_robot_interface")
        self.state_buffer = RM75StateBuffer(self.config.get("feedback_history_capacity", 0),
                                            verify_arm_ip=ip if self.config.get("verify_arm_status") else None,
                                            verify_plus=self.config.get("verify_plus_packets", False))
        self.robot = _new_sdk_robot(self._sdk, self.sdk_thread_mode)
        try:
            handle = self.robot.rm_create_robot_arm(ip, port)
            if int(getattr(handle, "id", -1)) <= 0:
                raise RuntimeError(f"RM75 connection failed: handle={handle!r}")
            if self.enable_realtime_push:
                configured_ip = str(self.config["local_push_ip"])
                self._push_ip = infer_local_ip(ip) if configured_ip == "auto" else configured_ip
                self._callback_ref = self._sdk.rm_realtime_arm_state_callback_ptr(self.state_buffer.callback)
                # The SDK callback is process-global. Gripper-only connections
                # must never register a callback and replace this primary one.
                self.robot.rm_realtime_arm_state_call_back(self._callback_ref)
                self._check_ret(self.robot.rm_set_realtime_push(self._push_config(True)), "enable realtime push")
                self._push_enabled = True
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def _push_config(self, enabled: bool):
        custom = self._sdk.rm_udp_custom_config_t(
            joint_speed=1, lift_state=0, expand_state=0,
            arm_current_status=1, hand_state=1, aloha_state=0,
            plus_base=1, plus_state=1,
        )
        coordinate = int(_required(self.config, "force_coordinate"))
        port = int(_required(self.config, "push_port"))
        if coordinate not in (0, 1, 2) or not 1 <= port <= 65535:
            raise ValueError("Invalid force coordinate or UDP port")
        return self._sdk.rm_realtime_push_config_t(
            cycle=feedback_cycle(float(self.config["feedback_hz"])), enable=enabled,
            port=port, force_coordinate=coordinate, ip=self._push_ip, custom_config=custom,
        )

    def get_state(self, timeout_s: float = 0.0, max_age_s: float = 0.5) -> RobotSnapshot:
        return self.state_buffer.get_state(timeout_s, max_age_s)

    def read_gripper_identity(self) -> dict:
        """Read the RM+ protocol and tool, without changing power or enable state."""
        with self._io_lock:
            if self.robot is None:
                raise RuntimeError("RM75 is not connected")
            rc, mode = self.robot.rm_get_rm_plus_mode()
            self._check_ret(rc, "rm_get_rm_plus_mode")
            if not mode:
                return {"mode": mode}
            rc, tool = self.robot.rm_get_rm_plus_base_info()
            self._check_ret(rc, "rm_get_rm_plus_base_info")
            return {"mode": mode, **{k: tool.get(k) for k in ("manu", "type", "id", "dof", "sv")}}

    def _motion_robot(self):
        if not self.motion_enabled:
            raise RuntimeError("Motion is disabled for this RM75 connection")
        if self.robot is None:
            raise RuntimeError("RM75 is not connected")
        return self.robot

    def command_joints(self, joints: np.ndarray) -> None:
        values = np.asarray(joints, dtype=np.float32)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Joint command must contain seven finite absolute angles in degrees")
        with self._io_lock:
            robot = self._motion_robot()
            ret = robot.rm_movej_canfd(
                values.tolist(), bool(_required(self.config, "canfd_follow")),
                float(_required(self.config, "canfd_expand")),
                int(_required(self.config, "canfd_trajectory_mode")),
                int(_required(self.config, "canfd_radio")),
            )
            self._check_ret(ret, "rm_movej_canfd")

    def command_gripper(self, position: float) -> int:
        if not math.isfinite(position):
            raise ValueError("Gripper target must be finite")
        low = int(_required(self.config, "gripper_min"))
        high = int(_required(self.config, "gripper_max"))
        if not 1 <= low <= high <= 1000:
            raise ValueError("Standard-position gripper range must lie within 1..1000")
        target = int(round(position))
        if self.config.get("gripper_clip_to_range", False):
            target = min(high, max(low, target))
        elif not low <= target <= high:
            raise ValueError(f"Gripper target {target} lies outside confirmed range {low}..{high}")
        # In the installed 1.1.5 Python SDK, nonblocking and a nonzero
        # third argument requests the settings reply, not physical arrival.
        ack = self.config.get("gripper_setting_ack", False)
        if type(ack) is not bool:
            raise ValueError("gripper_setting_ack must be boolean")
        with self._io_lock:
            robot = self._motion_robot()
            self._check_ret(robot.rm_set_gripper_position(target, False, int(ack)), "rm_set_gripper_position")
        return target

    def stop_arm(self, mode: str) -> None:
        # SDK documentation: /en/robot/apipython/classes/motionControl/ .
        # No stop method is silently substituted when the requested one is absent.
        if mode != "slow_stop":
            raise ValueError("Only explicitly selected slow_stop is implemented")
        with self._io_lock:
            robot = self._motion_robot()
            method = getattr(robot, "rm_set_arm_slow_stop", None)
            if not callable(method):
                raise RuntimeError("Installed RM75 SDK lacks rm_set_arm_slow_stop")
            self._check_ret(method(), "rm_set_arm_slow_stop")

    def close(self) -> None:
        """Release connection resources; this method is not a robot stop command."""
        self.state_buffer.close()
        errors = []
        with self._io_lock:
            if self.robot is not None:
                if self._push_enabled:
                    try:
                        self._check_ret(self.robot.rm_set_realtime_push(self._push_config(False)), "disable realtime push")
                    except Exception as exc:
                        errors.append(exc)
                try:
                    self._check_ret(self.robot.rm_delete_robot_arm(), "rm_delete_robot_arm")
                except Exception as exc:
                    errors.append(exc)
                finally:
                    self.robot = None
                    self._push_enabled = False
        if errors:
            raise RuntimeError("RM75 cleanup failed: " + "; ".join(str(error) for error in errors))
