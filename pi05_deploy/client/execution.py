"""Local, feedback-checked playback of decoded RM75 action chunks.

This module neither imports the robot SDK nor opens devices. The caller owns
connections. All physical limits are required configuration; none are inferred
from the training loss or silently substituted here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import threading
from typing import Any, Callable, Mapping

import numpy as np

from client.control_timing import ControlTiming
from shared import clock


class ExecutionFault(RuntimeError):
    """The current run cannot continue; a fresh run is required."""


class RefreshCandidate(ExecutionFault):
    """An early observation failed its geometry/age check before any write."""


class ShutdownIncomplete(ExecutionFault):
    """A worker is still using a connection: do not close that SDK handle."""


def _number(config: Mapping[str, Any], name: str, *, positive: bool = True) -> float:
    value = config.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"execution.{name} must be explicitly configured as a number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"Invalid execution.{name}: {value}")
    return value


@dataclass(frozen=True)
class ExecutionConfig:
    motion_thresholds_enabled: bool
    stop_between_chunks: bool
    model_hz: float
    command_hz: float
    execute_steps: int
    max_state_age_s: float
    max_observation_age_s: float
    max_tracking_error_deg: float
    max_first_step_delta_deg: float
    max_joint_step_deg: float
    max_joint_speed_deg_s: float
    joint_min_deg: np.ndarray
    joint_max_deg: np.ndarray
    gripper_min: float
    gripper_max: float
    gripper_clip_to_range: bool
    max_command_lag_s: float
    stop_mode: str
    thread_join_timeout_s: float

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "ExecutionConfig":
        motion_thresholds_enabled = config.get("motion_thresholds_enabled", True)
        if type(motion_thresholds_enabled) is not bool:
            raise ValueError("execution.motion_thresholds_enabled must be a boolean")
        stop_between_chunks = config.get("stop_between_chunks", False)
        if type(stop_between_chunks) is not bool:
            raise ValueError("execution.stop_between_chunks must be a boolean")
        numeric = {name: _number(config, name) for name in (
            "model_hz", "command_hz", "max_state_age_s", "max_observation_age_s",
            "max_tracking_error_deg", "max_first_step_delta_deg", "max_joint_step_deg",
            "max_joint_speed_deg_s", "max_command_lag_s", "thread_join_timeout_s",
        )}
        if numeric["model_hz"] != 30:
            raise ValueError("This checkpoint's action time base is 30 Hz")
        if numeric["command_hz"] < numeric["model_hz"]:
            raise ValueError("command_hz must be at least model_hz")
        execute_steps = config.get("execute_steps")
        if type(execute_steps) is not int or not 1 <= execute_steps <= 50:
            raise ValueError("execution.execute_steps must be an integer from 1 to 50")
        bounds = {}
        for name in ("joint_min_deg", "joint_max_deg"):
            value = np.asarray(config.get(name), dtype=np.float64)
            if value.shape != (7,) or not np.isfinite(value).all():
                raise ValueError(f"execution.{name} requires seven finite joint limits")
            value = value.copy()
            value.flags.writeable = False
            bounds[name] = value
        if np.any(bounds["joint_min_deg"] >= bounds["joint_max_deg"]):
            raise ValueError("Every joint minimum must be below its maximum")
        gmin = _number(config, "gripper_min", positive=False)
        gmax = _number(config, "gripper_max", positive=False)
        if gmin >= gmax:
            raise ValueError("gripper_min must be below gripper_max")
        clip_gripper = config.get("gripper_clip_to_range")
        if type(clip_gripper) is not bool:
            raise ValueError("execution.gripper_clip_to_range must be explicitly configured as a boolean")
        if clip_gripper and (gmin != 1 or gmax != 1000):
            raise ValueError("The confirmed legacy gripper mapping rounds and clips to SDK range 1..1000")
        if config.get("stop_mode") != "slow_stop":
            raise ValueError("Explicitly confirmed stop_mode='slow_stop' is required")
        return cls(**numeric, **bounds, motion_thresholds_enabled=motion_thresholds_enabled,
                   stop_between_chunks=stop_between_chunks, execute_steps=execute_steps, gripper_min=gmin,
                   gripper_max=gmax, gripper_clip_to_range=clip_gripper, stop_mode="slow_stop")


def validate_action_chunk(actions: Any, current_joints: Any, config: ExecutionConfig) -> np.ndarray:
    """Validate absolute degrees and preserve raw targets, including the gripper.

    The confirmed legacy gripper mapping is applied by the hardware adapter,
    which returns its actual integer command for logging. Joint limits are
    always enforced here; gripper clipping never relaxes them.
    """
    chunk = np.asarray(actions, dtype=np.float64)
    if chunk.shape != (50, 13) or not np.isfinite(chunk).all():
        raise ExecutionFault("Expected a finite, decoded actions array with shape (50, 13)")
    if np.any(chunk[:, 8:] != 0):
        raise ExecutionFault("Reserved action channels 8:13 must be zero")
    if np.any(chunk[:, :7] < config.joint_min_deg) or np.any(chunk[:, :7] > config.joint_max_deg):
        raise ExecutionFault("Predicted joint target exceeds configured joint limits")
    if not config.gripper_clip_to_range and (
        np.any(chunk[:, 7] < config.gripper_min) or np.any(chunk[:, 7] > config.gripper_max)
    ):
        raise ExecutionFault("Predicted gripper target exceeds configured limits")
    current = np.asarray(current_joints, dtype=np.float64)
    if current.shape != (7,) or not np.isfinite(current).all():
        raise ExecutionFault("Invalid current joint feedback")
    prefix = chunk[:config.execute_steps].copy()
    if config.motion_thresholds_enabled:
        first_delta = float(np.max(np.abs(prefix[0, :7] - current)))
        if first_delta > config.max_first_step_delta_deg:
            raise ExecutionFault(f"First-step delta {first_delta:.6g} deg exceeds configured limit")
        # The first transition is included; a loose first-step threshold cannot
        # bypass the stricter displacement or target-velocity limits.
        deltas = np.abs(np.diff(np.vstack((current, prefix[:, :7])), axis=0))
        if float(deltas.max()) > config.max_joint_step_deg:
            raise ExecutionFault("Predicted per-step joint displacement exceeds configured limit")
        if float(deltas.max()) * config.model_hz > config.max_joint_speed_deg_s:
            raise ExecutionFault("Predicted joint target velocity exceeds configured limit")
    prefix.flags.writeable = False
    return prefix


@dataclass
class _Playback:
    actions: np.ndarray
    started_at_s: float
    last_index: int = -1
    completed: bool = False
    command_attempted: bool = False
    coordinated: Any = None
    idle_report: dict | None = None
    want_endpoint: bool = False
    endpoint_sample: tuple | None = None
    completed_s: float | None = None
    rejected: str | None = None


class ExecutionController:
    """Independent arm and gripper workers; inference stays in the caller.

    log_callback receives dictionaries and must be nonblocking (e.g. enqueue
    to a logger). stop() does not release the gripper. An SDK command already
    in progress cannot be cancelled by a Python thread.
    """

    def __init__(self, robot: Any, gripper_robot: Any, config: Mapping[str, Any],
                 log_callback: Callable[[dict], None] | None = None, *, command_trace=None,
                 retire_stopped_observation: bool = False, long_trace: bool = False,
                 fresh_until_first_command: bool = False, synchronized_probe: bool = False,
                 merge_one_count: bool = False) -> None:
        self.robot = robot
        self.gripper_robot = gripper_robot
        self.config = ExecutionConfig.from_mapping(config)
        if type(long_trace) is not bool:
            raise ValueError("long_trace must be a boolean")
        if type(retire_stopped_observation) is not bool:
            raise ValueError("retire_stopped_observation must be a boolean")
        if retire_stopped_observation and not self.config.stop_between_chunks:
            raise ValueError("Retiring a consumed observation requires stop_between_chunks")
        self._retire_stopped_observation = retire_stopped_observation
        if type(fresh_until_first_command) is not bool:
            raise ValueError('fresh_until_first_command must be a boolean')
        if fresh_until_first_command and not (retire_stopped_observation
                and self.config.motion_thresholds_enabled and self.config.execute_steps == 50):
            raise ValueError('Start-only observation timing requires guarded 50-point stop mode')
        self._fresh_until_first_command = fresh_until_first_command
        if type(synchronized_probe) is not bool or (synchronized_probe and not (
                self.config.command_hz == 100 and self.config.execute_steps == 50
                and retire_stopped_observation and self.config.stop_between_chunks)):
            raise ValueError('Synchronized probe needs an acknowledged 50-point trial at 100 Hz')
        self._synchronized_probe = synchronized_probe
        if type(merge_one_count) is not bool or (merge_one_count and not synchronized_probe):
            raise ValueError('One-count merging requires confirmed synchronous feedback')
        self._merge_one_count = merge_one_count
        self._capture_rest = None
        self._last_sync_return_s = None
        self._verified_idle = False
        self._log_callback = log_callback
        self._command_trace = command_trace
        self._condition = threading.Condition(threading.RLock())
        self._submit_lock = threading.Lock()
        self._dispatch_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._fault: BaseException | None = None
        self._stop_error: BaseException | None = None
        self._arm_stop_attempted = False
        self._arm_stop_succeeded = False
        self._started = False
        self._arm_thread: threading.Thread | None = None
        self._gripper_thread: threading.Thread | None = None
        self._target: np.ndarray | None = None
        self._last_sent_target: np.ndarray | None = None
        self._playback: _Playback | None = None
        self._between_chunks_ready = not self.config.stop_between_chunks
        self._observation: tuple[int, float, np.ndarray] | None = None
        self._observation_expires_s: float | None = None
        self._handoff_anchor = None
        self._handoff_grip = None
        self._pending_gripper: float | None = None
        self._gripper_inflight = False
        # Cache the successfully sent integer, not the model's raw float.
        self._last_gripper_target: int | None = None
        # Opt-in diagnostics for up to 20 minutes at 100 Hz. No disk I/O on a tick.
        self._timing = (ControlTiming(tick_capacity=120_000, call_capacity=4096)
                        if long_trace else ControlTiming())

    def timing_report(self) -> dict[str, Any]:
        """Snapshot diagnostics without device access or changing execution.

        A blocked worker can be inspected, but its in-flight interval has no
        return time. Final reports should normally be captured after stop().
        """
        report = self._timing.snapshot()
        workers_stopped = self.shutdown_complete
        report.update(workers_stopped=workers_stopped,
                      complete=workers_stopped and report["active_tick"] is None
                      and not report["active_calls"],
                      execution_fault=repr(self._fault) if self._fault is not None else None,
                      command_period_s=1.0 / self.config.command_hz,
                      max_command_lag_s=self.config.max_command_lag_s)
        return report

    @property
    def shutdown_complete(self) -> bool:
        return not any(t is not None and t.is_alive() for t in (self._arm_thread, self._gripper_thread))

    @property
    def between_chunks_ready(self) -> bool:
        """An idle start or a slow-stop ACK permits checking for a new observation."""
        with self._condition:
            return (self.config.stop_between_chunks and self._between_chunks_ready
                    and (self._verified_idle or self._arm_stop_succeeded)
                    and not self._stop_event.is_set())

    @property
    def gripper_inflight(self) -> bool:
        """Whether a Python worker is inside an SDK call, not physical stillness."""
        with self._condition:
            return self._gripper_inflight

    def ready_for_capture(self, after_s: float) -> bool:
        """A fresh device report, not an inference of physical standstill."""
        self.check_health()
        if not self.between_chunks_ready or self.gripper_inflight:
            return False
        state = self._read_state()
        if self._synchronized_probe:
            from client.coordinated import check_plus
            from client.joint_feedback import JointRest
            check_plus(state)
            if (state.plus_status.dof_state != 2 or state.raw_state[32] != 0
                    or getattr(state, "arm_mode", None) not in (None, 0)):
                self._capture_rest = None
                return False
            if self._capture_rest is None or self._capture_rest.after_s != after_s:
                self._capture_rest = JointRest(after_s, require_idle=getattr(state, 'arm_mode', None) is not None)
            return self._capture_rest.update(state, self._recent_feedback())
        return state.received_at_s > after_s and not np.any(state.raw_state[19:26])

    def _recent_feedback(self):
        buffer = getattr(self.robot, 'state_buffer', None)
        return buffer.recent() if buffer is not None else ()

    def _log(self, event: str, **fields: Any) -> None:
        if self._log_callback is not None:
            self._log_callback({"event": event, "monotonic_s": clock.monotonic(), **fields})

    def _set_fault(self, exc: BaseException) -> None:
        with self._condition:
            if self._fault is None:
                self._fault = exc
            self._pending_gripper = None
            self._stop_event.set()
            self._condition.notify_all()

    def _read_state(self) -> Any:
        state = self.robot.get_state(timeout_s=0, max_age_s=self.config.max_state_age_s)
        raw = np.asarray(state.raw_state)
        now = clock.monotonic()
        if raw.shape != (56,) or not np.isfinite(raw).all():
            raise ExecutionFault("Robot feedback must contain 56 finite state values")
        received = float(state.received_at_s)
        if not math.isfinite(received) or received > now or now - received > self.config.max_state_age_s:
            raise ExecutionFault("Robot feedback is stale or has an invalid timestamp")
        if np.any(raw[:7] < self.config.joint_min_deg) or np.any(raw[:7] > self.config.joint_max_deg):
            raise ExecutionFault("Measured joints are outside configured limits")
        return state

    def check_health(self) -> None:
        with self._condition:
            fault = self._fault
            started = self._started
            stopped = self._stop_event.is_set()
        if fault is not None:
            raise ExecutionFault(str(fault)) from fault
        if not started:
            raise ExecutionFault("Execution controller has not been started")
        if stopped:
            raise ExecutionFault("Execution controller has stopped")

    def _check_tracking(self, state: Any, *, before_observation: bool = False) -> float:
        """Check the preceding command and retain the exact faulting feedback."""
        measured = np.asarray(state.raw_state[:7], dtype=np.float64)
        previous_target = self._last_sent_target.copy()
        errors = np.abs(measured - previous_target)
        error = float(np.max(errors))
        if self.config.motion_thresholds_enabled and error > self.config.max_tracking_error_deg:
            message = ("Tracking error exceeds limit before observation" if before_observation else
                       f"Joint tracking error {error:.6g} deg exceeds configured limit")
            # Logging must never replace the protection fault or prevent shutdown.
            try:
                self._log("tracking_fault", context="before_observation" if before_observation else "command_tick",
                          measured_joints_deg=measured.tolist(),
                          previous_sent_target_joints_deg=previous_target.tolist(),
                          joint_errors_deg=errors.tolist(), max_error_joint=int(np.argmax(errors)) + 1,
                          tracking_error_deg=error, limit_deg=self.config.max_tracking_error_deg,
                          feedback_sequence=int(state.sequence), feedback_received_at_s=float(state.received_at_s),
                          feedback_age_s=clock.monotonic() - float(state.received_at_s))
            finally:
                raise ExecutionFault(message)
        return error

    def start(self) -> None:
        with self._condition:
            if self._started or self._stop_event.is_set():
                raise ExecutionFault("An execution controller cannot be restarted")
            state = self._read_state()
            if self._synchronized_probe and getattr(state, 'arm_mode', None) is not None:
                # With verified SDK mode reports there is no trajectory to stop
                # at startup. Never synthesize a stop ACK or accept STOP as IDLE.
                from client.joint_feedback import JointRest
                rest = JointRest(0., require_idle=True)
                if not rest.update(state, self._recent_feedback()):
                    raise ExecutionFault('Synchronized probe requires an idle arm before startup')
                self._verified_idle = True
                self._log('verified_idle_start', **rest.report())
            self._target = np.asarray(state.raw_state[:7], dtype=np.float64).copy()
            self._last_sent_target = self._target.copy()
            self._started = True
            self._arm_thread = threading.Thread(target=self._arm_loop, name="pi05-arm", daemon=True)
            self._gripper_thread = threading.Thread(target=self._gripper_loop, name="pi05-gripper", daemon=True)
        try:
            self._gripper_thread.start()
            self._arm_thread.start()
        except BaseException as exc:
            self._set_fault(exc)
            self.stop()
            raise

    def freeze_for_observation(self) -> Any:
        """Read an observation after stop ACK, or latch the legacy hold target.

        Pending gripper targets are discarded. An already dispatched gripper
        command can still complete, and the physical gripper may keep moving
        even after its nonblocking SDK call returns.
        """
        self.check_health()
        acquired = False
        try:
            if self.config.stop_between_chunks:
                with self._condition:
                    while not self._between_chunks_ready:
                        self.check_health()
                        if self._playback is not None and not self._playback.completed:
                            raise ExecutionFault("Cannot take a new observation during playback")
                        self._condition.wait(timeout=1.0 / self.config.command_hz)
            # A previously cached command must not be sent after the snapshot.
            # A bounded wait also surfaces a blocked native SDK call promptly.
            acquired = self._dispatch_lock.acquire(timeout=self.config.max_command_lag_s)
            if not acquired:
                raise ExecutionFault("Timed out waiting for an in-flight arm command before observation")
            state = self._read_state()
            with self._condition:
                self.check_health()
                if self._playback is not None and not self._playback.completed:
                    raise ExecutionFault("Cannot take a new observation during playback")
                if not self.config.stop_between_chunks:
                    self._check_tracking(state, before_observation=True)
                    self._target = np.asarray(state.raw_state[:7], dtype=np.float64).copy()
                raw = np.asarray(state.raw_state).copy()
                self._handoff_anchor = None
                # Rephotographing a verified endpoint does not move the tool.
                # Only an unbroken idle sequence can reuse its settled target.
                if self._merge_one_count and self._playback is not None and not self._playback.rejected:
                    p = self._playback
                    self._handoff_grip = p.coordinated.settled_grip if self._verified_idle and p.idle_report else None
                self._observation = (int(state.sequence), float(state.received_at_s), raw)
                self._observation_expires_s = (state.received_at_s + self.config.max_observation_age_s
                                               if self.config.motion_thresholds_enabled else None)
                self._pending_gripper = None
                self._playback = None
                self._condition.notify_all()
            self._dispatch_lock.release()
            acquired = False
            self._log("observation_frozen", sequence=int(state.sequence),
                      joints=state.raw_state[:7].tolist(), gripper_position=float(state.raw_state[7]),
                      command_policy="no_commands_until_playback" if self.config.stop_between_chunks else "hold_measured",
                      gripper_inflight=self.gripper_inflight)
            return state
        except BaseException as exc:
            self._set_fault(exc)
            raise
        finally:
            if acquired:
                self._dispatch_lock.release()

    def bind_candidate(self, candidate):
        """Bind one early observation to the immediately preceding verified endpoint."""
        from client.coordinated import check_plus
        from client.handoff import check_transition
        from client.joint_feedback import JointRest
        source = candidate.source
        with self._condition:
            self.check_health()
            p = self._playback
            if (not self._synchronized_probe or not p or not p.completed or p.endpoint_sample is None
                    or p.endpoint_sample[0] is not source or self._observation is not None
                    or not self.between_chunks_ready or self.gripper_inflight
                    or self._pending_gripper is not None):
                raise ExecutionFault('Mismatched or already used endpoint observation')
            trigger = p.endpoint_sample[1]
            if (not np.array_equal(candidate.observation['observation.state'], source.raw_state)
                    or candidate.timing['previous_return_s'] != trigger
                    or candidate.timing['state_sequence'] != source.sequence
                    or candidate.timing['state_received_at_s'] != source.received_at_s):
                raise ExecutionFault('Changed endpoint observation')
            p.endpoint_sample = None
            if not self._verified_idle or not p.idle_report:
                return 'no_verified_idle'
            # Late zero-speed reports can be followed by a final small motion.
            # Require a continuous window up to the latest packet, without
            # issuing any command. The original observation deadline still runs.
            rest = JointRest(p.idle_report['after_s'], target=p.coordinated.last_target,
                             tolerance=p.coordinated.endpoint.tolerance, require_idle=True)
            waiting = False
            while True:
                self.check_health()
                state = self._read_state()
                if (state.arm_mode != 0 or check_plus(state, stationary=True) != p.coordinated.grip_actual
                        or np.max(np.abs(state.raw_state[:7]-rest.target)) > rest.tolerance):
                    raise ExecutionFault('Arm or tool left the verified endpoint during prediction')
                if rest.update(state, self._recent_feedback()):
                    if waiting:
                        self._log('handoff_idle_reconfirmed', **rest.report())
                    break
                if clock.monotonic()-source.received_at_s >= self.config.max_observation_age_s:
                    return 'observation_stale'
                if not waiting:
                    self._log('handoff_wait_idle', sequence=int(state.sequence),
                              speed=state.raw_state[19:26].tolist())
                    waiting = True
                self._condition.wait(timeout=.005)
            now = clock.monotonic()
            if not (source.received_at_s <= trigger <= candidate.response['client_timing']['response_received_at_s'] <= now
                    and state.sequence >= p.idle_report['sequence']
                    and state.received_at_s >= p.idle_report['feedback_s']):
                raise ExecutionFault('Out-of-order endpoint prediction or feedback')
            a = candidate.response['actions']
            reason = check_transition(source, state, a, self.config, now, reserve=True)
            self._log('handoff_check', source_sequence=int(source.sequence), idle_sequence=int(state.sequence),
                      age_s=now-source.received_at_s, reason=reason,
                      first_gap_deg=float(np.max(np.abs(state.raw_state[:7]-a[0,:7]))),
                      drift_deg=float(np.max(np.abs(state.raw_state[:7]-source.raw_state[:7]))))
            if reason:
                return reason
            self._observation = (int(source.sequence), float(source.received_at_s), source.raw_state.copy())
            self._handoff_anchor = state
            self._handoff_grip = p.coordinated.settled_grip if self._merge_one_count else None
            self._playback = None
            self._log('observation_frozen', sequence=int(source.sequence), joints=source.raw_state[:7].tolist(),
                      gripper_position=float(source.raw_state[7]), command_policy='verified_endpoint_handoff',
                      gripper_inflight=False)
            return None

    def execute_chunk(self, actions: Any, observation_snapshot: Any,
                      response_received_at_s: float, *, on_endpoint=None) -> dict[str, Any]:
        """Play the configured prefix; in stop mode return only after stop ACK."""
        if not self._submit_lock.acquire(blocking=False):
            exc = ExecutionFault("Concurrent execute_chunk calls are not supported")
            self._set_fault(exc)
            raise exc
        try:
            self.check_health()
            if on_endpoint is not None and (not self._synchronized_probe or not callable(on_endpoint)):
                raise ExecutionFault('Endpoint prediction needs the coordinated controller')
            now = clock.monotonic()
            received = float(response_received_at_s)
            if not math.isfinite(received) or received > now or received < observation_snapshot.received_at_s:
                raise ExecutionFault("Invalid response receive timestamp")
            state = self._read_state()
            now = clock.monotonic()
            joint_drift = float(np.max(np.abs(state.raw_state[:7] - observation_snapshot.raw_state[:7])))
            gripper_drift = float(state.raw_state[7] - observation_snapshot.raw_state[7])
            self._log("prediction_feedback", observation_sequence=int(observation_snapshot.sequence),
                      observation_age_s=now - observation_snapshot.received_at_s,
                      joint_drift_deg=joint_drift, gripper_position_drift=gripper_drift,
                      gripper_inflight=self.gripper_inflight)
            with self._condition:
                self.check_health()
                obs = self._observation
                if obs is None or (int(observation_snapshot.sequence), float(observation_snapshot.received_at_s)) != obs[:2]:
                    raise ExecutionFault("Response does not match the currently frozen observation")
                if not np.array_equal(np.asarray(observation_snapshot.raw_state), obs[2]):
                    raise ExecutionFault("Frozen observation state was modified")
                if self._observation_expires_s is not None and now >= self._observation_expires_s:
                    raise ExecutionFault("Prediction is too old to execute")
                if self._playback is not None:
                    raise ExecutionFault("This observation's response was already consumed")
                if self.config.stop_between_chunks and not self._between_chunks_ready:
                    raise ExecutionFault("The preceding slow-stop command has not been acknowledged")
                prefix = validate_action_chunk(actions, state.raw_state[:7], self.config)
                # Also constrain the commanded transition. Small physical drift
                # must not hide a larger jump from the held command target.
                validate_action_chunk(actions, self._last_sent_target, self.config)
                sync = None
                if self._synchronized_probe:
                    from client.coordinated import CoordinatedBlock
                    if self._gripper_inflight or self._pending_gripper is not None:
                        raise ExecutionFault("Unfinished gripper operation before synchronized playback")
                    try:
                        sync = CoordinatedBlock(prefix, observation_snapshot, state, self.config, clock.monotonic(),
                                                merge_one_count=self._merge_one_count, anchor=self._handoff_anchor,
                                                settled_grip=self._handoff_grip)
                    except RefreshCandidate as exc:
                        if self._handoff_anchor is None or not self._verified_idle or not self.between_chunks_ready:
                            raise
                        self._handoff_anchor = self._observation = None
                        return {'reobserve':str(exc), 'executed_steps':0}
                    self._handoff_anchor = None
                    self._log('synchronized_plan', waypoint_ticks=sync.plan.waypoint_ticks.tolist(),
                              nominal_duration_s=sync.plan.duration_s,
                              gripper_steps=[g.index for g in sync.grip.commands])
                playback = _Playback(actions=prefix, started_at_s=clock.monotonic(), coordinated=sync,
                                     want_endpoint=on_endpoint is not None)
                self._playback = playback
                self._between_chunks_ready = False
                self._condition.notify_all()
            while True:
                with self._condition:
                    self.check_health()
                    if playback.completed:
                        break
                    if on_endpoint is None or playback.endpoint_sample is None:
                        self._condition.wait(timeout=1.0 / self.config.command_hz)
                        continue
                    sample = playback.endpoint_sample
                # Only the caller touches the camera, network and inference.
                # Leave both locks free for the stop latch and joint workers.
                self.check_health()
                on_endpoint(*sample)
                on_endpoint = None
            self.check_health()
            if playback.rejected:
                return {'reobserve':playback.rejected, 'executed_steps':0}
            return {"executed_steps": len(prefix), "duration_s": (playback.completed_s or clock.monotonic()) - playback.started_at_s,
                    **({"coordination": sync.summary()} if sync is not None else {}),
                    **({"idle_report": playback.idle_report} if playback.idle_report is not None else {}),
                    "stop_between_chunks": self.config.stop_between_chunks,
                    "stop_acknowledged": self._arm_stop_succeeded if self.config.stop_between_chunks else None,
                    "physical_stop_confirmed": False,
                    "observation_age_at_start_s": playback.started_at_s - obs[1],
                    "joint_drift_during_inference_deg": joint_drift,
                    "gripper_position_drift_during_inference": gripper_drift}
        except BaseException as exc:
            self._set_fault(exc)
            raise
        finally:
            self._submit_lock.release()

    def _send_tick(self, deadline: float) -> dict | _Playback | None:
        self._timing.mark_tick("dispatch_lock", dispatch_requested_at_s=clock.monotonic())
        acquired = self._dispatch_lock.acquire(timeout=self.config.max_command_lag_s)
        if not acquired:
            raise ExecutionFault("Arm dispatch lock exceeded its configured timing deadline")
        self._timing.mark_tick(dispatch_acquired_at_s=clock.monotonic())
        try:
            if self._stop_event.is_set():
                return None
            self._timing.mark_tick("feedback_read", feedback_started_at_s=clock.monotonic())
            try:
                state = self._read_state()
            finally:
                self._timing.mark_tick(feedback_returned_at_s=clock.monotonic())
            now = clock.monotonic()
            if now - deadline > self.config.max_command_lag_s:
                self._timing.mark_tick(overrun_site="after_feedback", deadline_checked_at_s=now)
                raise ExecutionFault("Feedback read exceeded the arm command timing deadline")
            log_fields = None
            after_arm = None
            self._timing.mark_tick("condition", condition_requested_at_s=clock.monotonic())
            try:
                with self._condition:
                    self._timing.mark_tick(condition_acquired_at_s=clock.monotonic())
                    if self._stop_event.is_set():
                        return None
                    if self._observation_expires_s is not None and now >= self._observation_expires_s:
                        if self._fresh_until_first_command:
                            raise ExecutionFault("Observation expired before first command")
                        raise ExecutionFault("Observation expired while waiting for or executing a prediction")
                    playback = self._playback
                    if self.config.stop_between_chunks and (playback is None or playback.completed):
                        # Feedback remains live, but no CANFD hold targets are sent
                        # during observation, network inference, or idle time.
                        self._timing.mark_tick(mode="idle_no_command")
                        return None
                    error = self._check_tracking(state)
                    self._timing.mark_tick(mode="playback" if playback is not None else "legacy_hold")
                    if playback is not None and playback.coordinated is not None:
                        sync = playback.coordinated
                        if sync.tick < 0 and sync.anchor is not None and state.sequence < sync.anchor.sequence:
                            # This tick may have read its feedback before submission acquired the lock.
                            # Do not send anything on that sample or change the observation deadline.
                            if now - sync.snapshot.received_at_s >= self.config.max_observation_age_s:
                                raise ExecutionFault('Expired while waiting for the first handoff feedback')
                            return None
                        recent = self._recent_feedback() if sync.endpoint is not None else ()
                        try:
                            q, step = sync.next_target(state, now, recent)
                        except RefreshCandidate as exc:
                            if (sync.anchor is None or playback.command_attempted or sync.tick != -1
                                    or not self._verified_idle or self._gripper_inflight
                                    or self._pending_gripper is not None or self._stop_event.is_set()):
                                raise
                            # Never restart a dirty epoch. A rejected, unsubmitted
                            # plan leaves the prior verified idle state intact.
                            playback.rejected = str(exc)
                            playback.completed = True
                            self._observation = self._observation_expires_s = None
                            self._between_chunks_ready = True
                            self._log('unsubmitted_plan_retired', reason=str(exc),
                                      sequence=int(state.sequence))
                            self._condition.notify_all()
                            return None
                        if q is None:
                            if (self._gripper_inflight or self._pending_gripper is not None
                                    or sync.grip_requests != sync.grip_replies
                                    or playback.last_index != len(playback.actions) - 1):
                                raise ExecutionFault("Incomplete coordinated playback")
                            return playback
                        self._target = q.copy()
                        self._timing.mark_tick(model_step=sync.index, coordinated_tick=sync.tick,
                                               tracking_error_deg=error, feedback_sequence=int(state.sequence))
                        if step is not None:
                            playback.last_index = step.index
                            after_arm = step.raw if step.send else None
                            log_fields = dict(model_step=step.index, target_joints_deg=q.tolist(),
                                              measured_joints_deg=state.raw_state[:7].tolist(),
                                              tracking_error_deg=error, gripper_target=step.raw,
                                              gripper_planned=step.send, gripper_key=step.key,
                                              gripper_measured=float(state.raw_state[7]),
                                              feedback_age_s=now-state.received_at_s)
                            if sync.merged_gripper_steps and sync.merged_gripper_steps[-1]['model_step'] == step.index:
                                log_fields['gripper_merge_reason'] = sync.merged_gripper_steps[-1]['reason']
                    elif playback is not None and not playback.completed:
                        elapsed = now - playback.started_at_s
                        index = int(max(0.0, elapsed) * self.config.model_hz)
                        self._timing.mark_tick(model_step=index)
                        if index >= len(playback.actions):
                            if playback.last_index != len(playback.actions) - 1:
                                raise ExecutionFault("A model action was missed; refusing to skip trajectory points")
                            if self.config.stop_between_chunks:
                                self._pending_gripper = None
                                # The worker performs slow-stop outside the timing
                                # budget for CANFD writes, before completion/ACK.
                                return playback
                            playback.completed = True
                            self._condition.notify_all()
                        else:
                            if index > playback.last_index + 1:
                                raise ExecutionFault("A model action was missed; refusing to skip trajectory points")
                            if index != playback.last_index:
                                row = playback.actions[index]
                                self._target = row[:7].copy()
                                self._pending_gripper = float(row[7])
                                playback.last_index = index
                                self._condition.notify_all()
                                log_fields = {"model_step": index, "target_joints_deg": self._target.tolist(),
                                              "measured_joints_deg": state.raw_state[:7].tolist(),
                                              "tracking_error_deg": error, "gripper_target": float(row[7]),
                                              "feedback_age_s": now - state.received_at_s}
                    target = self._target.copy()
            finally:
                self._timing.mark_tick(condition_body_finished_at_s=clock.monotonic())
            if self._stop_event.is_set():
                return None
            if self.config.stop_between_chunks and not playback.command_attempted:
                with self._condition:
                    if self._stop_event.is_set():
                        return None
                    # A write may have reached the SDK even if it raises. Mark
                    # this epoch dirty before trying it, so cleanup stops it.
                    playback.command_attempted = True
                    self._verified_idle = False
                    self._arm_stop_attempted = False
                    self._arm_stop_succeeded = False
                    self._stop_error = None
            self._timing.mark_tick("joint_call", command_attempted=True,
                                   joint_call_entered_at_s=clock.monotonic())
            if self._stop_event.is_set():
                self._timing.mark_tick(command_attempted=False, cancelled_before_call=True)
                return None
            try:
                self.robot.command_joints(target)
            finally:
                returned_s = clock.monotonic()
                self._timing.mark_tick(joint_call_returned_at_s=returned_s)
            if self._synchronized_probe:
                self._last_sync_return_s = returned_s
                playback.coordinated.joint_returned(returned_s, state)
            if self._command_trace is not None:
                self._command_trace.returned(target, state)
            self._timing.mark_tick("post_command_condition", command_returned=True,
                                   post_command_condition_requested_at_s=clock.monotonic())
            with self._condition:
                self._timing.mark_tick(post_command_condition_acquired_at_s=clock.monotonic())
                self._last_sent_target = target
                if (playback is not None and playback.want_endpoint
                        and playback.last_index == len(playback.actions)-1 and after_arm is None
                        and playback.coordinated.endpoint is not None
                        and np.max(np.abs(target-state.raw_state[:7])) <= playback.coordinated.endpoint.tolerance
                        and playback.coordinated.grip_requested is None and not self._gripper_inflight
                        and self._pending_gripper is None and not self._stop_event.is_set()):
                    playback.endpoint_sample = (state, returned_s)
                    playback.want_endpoint = False
                    self._condition.notify_all()
                if after_arm is not None and not self._stop_event.is_set():
                    if self._gripper_inflight or self._pending_gripper is not None:
                        raise ExecutionFault('Gripper command still pending at synchronized waypoint')
                    self._pending_gripper = after_arm
                    self._condition.notify_all()
                if self._fresh_until_first_command:
                    # The first SDK write consumed this observation. Subsequent
                    # ticks use live state, tracking and command deadlines. The
                    # next freeze always creates an independent deadline.
                    self._observation_expires_s = None
            return log_fields
        finally:
            self._dispatch_lock.release()
            self._timing.mark_tick(dispatch_released_at_s=clock.monotonic())

    def _confirm_endpoint_idle(self, playback):
        """Check for reported IDLE only after endpoint convergence and zero speed.

        No new targets during this check. A still-active drive falls back to
        the normal slow stop. A stop request or any fault ends this epoch.
        """
        sync = playback.coordinated
        if sync is None or sync.endpoint_feedback is None or sync.endpoint.last.arm_mode is None:
            return False
        from client.coordinated import check_plus
        from client.joint_feedback import JointRest
        after = clock.monotonic()
        rest = JointRest(after, require_idle=True, target=sync.last_target,
                         tolerance=sync.endpoint.tolerance)
        while not self._stop_event.wait(.005):
            state = self._read_state()
            if (state.arm_mode not in (0, 5)
                    or np.max(np.abs(state.raw_state[:7] - sync.last_target)) > rest.tolerance
                    or check_plus(state, stationary=True) != sync.grip_actual):
                raise ExecutionFault('Arm or tool changed after confirmed endpoint')
            # A nonzero speed inside the endpoint envelope restarts JointRest's
            # quiet window. It cannot advance the block or extend the deadline.
            if rest.update(state, self._recent_feedback()):
                with self._condition:
                    if self._stop_event.is_set():
                        return False
                    self._verified_idle = True
                    playback.idle_report = rest.report()
                self._log('verified_idle_endpoint', **playback.idle_report)
                return True
            if clock.monotonic() - after >= self.config.max_observation_age_s:
                return False
        return False

    def _arm_loop(self) -> None:
        period = 1.0 / self.config.command_hz
        deadline = clock.monotonic()
        try:
            if self.config.stop_between_chunks:
                self._stop_arm_once()
                with self._condition:
                    if not self._stop_event.is_set():
                        self._between_chunks_ready = True
                    self._condition.notify_all()
                # SDK stop acknowledgement is not a 100Hz streaming command.
                deadline = clock.monotonic()
            while not self._stop_event.is_set():
                now = clock.monotonic()
                if now < deadline and self._stop_event.wait(deadline - now):
                    break
                now = clock.monotonic()
                self._timing.begin_tick(deadline, now)
                if now - deadline > self.config.max_command_lag_s:
                    self._timing.mark_tick(overrun_site="wake", deadline_checked_at_s=now)
                    raise ExecutionFault("Arm command loop missed its configured timing deadline")
                log_fields = self._send_tick(deadline)
                if isinstance(log_fields, _Playback):
                    self._timing.finish_tick("block_endpoint" if log_fields.coordinated else "block_stop_requested")
                    idle = self._confirm_endpoint_idle(log_fields)
                    if not idle:
                        self._stop_arm_once()
                    with self._condition:
                        if not self._stop_event.is_set():
                            log_fields.completed = True
                            log_fields.completed_s = clock.monotonic()
                            if self._retire_stopped_observation and (self._arm_stop_succeeded or idle):
                                # A consumed response has no remaining commands. The
                                # next freeze establishes its own deadline after idle.
                                self._observation = None
                                self._observation_expires_s = None
                            self._between_chunks_ready = True
                        self._condition.notify_all()
                    # Do not mistake a normal slow-stop SDK round trip for
                    # a late CANFD write or burst writes to catch up afterwards.
                    deadline = clock.monotonic() + period
                    continue
                if log_fields is not None:
                    self._timing.mark_tick("log_callback", log_callback_entered_at_s=clock.monotonic())
                    try:
                        self._log("model_action", **log_fields)
                    finally:
                        self._timing.mark_tick(log_callback_returned_at_s=clock.monotonic())
                checked_at = clock.monotonic()
                if checked_at - deadline > self.config.max_command_lag_s:
                    self._timing.mark_tick(overrun_site="after_command_or_log", deadline_checked_at_s=checked_at)
                    raise ExecutionFault("Arm command or logging exceeded its configured timing deadline")
                self._timing.finish_tick()
                deadline += period
                if self._synchronized_probe and self._last_sync_return_s is not None:
                    # Never compress two writes after a scheduling delay or a
                    # slow SDK call. Feedback still controls path progress.
                    deadline = max(deadline, self._last_sync_return_s + period)
                # Do not burst many CANFD writes to catch up after a small delay.
                if deadline < clock.monotonic():
                    deadline = clock.monotonic()
        except BaseException as exc:
            self._timing.finish_tick("fault", error=exc)
            self._set_fault(exc)
        finally:
            self._stop_event.set()
            with self._condition:
                self._pending_gripper = None
                self._condition.notify_all()
            self._stop_arm_once()

    def _gripper_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    while self._pending_gripper is None and not self._stop_event.is_set():
                        self._condition.wait()
                    if self._stop_event.is_set():
                        return
                    target = self._pending_gripper
                    self._pending_gripper = None
                    # Match the confirmed adapter mapping before deduplication;
                    # the raw target still reaches the adapter and session log.
                    mapped_target = int(round(target))
                    if self.config.gripper_clip_to_range:
                        mapped_target = min(int(self.config.gripper_max),
                                            max(int(self.config.gripper_min), mapped_target))
                    if not self._synchronized_probe and mapped_target == self._last_gripper_target:
                        continue
                    self._gripper_inflight = True
                confirmed = False
                try:
                    call_id = self._timing.begin_call("command_gripper", requested=target, mapped_target=mapped_target)
                    if self._stop_event.is_set():
                        self._timing.finish_call(call_id, error=ExecutionFault("Cancelled before gripper call"),
                                                 cancelled_before_call=True)
                        return
                    try:
                        result = self.gripper_robot.command_gripper(target)
                    except BaseException as exc:
                        self._timing.finish_call(call_id, error=exc)
                        raise
                    else:
                        self._timing.finish_call(call_id, sent=result)
                    self._last_gripper_target = result
                    self._log("gripper_command", requested=target, sent=result)
                    confirmed = True
                finally:
                    with self._condition:
                        self._gripper_inflight = False
                        if confirmed and self._synchronized_probe:
                            self._playback.coordinated.acknowledged(result, clock.monotonic())
                        self._condition.notify_all()
        except BaseException as exc:
            self._set_fault(exc)

    def _stop_arm_once(self) -> None:
        with self._condition:
            if self._arm_stop_attempted or not self._started or self._verified_idle:
                return
            self._arm_stop_attempted = True
        log_error = None
        try:
            self._log("arm_stop_requested", mode=self.config.stop_mode,
                      physical_stop_confirmed=False)
        except BaseException as exc:
            # Even a failed diagnostic logger must not suppress the SDK stop.
            log_error = exc
        call_started = clock.monotonic()
        call_id = self._timing.begin_call("stop_arm", mode=self.config.stop_mode)
        try:
            self.robot.stop_arm(self.config.stop_mode)
        except BaseException as exc:
            self._timing.finish_call(call_id, error=exc)
            self._stop_error = exc
            self._set_fault(ExecutionFault(f"Robot stop command failed: {exc}"))
            return
        self._timing.finish_call(call_id)
        self._arm_stop_succeeded = True
        try:
            self._log("arm_stop", mode=self.config.stop_mode, succeeded=True,
                      sdk_call_started_at_s=call_started, sdk_call_duration_s=clock.monotonic() - call_started,
                      physical_stop_confirmed=False)
            if log_error is not None:
                raise log_error
        except BaseException as exc:
            self._set_fault(ExecutionFault(f"Logging the completed arm stop failed: {exc}"))

    def request_stop(self) -> None:
        """Latch a local stop from the operator UI. The arm worker owns slow-stop."""
        self._stop_event.set()
        with self._condition:
            self._pending_gripper = None
            self._condition.notify_all()

    def stop(self) -> dict[str, Any]:
        """Stop new targets and request arm slow-stop; never release the gripper.

        The caller may close connections only after shutdown_complete is True.
        A stalled native SDK call may outlive the configured join timeout.
        """
        self.request_stop()
        end = clock.monotonic() + self.config.thread_join_timeout_s
        for thread in (self._arm_thread, self._gripper_thread):
            if thread is not None and thread.ident is not None and thread is not threading.current_thread():
                thread.join(timeout=max(0.0, end - clock.monotonic()))
        alive = [t.name for t in (self._arm_thread, self._gripper_thread) if t is not None and t.is_alive()]
        if alive:
            raise ShutdownIncomplete(f"Workers still using SDK connections: {', '.join(alive)}; do not close their handles")
        self._stop_arm_once()
        if self._stop_error is not None:
            raise ExecutionFault(f"Robot stop command failed: {self._stop_error}") from self._stop_error
        return {"arm_stop_attempted": self._arm_stop_attempted,
                "arm_stop_succeeded": self._arm_stop_succeeded,
                "workers_stopped": True}
