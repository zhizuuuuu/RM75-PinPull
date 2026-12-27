"""Plan an explicitly requested, stop-between-chunks absolute joint path.

Pure computation. Neither a quiet packet nor the generated setpoints establish
physical arrival, tracking accuracy, clearance, acceleration or contact safety.
The caller owns fresh image acquisition, feedback, stop and dispatch timing.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from client.execution import ExecutionConfig


@dataclass(frozen=True, eq=False)
class JointPlan:
    """Tick zero is the measured starting pose, before any predicted waypoint.

    Each waypoint_ticks[i] is both an index in joints_deg and the number of
    command periods to reach model point i. A refresh request has no commands.
    """

    joints_deg: np.ndarray
    waypoint_ticks: np.ndarray
    duration_s: float
    reason: str | None = None

    @property
    def requires_refresh(self) -> bool:
        return self.reason is not None


def _immutable(values: np.ndarray) -> np.ndarray:
    # A bytes-backed copy also prevents re-enabling writes on a shared plan.
    return np.frombuffer(values.tobytes(), dtype=values.dtype).reshape(values.shape)


def _matrix(value, shape, name):
    from client.execution import ExecutionFault

    try:
        data = np.asarray(value)
        if data.shape == shape and data.dtype.kind in "iuf":
            data = data.astype(np.float64, copy=True)
            if np.isfinite(data).all():
                return data
    except (ValueError, TypeError, OverflowError) as exc:
        raise ExecutionFault(f"Invalid {name}") from exc
    raise ExecutionFault(f"Expected finite {name} of shape {shape}")


def _tick_limit(config: ExecutionConfig) -> float:
    return min(config.max_joint_step_deg, config.max_joint_speed_deg_s / config.command_hz)


def _check(actions, observed_state, current_state, config, observation_age_s,
           feedback_age_s, planned_start_deg):
    # Local import allows the controller to opt into the planner.
    from client.execution import ExecutionFault, validate_action_chunk

    if not config.stop_between_chunks:
        raise ExecutionFault("Joint alignment needs acknowledged stop-between-chunk operation")
    for age in (observation_age_s, feedback_age_s):
        if (not isinstance(age, (float, int, np.floating, np.integer))
                or isinstance(age, bool) or not math.isfinite(age) or age < 0):
            raise ExecutionFault("Invalid observation or feedback timing")
    if feedback_age_s > observation_age_s:
        raise ExecutionFault("Feedback predates the inference snapshot")

    actions = _matrix(actions, (50, 13), "absolute actions")
    observed = _matrix(observed_state, (56,), "inference state")
    measured = _matrix(current_state, (56,), "joint feedback")
    reference = None if planned_start_deg is None else _matrix(
        planned_start_deg, (7,), "planned starting joints")
    for joints in (observed[:7], measured[:7], reference):
        if joints is not None and (
                np.any(joints < config.joint_min_deg) or np.any(joints > config.joint_max_deg)):
            raise ExecutionFault("Joint alignment input outside configured joint limits")

    # Preserve all existing hard checks and any explicitly enabled raw motion
    # checks. A planner must never rescue malformed or forbidden raw targets.
    prefix = validate_action_chunk(actions, measured[:7], config)
    limit = config.max_first_step_delta_deg
    if feedback_age_s > config.max_state_age_s:
        reason = "feedback_stale"
    elif observation_age_s >= config.max_observation_age_s:
        reason = "observation_stale"
    elif np.any(observed[19:26]):
        reason = "observed_moving"
    elif np.any(measured[19:26]):
        reason = "current_moving"
    elif np.max(np.abs(observed[:7] - measured[:7])) > limit:
        reason = "observation_drift"
    elif np.max(np.abs(prefix[0, :7] - observed[:7])) > limit:
        reason = "observed_first_gap"
    elif np.max(np.abs(prefix[0, :7] - measured[:7])) > limit:
        reason = "current_first_gap"
    elif reference is not None and np.max(np.abs(reference - measured[:7])) > _tick_limit(config):
        reason = "planned_start_drift"
    else:
        reason = None
    return reason, measured[:7], prefix[:, :7]


def check_joint_start(actions, observed_state, current_state, config: ExecutionConfig, *,
                      observation_age_s: float, feedback_age_s: float,
                      planned_start_deg=None) -> str | None:
    """Recheck first dispatch against new feedback and the frozen observation.

    Supply the original actions and plan.joints_deg[0] at the dispatch boundary.
    A reason string means discard the entire arm/gripper prediction and obtain
    a new observation. Malformed data or an existing guard failure raises
    ExecutionFault. None only indicates that these local checks passed.
    """
    return _check(actions, observed_state, current_state, config, observation_age_s,
                  feedback_age_s, planned_start_deg)[0]


def _interpolate(nodes, intervals, config):
    from client.execution import ExecutionFault

    # Reject nonsensical profiles before allocating a dense command table.
    count = intervals.sum()
    if not np.isfinite(count) or count > 1_000_000 or np.any(intervals < 1):
        raise ExecutionFault("Invalid or oversized joint interpolation table")
    ticks = np.cumsum(intervals, dtype=np.int64)
    grid = np.arange(ticks[-1] + 1)
    indices = np.r_[0, ticks]
    # Piecewise linear interpolation through every original absolute node.
    # The same progress fraction on all axes preserves the joint-space path.
    path = np.empty((len(grid), 7), dtype=np.float64)
    for axis in range(7):
        path[:, axis] = np.interp(grid, indices, nodes[:, axis])
    if (not np.isfinite(path).all() or np.any(path < config.joint_min_deg)
            or np.any(path > config.joint_max_deg) or not np.array_equal(path[indices], nodes)):
        raise ExecutionFault("Invalid interpolated joint trajectory")
    return JointPlan(_immutable(path), _immutable(ticks), float(ticks[-1] / config.command_hz))


def plan_joint_chunk(actions, observed_state, current_state, config: ExecutionConfig, *,
                     observation_age_s: float, feedback_age_s: float) -> JointPlan:
    """Retime the absolute joint prefix without translating or skipping points.

    Each segment takes its original share of the model clock, rounded on the
    cumulative command clock, plus any ticks needed for configured spacing and
    speed. Stretched time is never recovered by rushing a later segment.
    Explicit opt-in uses the configured first-step, age, speed and spacing
    references even in a deployment with the old raw motion gates disabled.
    """
    reason, start, targets = _check(actions, observed_state, current_state, config,
                                    observation_age_s, feedback_age_s, None)
    if reason is not None:
        return JointPlan(_immutable(np.empty((0, 7))), _immutable(np.empty(0, dtype=np.int64)),
                         0.0, reason)

    nodes = np.vstack((start, targets))
    widths = np.max(np.abs(np.diff(nodes, axis=0)), axis=1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nominal = np.ceil(np.arange(len(nodes)) * config.command_hz / config.model_hz)
        intervals = np.maximum(np.diff(nominal), np.ceil(widths / _tick_limit(config)))
    return _interpolate(nodes, intervals, config)


def synchronize_joint_plan(plan: JointPlan, waypoint_times_s, config: ExecutionConfig) -> JointPlan:
    """Merge gripper arrival offsets onto an already validated joint plan.

    Pass the ordered step.at_s values from the gripper plan, including
    waypoints without a gripper request. Dispatch both from the returned tick
    indices. No original segment gets shorter. Account for actual call
    completion separately, including any in-flight request at the final tick.
    """
    from client.execution import ExecutionFault

    ticks = plan.waypoint_ticks
    hz = config.command_hz
    if (plan.requires_refresh or len(ticks) != config.execute_steps
            or plan.duration_s != ticks[-1] / hz or not config.stop_between_chunks):
        raise ExecutionFault("A valid plan on the same joint clock is required")
    try:
        requested = _matrix(tuple(waypoint_times_s), ticks.shape, "joint waypoint offsets")
    except TypeError as exc:
        raise ExecutionFault("Expected a sequence of waypoint offsets") from exc
    nominal = ticks / hz
    if requested[0] < 0 or np.any(requested[1:] <= requested[:-1]):
        raise ExecutionFault("Waypoint offsets must be nonnegative and strictly increasing")

    # Round added waits upward *per conflict*, never round every original
    # model interval up again. An unchanged cumulative delay can differ by a
    # few ulps after subtracting the two absolute time bases.
    with np.errstate(over="ignore", invalid="ignore"):
        tolerance = 8 * np.spacing(np.maximum(nominal, requested))
        delay = requested - nominal
        if (not np.isfinite(tolerance).all() or np.any(delay < -tolerance)
                or np.any(np.diff(delay) < -(tolerance[1:] + tolerance[:-1]))):
            raise ExecutionFault("Gripper timing cannot advance or compress the joint plan")
        waits = np.diff(np.r_[0., delay])
        extra = np.maximum(0., np.ceil((waits - tolerance - np.r_[0., tolerance[:-1]]) * hz))
        intervals = np.diff(np.r_[0, ticks]) + extra
    nodes = plan.joints_deg[np.r_[0, ticks]]
    widths = np.max(np.abs(np.diff(nodes, axis=0)), axis=1)
    if (np.any(np.ceil(widths / _tick_limit(config)) > intervals)
            or np.any(nodes < config.joint_min_deg) or np.any(nodes > config.joint_max_deg)):
        raise ExecutionFault("Recompute the joint plan after changing configured limits")
    if not np.any(extra):
        return plan
    return _interpolate(nodes, intervals, config)
