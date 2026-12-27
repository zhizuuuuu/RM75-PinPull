"""Opt-in timing estimate for one decoded arm/gripper action prefix.

No device, queue, clock or global state.  The arm and gripper share waypoint
indices.  An estimated call duration lets us reserve the gripper worker for
direction changes and the final position.  A live caller must still use actual
call completion, feedback, stop and expiry state.  A successful return alone
does not establish that the gripper reached the requested position.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Iterable


@dataclass(frozen=True)
class GripperStep:
    index: int
    at_s: float       # Earliest planned time for this shared arm/gripper waypoint.
    raw: float        # Original model position, as passed to the hardware adapter.
    target: int       # Integer after the adapter's rounding and range handling.
    key: bool         # Required request at this waypoint, never queued for later.
    send: bool        # Includes optional requests that fit between required ones.


@dataclass(frozen=True)
class GripperPlan:
    steps: tuple[GripperStep, ...]
    duration_s: float
    stretch_s: float
    first_delta: float  # Signed first mapped target minus measured position.

    @property
    def commands(self) -> tuple[GripperStep, ...]:
        return tuple(step for step in self.steps if step.send)


def _number(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _values(values: Iterable[Real], name: str) -> tuple[float, ...]:
    try:
        return tuple(_number(value, name) for value in values)
    except TypeError as exc:
        raise ValueError(f"{name} must be one-dimensional") from exc


def _required_indices(targets: tuple[int, ...], measured: float,
                      preserve_delta: bool) -> list[int]:
    # Collapse equal mapped runs first, keeping the earliest time a plateau
    # is reached. Even a one-count reversal is preserved without a deadband.
    changes = [0] + [i for i in range(1, len(targets)) if targets[i] != targets[i - 1]]
    required = [] if targets[0] == measured else [0]
    start = 0
    for end in range(1, len(changes)):
        a, b = changes[end - 1], changes[end]
        if end + 1 < len(changes):
            c = changes[end + 1]
            if (targets[b] - targets[a]) * (targets[c] - targets[b]) > 0:
                continue
        if preserve_delta:
            # This monotone run's own largest adjacent mapped change is the
            # bound. Keep the furthest reachable point before each excess.
            # Any extra point between these anchors can only reduce the jump.
            run = changes[start:end + 1]
            limit = max(abs(targets[j] - targets[i]) for i, j in zip(run, run[1:]))
            anchor = run[0]
            for i, j in zip(run, run[1:]):
                if abs(targets[j] - targets[anchor]) > limit:
                    required.append(i)
                    anchor = i
        required.append(b)
        start = end
    return required


def plan_gripper(positions: Iterable[Real], *, initial_position: Real, model_hz: Real,
                 call_duration_s: Real, gripper_min: Real = 1, gripper_max: Real = 1000,
                 clip_to_range: bool = True,
                 waypoint_times_s: Iterable[Real] | None = None,
                 preserve_delta: bool = True) -> GripperPlan:
    """Plan one prefix without advance dispatch or replay of skipped positions.

    Supply freshly measured feedback, never a cached command. A first target
    that already matches feedback needs no request. A measured 0 and a mapped
    target of 1 are different. Optional joint waypoint times are offsets from
    block start, one per model point, including the first arrival.

    When a required request conflicts with a prior call, move that waypoint
    and the entire remaining arm/gripper timeline later. Optional monotone
    samples fit only in otherwise unused slots. Duration includes one model
    period after the last waypoint and completion of all planned calls.
    Stretch is relative to the supplied arm schedule, excluding arm retiming.

    By default no two sent positions within a monotone run have a larger
    integer separation than that run's largest adjacent mapped target change.
    The transition from measured feedback to the first model position is
    reported separately as first_delta. This is no physical speed guarantee.
    preserve_delta=False is for offline cost comparisons only: concentrating
    requests at turns can create large jumps absent from the model output.
    """
    raw = _values(positions, "positions")
    if not 1 <= len(raw) <= 50:
        raise ValueError("Expected one prefix of 1..50 gripper positions")
    initial = _number(initial_position, "initial_position")
    if not 0 <= initial <= 1000:
        raise ValueError("Invalid gripper position feedback")
    hz = _number(model_hz, "model_hz")
    cost = _number(call_duration_s, "call_duration_s")
    if hz <= 0 or cost <= 0:
        raise ValueError("model_hz and call_duration_s must be positive")
    low = _number(gripper_min, "gripper_min")
    high = _number(gripper_max, "gripper_max")
    if not (low.is_integer() and high.is_integer() and 1 <= low < high <= 1000):
        raise ValueError("Expected integer gripper limits within 1..1000")
    if type(clip_to_range) is not bool:
        raise ValueError("clip_to_range must be a boolean")
    if type(preserve_delta) is not bool:
        raise ValueError("preserve_delta must be a boolean")
    if not clip_to_range and any(not low <= v <= high for v in raw):
        raise ValueError("Gripper target outside configured limits")
    targets = tuple(min(int(high), max(int(low), round(v))) for v in raw)

    nominal = (tuple(i / hz for i in range(len(raw))) if waypoint_times_s is None
               else _values(waypoint_times_s, "waypoint_times_s"))
    if (len(nominal) != len(raw) or nominal[0] < 0
            or any(a >= b for a, b in zip(nominal, nominal[1:]))):
        raise ValueError("Expected one nonnegative, strictly increasing time per waypoint")

    required = iter(_required_indices(targets, initial, preserve_delta))
    next_key = next(required, None)
    last_target = initial
    available = delay = 0.0
    steps = []
    for i, (value, target, due) in enumerate(zip(raw, targets, nominal)):
        at = due + delay
        key = i == next_key
        if key:
            if available > at:
                delay += available - at
                at = available
            next_key = next(required, None)
        # A non-key point is eligible only at its own index. Reserve the
        # next turn in advance, avoiding stale targets at block boundaries.
        send = key or (target != last_target and at >= available and next_key is not None
                       and at + cost <= nominal[next_key] + delay)
        if send:
            available = at + cost
            last_target = target
        steps.append(GripperStep(i, at, value, target, key, send))
    duration = max(steps[-1].at_s + 1 / hz, available)
    if not math.isfinite(duration):
        raise ValueError("Gripper schedule duration overflow")
    return GripperPlan(tuple(steps), duration, duration - (nominal[-1] + 1 / hz),
                       targets[0] - initial)
