"""Synchronized free-space diagnostic. No imports of a robot SDK.

One clock advances only at successful arm ticks. A settings reply cannot
substitute for gripper position. This diagnostic must not continue through
contact or a force stop. It does not implement a contact manipulation policy.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np

from client.execution import ExecutionFault, RefreshCandidate
from client.gripper_schedule import plan_gripper
from client.joint_alignment import plan_joint_chunk, synchronize_joint_plan, check_joint_start
from client.joint_feedback import JointRest, tracking_step


# Integer ZX position units, not millimetres. Only the attended SFT profile.
SFT_GRIP_TOLERANCE = 2


def verify_probe_tool(tool):
    """The measured position offsets apply only to the tested ZX device."""
    if tool.get('mode') == 0:
        raise ExecutionFault('RM+ protocol is off. Check the pendant before running the probe.')
    if (tool.get('mode'), tool.get('manu'), tool.get('type'), tool.get('id'),
            tool.get('dof'), tool.get('sv')) != (115200, 'ZX', 1, 1, 1, 'V1.154'):
        raise ExecutionFault(f'Unexpected RM+ device for ZX free-space probe: {tool}')


def check_plus(snapshot, *, stationary=False):
    info = getattr(snapshot, 'plus_status', None)
    if (info is None or info.system != 0 or info.online_code != 0 or info.dof_error != 0
            or info.dof_state not in (0, 1, 2)):
        reason = {1: "protocol off", 2: "device offline"}.get(getattr(info, "online_code", None))
        if reason is None:
            reason = "force stop" if getattr(info, "dof_state", None) == 3 else "invalid or faulted feedback"
        raise ExecutionFault(f"Free-space probe cannot continue with RM+ status {info} ({reason})")
    position = float(snapshot.raw_state[7])
    if not 0 <= position <= 1000:
        raise ExecutionFault("Invalid RM+ position")
    if stationary and (info.dof_state != 2 or snapshot.raw_state[32] != 0):
        raise ExecutionFault("Expected idle position feedback from RM+")
    return position


class _PositionReport:
    """One acknowledged request. The ZX reports state 0 in both directions."""

    # In the recorded closing trace the first idle read was still one count
    # above the final value 20 ms later. Use device feedback time, not poll count.
    SETTLE_S = 0.040

    def __init__(self, start, target, ack_s, *, sft_feedback=False):
        self.start = start
        self.target = target
        self.sft_feedback = sft_feedback
        self.last_s = ack_s
        self.last_seq = 0
        self.saw_travel = False
        self.candidate = None
        self.since = None

    def settled(self, state, actual):
        stamp = state.received_at_s
        if stamp <= self.last_s or state.sequence <= self.last_seq:
            return False
        self.last_s, self.last_seq = stamp, state.sequence
        delta = self.target - self.start
        moved = (actual - self.start) * delta > 0
        idle = state.plus_status.dof_state == 2 and state.raw_state[32] == 0
        if not idle and moved:
            self.saw_travel = True
        # The closed reading 0 represents SDK target 1. Never use the
        # clipped value for measuring an offset from any other request.
        exact = actual == self.target or (actual == 0 and self.target == 1)
        # Retain the diagnostic's directional offsets. In attended SFT use
        # the same tolerance on both sides, still requiring observed travel.
        offset = self.target - actual
        if self.sft_feedback:
            near = abs(offset) <= SFT_GRIP_TOLERANCE
        else:
            near = offset == 1 or (delta > 0 and offset == 2)
        measured = self.saw_travel and moved and actual > 0 and near
        if not idle or not (exact or measured):
            self.candidate = self.since = None
            return False
        if actual != self.candidate:
            self.candidate, self.since = actual, stamp
            return False
        return stamp - self.since >= self.SETTLE_S


class CoordinatedBlock:
    """A single frozen response. Arm and gripper cannot overtake a pending send."""

    def __init__(self, actions, snapshot, state, cfg, now, *, merge_one_count=False, anchor=None,
                 settled_grip=None):
        self.cfg = cfg
        self.actions = np.array(actions, dtype=float, copy=True)
        self.snapshot = snapshot
        start = check_plus(state, stationary=True)
        if check_plus(snapshot, stationary=True) != start:
            raise ExecutionFault('Gripper moved during inference; discard the observation')
        # The actual input/time remain those used for inference. Only the
        # interpolation start uses the independently confirmed idle state.
        self.anchor = anchor
        self._check_handoff(state, now)
        plan = plan_joint_chunk(self.actions, (anchor or snapshot).raw_state, state.raw_state, cfg,
                                observation_age_s=now-snapshot.received_at_s,
                                feedback_age_s=now-state.received_at_s)
        if plan.requires_refresh:
            raise ExecutionFault(f'New observation required before any command: {plan.reason}')
        # Reserve at least one command period. Actual ACKs, never the estimate,
        # release the next command. A late call stretches the joint clock.
        self.grip = plan_gripper(self.actions[:cfg.execute_steps, 7], initial_position=start,
                                 model_hz=cfg.model_hz, call_duration_s=1/cfg.command_hz,
                                 waypoint_times_s=plan.waypoint_ticks/cfg.command_hz,
                                 gripper_min=cfg.gripper_min, gripper_max=cfg.gripper_max,
                                 clip_to_range=cfg.gripper_clip_to_range, preserve_delta=True)
        self.plan = synchronize_joint_plan(plan, (g.at_s for g in self.grip.steps), cfg)
        self.tick = -1
        self.index = -1
        self.wait_since = None
        self.held_ticks = 0
        self.grip_requested = None
        self.grip_ack_s = None
        self.grip_actual = start
        # Only a verified endpoint can carry over (target, reading, idle start).
        # An ACK alone or an equal position after intervening motion is insufficient.
        self.settled_grip = settled_grip if merge_one_count else None
        if self.settled_grip is not None and self.settled_grip[1:] != (start, state.grip_idle_since):
            raise ExecutionFault('Gripper changed since confirmed arrival')
        self.position_report = None
        self.grip_results = []
        self.merge_one_count = merge_one_count
        self.merged_gripper_steps = []
        self.grip_requests = 0
        self.grip_replies = 0
        self.last_target = None
        self.endpoint = None
        self.endpoint_feedback = None
        self.endpoint_near_s = None
        self.peak_tracking_deg = 0.
        self.paced_ticks = 0
        self.endpoint_ticks = 0
        self.reused_feedback_ticks = 0
        self.last_feedback = None

    def _check_handoff(self, state, now):
        if self.anchor is None:
            return
        from client.handoff import check_transition
        if state.sequence < self.anchor.sequence or state.received_at_s < self.anchor.received_at_s:
            raise ExecutionFault('Regressed feedback after endpoint confirmation')
        for live in (self.anchor, state):
            reason = check_transition(self.snapshot, live, self.actions, self.cfg, now)
            if reason:
                raise RefreshCandidate(reason)

    def joint_returned(self, stamp, state):
        self.last_feedback = (state.sequence, state.received_at_s)
        # Anchor once, after the first successful write of the terminal node.
        if self.tick == len(self.plan.joints_deg)-1 and self.endpoint is None:
            cfg = self.cfg
            self.endpoint = JointRest(stamp, target=self.last_target,
                                      tolerance=min(cfg.max_joint_speed_deg_s/cfg.command_hz,
                                                    cfg.max_joint_step_deg, cfg.max_tracking_error_deg))

    def acknowledged(self, sent, now):
        if self.grip_requested is None or sent != self.grip_requested.target or self.grip_ack_s is not None:
            raise ExecutionFault("Unexpected gripper settings acknowledgement")
        self.grip_ack_s = now
        self.position_report = _PositionReport(self.grip_actual, sent, now,
                                               sft_feedback=self.merge_one_count)
        self.grip_replies += 1

    def _merge_reason(self, step, actual, state):
        # The existing merge_one_count option selects attended SFT only.
        if (not self.merge_one_count or not step.send
                or state.plus_status.dof_state != 2 or state.raw_state[32] != 0):
            return None
        if self.settled_grip == (step.target, actual, state.grip_idle_since):
            return 'settled_repeat'
        delta = step.target - actual
        if abs(delta) <= 1:
            return 'one_count'
        # Only extend merging for optional intermediate positions. The planner
        # preserves turns, endpoints and required spacing as key requests.
        if step.key or abs(delta) > SFT_GRIP_TOLERANCE:
            return None
        for later in self.grip.steps[step.index+1:]:
            progress = (later.target - step.target) * delta
            if progress < 0:
                break
            if later.send:
                return 'small_intermediate' if progress > 0 else None
        return None

    def _wait(self, now, reason):
        if self.tick < 0:
            raise ExecutionFault("Tracking changed before the first synchronized write")
        if self.wait_since is None:
            self.wait_since = now
        if now - self.wait_since >= self.cfg.max_observation_age_s:
            raise ExecutionFault(f"Cannot progress using the current response: {reason}")
        self.held_ticks += 1
        return self.last_target, None

    def next_target(self, state, now, history=()):
        """Return (arm target or None for end, new waypoint or None).

        Called under the controller condition. Only commit a new gripper
        request to the worker after the corresponding joint call returns.
        """
        actual = check_plus(state)
        cfg = self.cfg
        if getattr(state, 'arm_mode', None) not in (None, 0, 5):
            raise ExecutionFault('Unexpected arm mode during joint playback')
        if self.tick < 0:
            if getattr(state, "arm_mode", None) not in (None, 0):
                raise ExecutionFault("Expected idle arm at first dispatch")
            self._check_handoff(state, now)
            reason = check_joint_start(self.actions, (self.anchor or self.snapshot).raw_state, state.raw_state, cfg,
                                       observation_age_s=now-self.snapshot.received_at_s,
                                       feedback_age_s=now-state.received_at_s,
                                       planned_start_deg=self.plan.joints_deg[0])
            if reason or check_plus(state, stationary=True) != self.grip_actual:
                raise ExecutionFault(f"Start changed before first send: {reason or 'gripper_drift'}")
        else:
            error = float(np.max(np.abs(self.last_target - state.raw_state[:7])))
            self.peak_tracking_deg = max(self.peak_tracking_deg, error)
            if error > cfg.max_tracking_error_deg:
                raise ExecutionFault("Tracking lost during free-space probe")
            if self.last_feedback is not None:
                seq, stamp = self.last_feedback
                if state.sequence < seq or state.received_at_s < stamp:
                    raise ExecutionFault('Joint feedback regressed during playback')
                if state.sequence == seq or state.received_at_s == stamp:
                    self.reused_feedback_ticks += 1
                    return self._wait(now, 'waiting for fresh feedback from arm')

        if self.grip_requested is not None:
            if self.grip_ack_s is None or state.received_at_s <= self.grip_ack_s:
                return self._wait(now, 'waiting for setting ACK and fresh feedback')
            if not self.position_report.settled(state, actual):
                return self._wait(now, f'gripper position not reached: start={self.grip_actual}, '
                                  f'target={self.grip_requested.target}, actual={actual}, '
                                  f'state={state.plus_status.dof_state}')
            self.grip_results.append(dict(
                model_step=self.grip_requested.index, start=self.grip_actual,
                target=self.grip_requested.target, actual=actual,
                error=actual-self.grip_requested.target,
                ack_s=self.grip_ack_s, settled_s=state.received_at_s))
            if self.merge_one_count and state.grip_idle_since is not None:
                self.settled_grip = (self.grip_requested.target, actual, state.grip_idle_since)
            self.grip_actual = actual
            self.position_report = None
            self.grip_requested = self.grip_ack_s = None
            self.wait_since = None
        elif actual != self.grip_actual or state.plus_status.dof_state != 2 or state.raw_state[32] != 0:
            raise ExecutionFault('Unrequested gripper movement during probe')
        if self.settled_grip is not None and self.settled_grip[2] != state.grip_idle_since:
            raise ExecutionFault('Unrequested gripper movement since confirmed arrival')

        next_tick = self.tick + 1
        if next_tick == len(self.plan.joints_deg):
            if self.endpoint is None:
                raise ExecutionFault('Final joint write has not returned')
            settled = self.endpoint.update(state, history)
            if (self.endpoint_near_s is None and self.endpoint.error is not None
                    and self.endpoint.error <= self.endpoint.tolerance):
                # Allow a separate, bounded settling period once, after
                # approaching the goal. Oscillation cannot renew this budget.
                self.endpoint_near_s = state.received_at_s
                self.wait_since = None
            if not settled:
                self.endpoint_ticks += 1
                return self._wait(now, f'joint endpoint not settled, residual={self.endpoint.error}')
            self.endpoint_feedback = self.endpoint.report()
            return None, None
        q = self.plan.joints_deg[next_tick]
        if self.tick >= 0:
            paced = tracking_step(self.last_target, q, state.raw_state[:7], cfg)
            if paced is not q:
                self.last_target = paced
                self.paced_ticks += 1
                return self._wait(now, 'waiting for tracking feedback')
        if np.max(np.abs(q - state.raw_state[:7])) > cfg.max_tracking_error_deg:
            return self._wait(now, 'waiting for tracking feedback')
        self.wait_since = None
        self.last_target = q
        self.tick = next_tick
        if self.tick != self.plan.waypoint_ticks[self.index+1]:
            return q, None
        self.index += 1
        step = self.grip.steps[self.index]
        # Compare to confirmed physical feedback, never to the previous
        # prediction. A sequence of single-count changes can still accumulate
        # into a real command. Skipped requests are never reported as arrivals.
        reason = self._merge_reason(step, actual, state)
        if reason is not None:
            self.merged_gripper_steps.append(dict(model_step=step.index, raw=step.raw,
                                                  target=step.target, measured=actual,
                                                  reason=reason))
            step = replace(step, send=False)
        if step.send:
            self.settled_grip = None
            self.grip_requested = step
            self.grip_requests += 1
        return q, step

    def summary(self):
        return dict(mode='sft_feedback' if self.merge_one_count else 'synchronized_free_space',
                    gripper_tolerance_counts=SFT_GRIP_TOLERANCE if self.merge_one_count else None,
                    merged_gripper_steps=list(self.merged_gripper_steps), planned_arm_ticks=len(self.plan.joints_deg),
                    paced_ticks=self.paced_ticks, endpoint_ticks=self.endpoint_ticks,
                    reused_feedback_ticks=self.reused_feedback_ticks,
                    endpoint_feedback=self.endpoint_feedback, endpoint_near_s=self.endpoint_near_s,
                    peak_tracking_deg=self.peak_tracking_deg,
                    held_ticks=self.held_ticks, gripper_requests=self.grip_requests,
                    gripper_replies=self.grip_replies, last_gripper_feedback=self.grip_actual,
                    gripper_results=list(self.grip_results))
