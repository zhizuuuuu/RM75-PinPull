"""One-way SFT -> local short segment -> retired. For the isolated candidate only.

No SDK, connection, startup or release code. The companion patch uses the existing
synchronized workers. Close is one position request on the same gripper worker.
No file I/O in worker hooks. A completed call is not evidence of travel.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace, asdict
from hashlib import sha256
from pathlib import Path
import sys
from threading import get_ident
from time import perf_counter

import numpy as np

from ..design import digest, name, number, require
from ..rl_bridge import closure, runtime
from . import front, visual


def local_chunk(reference, delta, opening):
    """Linear ramp on the chosen reference, fixed opening and zero reserved channels.

    The stock planner validates a full 50-point input. Its constant padded tail
    is removed from BOTH schedules before the worker can observe the playback.
    """
    ref = np.asarray(reference, dtype=np.float64)
    n = len(ref)
    require(1 <= n <= 50 and ref.shape == (n, 13) and np.isfinite(ref).all() and
            not ref[:, 8:].any(), 'malformed reference')
    q = np.asarray(delta, dtype=np.float64)
    require(q.shape == (7,) and np.isfinite(q).all(), 'malformed delta')
    out = np.zeros((50, 13))
    out[:n, :7] = ref[:, :7] + (np.arange(1, n+1)/n)[:, None] * q
    out[n:, :7] = out[n-1, :7]
    out[:, 7] = opening
    out.flags.writeable = False
    return out


def inward_boundary(steps, actual, *, min_close_counts, prior_peak=None):
    """Cut BEFORE a predicted closing run matching the existing excursion protocol.

    A shallow reversal during opening does not establish a close. Keep the stock
    synchronized worker responsible for *all* retained sends and its merge rules.
    Preserve the measured peak across blocks. The prediction is never a label.
    """
    require(type(min_close_counts) is int and 4 < min_close_counts <= 1000,
            'invalid excursion threshold')
    peak = actual if prior_peak is None else max(prior_peak, actual)
    first = None
    for i, step in enumerate(steps):
        if not step.send:
            continue
        if step.target >= peak:
            peak, first = step.target, None
        else:
            if first is None:
                first = i
            if peak-step.target >= min_close_counts:
                return first
    return len(steps)


def _prefix(sync, n):
    plan = sync.plan
    require(1 <= n <= len(sync.grip.steps) == len(plan.waypoint_ticks), 'bad prefix')
    tick = int(plan.waypoint_ticks[n-1])
    sync.plan = replace(plan, joints_deg=plan.joints_deg[:tick+1],
                        waypoint_ticks=plan.waypoint_ticks[:n], duration_s=tick/sync.cfg.command_hz)
    sync.grip = replace(sync.grip, steps=sync.grip.steps[:n])
    return n


def expected_tick(plan, previous, row, cfg):
    """Replay the same feedback pacing as CoordinatedBlock, including held ticks."""
    from client.joint_feedback import tracking_step
    tick = row['tick']
    if previous is None:
        require(tick == 0, 'missing first schedule tick')
        return plan[0]
    prior = previous['tick']
    seq = row['input_seq']
    require(seq >= previous['input_seq'] and row['feedback_s'] >= previous['feedback_s'],
            'regressed pre-call feedback')
    last = np.asarray(previous['target'])
    if seq == previous['input_seq'] or prior+1 == len(plan):
        require(tick == prior, 'advanced on repeated feedback or after endpoint')
        return last
    desired = plan[prior+1]
    measured = np.asarray(row['measured_deg'])
    target = tracking_step(last, desired, measured, cfg)
    if target is desired and np.max(np.abs(desired-measured)) > cfg.max_tracking_error_deg:
        target = last
    require(tick == prior + int(target is desired), 'unverified schedule advance')
    return target


class LocalChannel:
    def __init__(self, config, *, episode_id, close_target, thresholds, deadline_s,
                 stopped, guard, implementation):
        self.config = deepcopy(front.config(config))
        require(config['schema'] == visual.SCHEMA and 'depth' in config['visual'],
                'expected paired local protocol')
        self.episode = name(episode_id, 'episode')
        self.synthetic = config['synthetic']
        self.deadline = number(deadline_s, 'deadline')
        self.thresholds = deepcopy(thresholds)
        closure.ClosureTracker(**self.thresholds)
        require(type(close_target) is int and 1 <= close_target <= 1000, 'bad close target')
        self.close_target = close_target
        self.release = dict(schema='rm75-local-channel-1', synthetic=self.synthetic,
                            config=digest(config), close_target=close_target, thresholds=deepcopy(thresholds),
                            implementation=name(implementation, 'implementation'))
        self._seal = digest(self.release)
        self._authorized()
        self._stopped, self.guard = stopped, guard
        self.controller = None
        self._caller = get_ident()
        self.mode = 'approach'
        self.peak = None
        self.first_seq = self.plan = self.chunk = self.cut = self.nodes = None
        self.joints, self.grips = [], []
        self.first_grip = 0
        self.action = self.expires = None

    def _authorized(self):
        require(self.synthetic is self.release['synthetic'] and
                self._seal == digest(self.release) and
                self.release['config'] == digest(self.config) and
                self.release['thresholds'] == self.thresholds and
                self.release['close_target'] == self.close_target, 'changed release')
        require(self.synthetic or self._seal in runtime.FIELD_RELEASES, 'no accepted field release')

    def bind(self, ctrl):
        self._authorized()
        require(self.controller is None, 'cannot reuse channel')
        code = Path(sys.modules[type(ctrl).__module__].__file__)
        require(sha256(code.read_bytes()).hexdigest() == self.release['implementation'],
                'unmatched controller code')
        cfg = asdict(ctrl.config)
        self.profile = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in cfg.items()}
        if self.synthetic:
            require(all(getattr(x, 'synthetic', None) is True for x in
                        (ctrl.robot, ctrl.gripper_robot)), 'fixture requires synthetic robot')
        else:
            require(self.config['versions']['controller'] == digest(dict(
                implementation=self.release['implementation'], profile=self.profile)),
                'unapproved execution configuration')
            require(ctrl.gripper_robot.config.get('gripper_setting_ack') is True,
                    'missing position setting reply')
        require(ctrl.config.gripper_min <= self.close_target <= ctrl.config.gripper_max,
                'would clip closing target')
        self.controller = ctrl

    @property
    def approach(self):
        return self.mode == 'approach'

    def check(self):
        require(not self._stopped.is_set() and self.mode != 'aborted', 'latched stop')
        self.controller.check_health()
        state = self.guard()
        require(state['assisted'] is False and state['protected'] is False and
                state['exclusive'] is True, 'takeover, protection or competing owner')
        require(perf_counter() <= self.deadline, 'episode expired')

    def permit(self, operation):
        self._authorized()
        self.check()
        if self.approach and operation=='capture':
            with self.controller._condition:
                p = self.controller._playback
                if p is not None and p.completed and p.idle_report:
                    for g in p.coordinated.grip_results:
                        self.peak = max(self.peak, g['actual'])
        require(get_ident() == self._caller and (self.mode == operation or
                (self.approach and self.cut is None)), 'inactive or competing owner')

    def prepare(self, sync):
        """Called under the controller condition before publishing a playback."""
        self.permit('refine')
        if self.approach:
            if self.first_seq is None:
                self.first_seq = sync.snapshot.sequence
            # Never enqueue a predicted closing tail in the approach. A cut
            # does not by itself authorize a local observation or a close.
            self.peak = max(self.peak or 0, sync.grip_actual)
            n = inward_boundary(sync.grip.steps, sync.grip_actual, prior_peak=self.peak,
                                min_close_counts=self.thresholds['min_close_counts'])
            if n < len(sync.grip.steps):
                self.cut = dict(retained=n, discarded=len(sync.grip.steps)-n)
                return _prefix(sync, n) if n else 0
            return n
        require(self.plan is None and np.array_equal(sync.actions, self.chunk)
                and not sync.grip.commands, 'unexpected local arm or gripper plan')
        n = _prefix(sync, self.config['visual']['segment_length'])
        self.nodes = sync.plan.waypoint_ticks.tolist()
        self.plan = sync.plan.joints_deg.copy()
        require(np.array_equal(self.plan[sync.plan.waypoint_ticks], self.chunk[:n, :7]),
                'planner changed reference nodes')
        self.plan.flags.writeable = False
        return n

    def _entry(self, mode, first):
        self.check()
        require(self.approach or self.mode == mode, 'unowned native write')
        at = perf_counter()
        require(at <= self.deadline and (self.approach or not first or at <= self.expires),
                'expired at native entry')
        return at

    def before_joint(self, sync, target, state):
        if self.approach:
            self._entry('refine', False)
            return
        previous = self.joints[-1] if self.joints else None
        row = dict(tick=int(sync.tick), target=target.tolist(), input_seq=int(state.sequence),
                   feedback_s=state.received_at_s, measured_deg=state.raw_state[:7].tolist(),
                   adapter_float32_deg=np.asarray(target, dtype=np.float32).tolist(), returned_s=None)
        planned = expected_tick(self.plan, previous, row, sync.cfg)
        require(np.array_equal(target, planned), 'uncommitted joint target')
        row['planned_deg'] = planned.tolist()
        row['entered_s'] = self._entry('refine', not self.joints)
        self.joints.append(row)

    def joint_returned(self, stamp):
        if not self.approach:
            self.joints[-1]['returned_s'] = stamp

    def before_grip(self, target, mapped):
        if not self.approach:
            require(self.mode == 'close' and mapped == target == self.close_target and
                    len(self.grips) == self.first_grip, 'unmatched gripper call')
            self.stationary_since(self.anchor, self.controller._read_state())
        self.grips.append(dict(requested=float(target), mapped=int(mapped),
                               entered_s=self._entry('close', True), sent=None, returned_s=None))

    def grip_returned(self, sent, stamp):
        self.grips[-1].update(sent=sent, returned_s=stamp)
        require(type(sent) is int and sent == self.grips[-1]['mapped'], 'position reply changed')

    def _idle_sample(self, sample, opening=None):
        from client.coordinated import check_plus
        pos = check_plus(sample, stationary=True)
        require(sample.arm_mode == 0 and not np.any(sample.raw_state[19:26]) and
                (opening is None or pos == opening), 'not at verified idle')
        return pos

    def idle(self):
        c = self.controller
        self.check()
        require(c.between_chunks_ready and c._verified_idle and not c._arm_stop_attempted
                and not c.gripper_inflight and c._pending_gripper is None
                and (c._playback is None or (c._playback.completed and c._playback.idle_report
                     and c._playback.endpoint_sample is None)), 'pending or unverified controller')

    def claim(self):
        self._authorized()
        require(get_ident() == self._caller, 'competing caller')
        c = self.controller
        with c._submit_lock, c._condition:
            self.idle()
            require(self.approach and self.first_seq is not None and c._observation is None
                    and (c._playback is not None or (self.cut and self.cut['retained']==0))
                    and self.grips, 'missing approach and opening')
            self._idle_sample(c._read_state())
            self.mode = 'capture'
            self.first_grip = len(self.grips)
            self.joints = []

    def stationary_since(self, sample, latest, *, check_opening=True):
        """Use the stock endpoint tolerance. Polling the same callback is legal."""
        c = self.controller
        cfg = c.config
        tol = min(cfg.max_joint_speed_deg_s/cfg.command_hz,
                  cfg.max_joint_step_deg, cfg.max_tracking_error_deg)
        rows = [s for s in c._recent_feedback() if sample.sequence < s.sequence <= latest.sequence]
        if not rows or rows[0].sequence != sample.sequence+1:
            if latest.sequence > sample.sequence:
                rows = [s for s in c.robot.state_buffer.history()
                        if sample.sequence < s.sequence <= latest.sequence]
        require(latest.sequence >= sample.sequence and
                len(rows) == latest.sequence-sample.sequence, 'stationary interval missing')
        prev = sample
        for row in rows:
            require(row.sequence == prev.sequence+1 and
                    0 < row.received_at_s-prev.received_at_s <= self.thresholds['max_gap_s'],
                    'stationary feedback gap')
            if check_opening:
                self._idle_sample(row, sample.raw_state[7])
            require(row.arm_mode == 0 and not np.any(row.raw_state[19:26]) and
                    np.max(np.abs(row.raw_state[:7]-sample.raw_state[:7])) <= tol,
                    'arm drift during stationary interval')
            prev = row
        require(np.array_equal(latest.raw_state,prev.raw_state) and
                latest.received_at_s==prev.received_at_s, 'changed idle packet')

    def _consume(self, sample):
        c = self.controller
        self.idle()
        obs = c._observation
        require(obs is not None and obs[:2] == (sample.sequence, sample.received_at_s)
                and np.array_equal(obs[2], sample.raw_state) and c._playback is None,
                'changed frozen observation')
        self.stationary_since(sample, c._read_state())
        c._observation = c._observation_expires_s = None

    def begin(self, item, sample, reference, response_s):
        """One verified submission. The existing workers alone enter the SDK."""
        self.permit('capture')
        action = deepcopy(item['proposal'])
        front.vector(self.config, action)
        self.expires = number(item['expires_s'], 'start deadline', perf_counter(), self.deadline)
        self.plan, self.joints, self.action = None, [], action
        self.nodes = None
        self.anchor = sample
        self.mode = action['mode']
        self.start_opening = self._idle_sample(sample)
        c = self.controller
        if self.mode == 'refine':
            self.stationary_since(sample, c._read_state())
            self.chunk = local_chunk(reference, action['delta'], self.start_opening)
            result = c.execute_chunk(self.chunk, sample, response_s)
            self.idle()
            require(result.get('executed_steps') == len(reference) and result.get('idle_report')
                    and self.joints and self.joints[-1]['tick'] == len(self.plan)-1,
                    'missing verified short endpoint')
            trace = c._command_trace
            captured = list(trace.rows)[-len(self.joints):]
            require(not trace.errors and trace.count == len(trace.rows) and
                    len(captured) == len(self.joints) and
                    all(seq == j['input_seq'] and t >= j['returned_s'] and
                        np.array_equal(q, j['target']) for (t, seq, q), j in zip(captured, self.joints)),
                    'command trace not confirmed')
            return self.joints[0]['entered_s'], self.joints[-1]['returned_s']
        with c._submit_lock, c._condition:
            self._consume(sample)
            at = self._entry(self.mode, True)
            if self.mode == 'observe':
                return at, at
            require(self.start_opening - self.close_target >= self.thresholds['min_close_counts'],
                    'insufficient closing excursion')
            c._pending_gripper = self.close_target
            c._condition.notify_all()
            while c._pending_gripper is not None or c.gripper_inflight:
                self.check()
                c._condition.wait(timeout=1/c.config.command_hz)
            self.check()
            require(len(self.grips) == self.first_grip+1 and
                    self.grips[-1]['sent'] == self.close_target, 'no closing reply')
            return self.grips[-1]['entered_s'], self.grips[-1]['returned_s']

    def settle(self, ack):
        from client.coordinated import _PositionReport, check_plus
        from client.joint_feedback import JointRest
        c = self.controller
        if self.mode != 'refine':
            rest = JointRest(ack, require_idle=True) if self.mode == 'observe' else None
            report = (_PositionReport(self.start_opening, self.close_target, ack, sft_feedback=True)
                      if self.mode == 'close' else None)
            last = ack
            while True:
                self.check()
                sample = c._read_state()
                require(sample.received_at_s-ack <= c.config.max_observation_age_s, 'no measured arrival')
                rows = [r for r in c._recent_feedback() if last < r.received_at_s <= sample.received_at_s]
                ok = False
                for row in rows:
                    pos = check_plus(row)
                    require(row.arm_mode == 0 and not np.any(row.raw_state[19:26]),
                            'arm motion during stationary action')
                    if report is None:
                        self._idle_sample(row, self.start_opening)
                        ok = True
                    else:
                        ok = report.settled(row, pos)
                        # A stationary arm before gripper arrival cannot count
                        # towards the post-closure ownership window.
                        if not ok:
                            rest = None
                        elif rest is None:
                            rest = JointRest(row.received_at_s, require_idle=True)
                    last = row.received_at_s
                if rest is not None and rest.update(sample, rows) and ok and last == sample.received_at_s:
                    break
                c._stop_event.wait(1/c.config.command_hz)
        self.idle()
        self.mode = 'capture'

    def retire(self, sample):
        self.permit('capture')
        c = self.controller
        with c._submit_lock, c._condition:
            self._consume(sample)
            require(self.action['mode'] == 'close', 'no terminal close')
            self.mode = 'retired'

    def abort(self):
        if self.mode != 'aborted':
            self.mode = 'aborted'
            self._stopped.set()
            self.controller.request_stop()
