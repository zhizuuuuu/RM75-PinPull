"""Read-only first-closure evidence. All timestamps are host monotonic seconds.

One tracker per start, from the stationary baseline, in packet/ACK time order.
The owner must latch external faults via stop(), and under its controller lock
verify the arm endpoint, retire the SFT tail and check queues and ownership
before certifying ready. This module never clears a fault or sends a target.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from ..design import keys, name, number, require


SCHEMA = "first-closure-handoff-v1"
_CONFIG = ("min_open_counts", "min_close_counts", "max_gap_s")
_GATE = ("ready_s", "controller_ready_ref", "closure_ref", "visual_s",
         "ready", "pending", "protected", "assisted", "at_target")
_PACKET = ("seq", "time_s", "opening", "speed", "arm_mode", "joint_still",
           "system", "online_code", "dof_error", "dof_state")
# Match the attended SFT arrival tolerance and the two feedback windows.
_TOL = 2
_SETTLE = .040
_REST = .100


def packet(snapshot):
    """Project RobotSnapshot into JSON scalars, without importing a driver."""
    x, plus = snapshot.raw_state, snapshot.plus_status
    require(len(x) == 56 and all(math.isfinite(v) for v in x), "invalid state56")
    return dict(seq=snapshot.sequence, time_s=snapshot.received_at_s,
                opening=float(x[7]), speed=float(x[32]), arm_mode=snapshot.arm_mode,
                joint_still=all(v == 0 for v in x[19:26]),
                **{k: getattr(plus, k, None) for k in _PACKET[-4:]})


class ClosureTracker:
    """Record each issued gripper ACK and *all* feedback, including across blocks.

    Travel thresholds are explicit protocol inputs. Both must exceed the
    combined endpoint tolerance. They cannot establish grasp or contact.
    """

    def __init__(self, *, min_open_counts, min_close_counts, max_gap_s):
        for v in (min_open_counts, min_close_counts):
            require(type(v) is int and 2 * _TOL < v <= 1000, "invalid travel threshold")
        number(max_gap_s, "max_gap_s", 1e-6, .05)
        self._config = dict(min_open_counts=min_open_counts, min_close_counts=min_close_counts,
                            max_gap_s=max_gap_s)
        self._events = []
        self._previous = self._pending = None
        self._baseline = self._peak = self._settled = None
        self._lowest_close = None
        self._candidate = self._rest = None
        self._closure = self._confirmed = None
        self._blocked = None

    def stop(self, reason):
        """An external stop, callback error or takeover permanently closes this epoch."""
        if self._blocked is None:
            self._blocked = str(reason) or "stopped"

    def _accept(self, event, *, command):
        require(self._blocked is None, f"handoff blocked: {self._blocked}")
        try:
            if command:
                self._command(event)
            else:
                self._sample(event)
        except ValueError as exc:
            self.stop(exc)
            raise
        self._events.append(event.copy())

    def feed(self, row):
        self._accept(row, command=False)

    def ack(self, target, ack_s, *, final=False):
        """final marks an explicit terminal inward request, never a generic block end."""
        self._accept(dict(target=target, ack_s=ack_s, final=final), command=True)

    def _command(self, event):
        keys(event, ("target", "ack_s", "final"))
        target = event["target"]
        require(type(target) is int and 1 <= target <= 1000, "invalid gripper target")
        require(type(event["final"]) is bool, "missing terminal flag")
        require(self._previous is not None and self._pending is None
                and self._closure is None, "unexpected gripper ACK")
        age = number(event["ack_s"], "ack_s") - self._previous["time_s"]
        require(0 < age <= self._config["max_gap_s"], "ACK without recent baseline")
        require(not event["final"] or target < self._settled, "terminal request not inward")
        self._pending = event
        self._travel = False
        self._furthest = self._settled
        self._candidate = None

    def _sample(self, row):
        keys(row, _PACKET)
        stamp = number(row["time_s"], "time_s")
        pos = number(row["opening"], "opening", 0, 1000)
        require(type(row["seq"]) is int and row["seq"] >= 0, "invalid sequence")
        require(type(row["joint_still"]) is bool, "missing joint speed evidence")
        require(all(type(row[k]) is int and row[k] == 0
                    for k in ("system", "online_code", "dof_error")), "RM+ fault or unavailable")
        require(type(row["dof_state"]) is int and row["dof_state"] in (0, 1, 2),
                "RM+ force stop or unavailable")
        require(type(row["arm_mode"]) is int and row["arm_mode"] in (0, 5),
                "arm stopped or mode unknown")
        speed = number(row["speed"], "speed", low=-math.inf)
        idle = row["dof_state"] == 2 and speed == 0
        if self._previous is None:
            require(idle, "no stationary gripper baseline")
            self._baseline = self._peak = self._settled = pos
        else:
            gap = stamp - self._previous["time_s"]
            require(row["seq"] == self._previous["seq"] + 1
                    and 0 < gap <= self._config["max_gap_s"], "feedback gap or regression")
        if self._pending is None:
            require(idle and pos == self._settled, "unpaired gripper position or status change")
        else:
            self._arrival(stamp, pos, idle)
        if self._closure is not None and row["arm_mode"] == 0 and row["joint_still"]:
            if self._rest is None:
                self._rest = stamp
        else:
            self._rest = None
        self._previous = row.copy()

    def _arrival(self, stamp, pos, idle):
        # As in CoordinatedBlock, an ACK never proves physical travel. An
        # offset endpoint needs observed motion in the requested direction.
        cmd = self._pending
        require(stamp > cmd["ack_s"], "feedback predates ACK")
        target = cmd["target"]
        # A second attempt hidden between two settled readouts would invalidate
        # the first-close boundary. Reject an unexplained reversal even if the
        # final readout eventually matches the request.
        if self._lowest_close is not None:
            require(pos <= self._lowest_close + _TOL, "reopening after first close")
            self._lowest_close = min(self._lowest_close, pos)
        if target < self._settled:
            require(pos <= self._furthest + _TOL, "reversal during inward request")
            self._furthest = min(self._furthest, pos)
        else:
            require(pos >= self._furthest - _TOL, "reversal during outward request")
            self._furthest = max(self._furthest, pos)
        moved = (pos - self._settled) * (target - self._settled) > 0
        self._travel |= moved and not idle
        exact = pos == target or (target == 1 and pos == 0)
        near = self._travel and moved and pos > 0 and abs(pos - target) <= _TOL
        if not idle or not (exact or near):
            self._candidate = None
            return
        if self._candidate is None or self._candidate[0] != pos:
            self._candidate = pos, stamp
            return
        if stamp - self._candidate[1] < _SETTLE:
            return
        self._peak = max(self._peak, pos)
        if self._peak - pos >= self._config["min_close_counts"]:
            require(self._peak - self._baseline >= self._config["min_open_counts"],
                    "closing without confirmed opening")
            if self._lowest_close is None:
                self._lowest_close = pos
        if cmd["final"]:
            require(moved and self._peak - pos >= self._config["min_close_counts"],
                    "no confirmed first inward travel")
            # Start of the final stable measured run, separate from the time
            # this can first be known online and from the controller release.
            self._closure = self._candidate[1]
            self._confirmed = stamp
        self._settled = pos
        self._pending = None

    def _boundary(self, gate):
        keys(gate, _GATE)
        require(self._blocked is None, f"handoff blocked: {self._blocked}")
        require(gate["protected"] is False and gate["assisted"] is False,
                "protection or takeover not excluded")
        require(gate["pending"] is False and gate["ready"] is True,
                "control ownership or queue not cleared")
        require(self._pending is None and self._closure is not None, "no completed first closure")
        last = self._previous["time_s"]
        ready = number(gate["ready_s"], "ready_s", last, last + self._config["max_gap_s"])
        require(self._rest is not None and last - self._rest >= _REST, "arm not continuously idle")
        require(gate["at_target"] is True, "no visual confirmation at designated target")
        number(gate["visual_s"], "visual_s", self._confirmed, ready)
        return dict(closure_s=self._closure, closure_ref=name(gate["closure_ref"], "closure_ref"),
                    ready_s=ready, controller_ready_ref=name(gate["controller_ready_ref"],
                                                           "controller_ready_ref"))

    def handoff(self, *, ready_s, controller_ready_ref, closure_ref, visual_s,
                ready, pending, protected, assisted, at_target):
        """Seal once. at_target requires online visual support for this closure.

        closure_ref identifies the visual and feedback evidence. The separate
        controller reference must cover endpoint confirmation, ownership and
        absence of queued/in-flight commands. Neither flag is inferred from idle.
        """
        gate = dict(ready_s=ready_s, controller_ready_ref=controller_ready_ref,
                    closure_ref=closure_ref, visual_s=visual_s, ready=ready, pending=pending,
                    protected=protected, assisted=assisted, at_target=at_target)
        try:
            self._boundary(gate)
        finally:
            self.stop("handoff attempt consumed")
        return dict(schema=SCHEMA, config=self._config, events=self._events, gate=gate)


def verify_handoff(proof):
    """Recompute the boundary from archived evidence, ignoring no bad packets."""
    keys(proof, ("schema", "config", "events", "gate"), ("origin",))
    require(proof["schema"] == SCHEMA, "unknown closure schema")
    keys(proof["config"], _CONFIG)
    tracker = ClosureTracker(**proof["config"])
    require(isinstance(proof["events"], list), "missing closure timeline")
    for event in proof["events"]:
        tracker._accept(event, command=isinstance(event, dict) and "ack_s" in event)
    return tracker._boundary(proof["gate"])


def _historical_packets(folder, trace):
    """Replay the observed interval only. Do not fill missing ACKs from SDK returns."""
    import numpy as np

    with (folder / "events.jsonl").open(encoding="utf-8-sig") as f:
        events = [json.loads(line) for line in f]
    starts = [e for e in events if e["event"] == "verified_idle_start"]
    require(len(starts) == 1, "no_unique_verified_start")
    start = starts[0]
    stop = min((e["monotonic_s"] for e in events
                if e["event"] in ("operator_stop", "arm_stop_requested")), default=math.inf)
    with np.load(folder / "feedback.npz", allow_pickle=False) as f:
        speeds = f["state"][:, 19:26]
    feedback = trace["feedback"]
    require(len(speeds) == len(feedback), "feedback_unavailable")
    calls = [c for c in trace["calls"] if c["ack_s"] is not None and c["settled_seq"] is not None]
    # Smallest threshold outside combined tolerance, only for negative replay.
    tracker = ClosureTracker(min_open_counts=5, min_close_counts=5, max_gap_s=.05)
    j = 0
    first = None
    count = 0
    for sample, speed in zip(feedback, speeds):
        if sample["seq"] < start["sequence"] or sample["time_s"] >= stop:
            continue
        if first is None:
            require(sample["seq"] == start["sequence"] and sample["time_s"] == start["feedback_s"],
                    "missing_start_packet")
            first = sample["seq"]
        while j < len(calls) and calls[j]["ack_s"] < sample["time_s"]:
            # An SFT chunk endpoint has no terminal closure designation.
            tracker.ack(calls[j]["sent"], calls[j]["ack_s"])
            j += 1
        require(np.isfinite(speed).all(), "invalid_joint_speed")
        row = {k: sample[k] for k in _PACKET if k != "joint_still"}
        tracker.feed(dict(row, joint_still=bool((speed == 0).all())))
        count += 1
    require(count > 0 and j == len(calls), "missing_feedback_or_ack")
    return dict(first_seq=first, packets=count, paired_acks=j,
                measured_open_counts=tracker._peak - tracker._baseline,
                terminal_s=tracker._closure)


def replay_history(bench_dir):
    """Read the five original December SFT negatives. Never a source of new labels."""
    from ..mbrl.replay import audit, template
    from ..sft_trace import trace_session

    root = Path(bench_dir)
    reports = []
    for trial in (14, 25, 27, 33, 34):
        files = list(root.glob(f"20261218-{trial}-*/raw/*/*/feedback.npz"))
        require(len(files) == 1, f"expected one original SFT session for trial {trial}")
        folder = files[0].parent
        trace = trace_session(folder)
        info = trace["summary"]
        record = template()
        # No online decision, reservation, independent outcome or action is
        # reconstructed from later observations or the last model prediction.
        record.update(episode_id=info["episode_id"], source="sft", synthetic=False,
                      source_ref=folder.relative_to(root.parent).as_posix(), decision=None)
        reasons = audit(record)
        if not info["complete"]:
            reasons.append("operator_stop" if info["operator_stop"] else "interrupted")
        if not info["visited_points"]:
            reasons.append("no_visited_waypoint")
        if not info["sent_count"]:
            reasons.append("no_gripper_send")
        elif info["sent_count"] != info["settled_count"]:
            reasons.append("unconfirmed_gripper_arrival")
        drop = info["largest_drop_after_peak"]
        if drop is None or drop <= 2 * _TOL:
            reasons.append("no_drop_beyond_combined_tolerance")
        if info["feedback_error"] or info["feedback_invalid_count"]:
            reasons.append("feedback_error_time_unknown")
        packets = None
        try:
            packets = _historical_packets(folder, trace)
        except ValueError as exc:
            reasons.append(str(exc))
        reports.append(dict(
            trial=trial, source_ref=record["source_ref"], episode_id=record["episode_id"],
            visited=info["visited_points"], sent=info["sent_count"], settled=info["settled_count"],
            peak=info["feedback_peak"], drop=drop, stop_reason=info["stop_reason"],
            tracker=packets, issues=trace["issues"], reasons=reasons,
            closure_s=None, ready=False, eligible=not reasons))
    return reports
