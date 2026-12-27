"""One-way SFT cutoff. The isolated controller patch calls this before queueing.

A predicted turn is only a reason to retire the tail. It is never evidence
of a grasp or a licence to issue a command. No SDK or clock conversion.
"""
from dataclasses import replace

from ..design import name, number, require


class Boundary:
    def __init__(self, *, episode_id, synthetic, min_open_counts, min_close_counts, max_gap_s):
        for n in (min_open_counts, min_close_counts):
            require(type(n) is int and 4 < n <= 1000, "invalid excursion threshold")
        number(max_gap_s, "max_gap_s", low=1e-6, high=.05)
        self.config = dict(min_open_counts=min_open_counts, min_close_counts=min_close_counts,
                           max_gap_s=max_gap_s)
        self.initial = self.peak = None
        self.results = []
        self.cut = None
        require(type(synthetic) is bool, "missing source")
        self.origin = dict(episode_id=name(episode_id, "episode"), synthetic=synthetic)
        self.finished = self.claimed = False

    def limit(self, sync):
        """Only shorten a validated synchronized plan. No resampling or padding."""
        require(self.cut is None, "SFT retired")
        if self.initial is None:
            self.initial = self.peak = sync.grip_actual
            self.first_seq = sync.snapshot.sequence
        peak = max(self.peak, sync.grip_actual)
        targets = [s.target for s in sync.grip.steps]
        for i, target in enumerate(targets):
            peak = max(peak, target)
            if (peak - self.initial < self.config["min_open_counts"]
                    or peak - target < self.config["min_close_counts"]):
                continue
            # A repeated integer can be a pause mid-close, even at a key
            # waypoint. Inspect the next *different* value before cutting.
            following = next((v for v in targets[i+1:] if v != target), None)
            if following is not None and following < target:
                continue
            # At a block edge the continuation is unknown. Stop collecting
            # approach commands, but never infer a final request in that case.
            step = sync.grip.steps[i]
            n = i+1
            self.cut = dict(retained=n, discarded=len(targets)-n, target=target,
                            final_candidate=bool(n < len(targets) and step.key and step.send))
            plan = sync.plan
            tick = int(plan.waypoint_ticks[i])
            sync.plan = replace(plan, joints_deg=plan.joints_deg[:tick+1],
                                waypoint_ticks=plan.waypoint_ticks[:n],
                                duration_s=tick/sync.cfg.command_hz)
            sync.grip = replace(sync.grip, steps=sync.grip.steps[:n])
            return n
        return len(targets)

    def completed(self, sync, idle_report):
        """Called by the submitting thread only after playback completion."""
        require(not self.finished, "already retired")
        for result in sync.grip_results:
            self.results.append(dict(result))
            self.peak = max(self.peak, result["actual"])
        if self.cut is not None:
            self.finished = True
            last = sync.grip_results[-1] if sync.grip_results else {}
            self.cut["confirmed_request"] = bool(
                self.cut["final_candidate"] and idle_report and sync.endpoint_feedback
                and last.get("model_step") == self.cut["retained"]-1
                and last.get("target") == self.cut["target"]
                and last.get("actual") == sync.grip_actual)

    def proof(self, controller, *, visual_s, closure_ref, at_target, assisted,
              controller_ready_ref):
        """Reconstruct from the live callback buffer, including intervening packets."""
        from .closure import ClosureTracker, packet
        from shared import clock

        require(self.finished and self.cut["confirmed_request"], "no verified closing request")
        with controller._condition:
            require(not self.claimed, "handoff attempt consumed")
            self.claimed = True
            controller.check_health()
            p = controller._playback
            require(controller.boundary is self and p and p.completed and p.idle_report
                    and controller._verified_idle and not controller._arm_stop_attempted
                    and controller.between_chunks_ready and not controller._submit_lock.locked()
                    and not controller._gripper_inflight and controller._pending_gripper is None
                    and controller._observation is None and p.endpoint_sample is None
                    and not controller._dispatch_lock.locked(), "controller not available")
            controller._read_state()  # Includes callback error latch and age check.
            states = controller.robot.state_buffer.history()
            ready_s = clock.monotonic()
        states = [s for s in states if s.sequence >= self.first_seq]
        require(states and states[0].sequence == self.first_seq, "missing approach baseline")
        tracker = ClosureTracker(**self.config)
        j = 0
        for sample in states:
            while j < len(self.results) and self.results[j]["ack_s"] < sample.received_at_s:
                ack = self.results[j]
                j += 1
                tracker.ack(ack["target"], ack["ack_s"], final=j == len(self.results))
            tracker.feed(packet(sample))
        require(j == len(self.results), "missing post-ack feedback")
        controller.check_health()
        proof = tracker.handoff(ready_s=ready_s, controller_ready_ref=controller_ready_ref,
                               closure_ref=closure_ref, visual_s=visual_s, ready=True,
                               pending=False, protected=False, assisted=assisted, at_target=at_target)
        return dict(proof, origin=self.origin.copy())
