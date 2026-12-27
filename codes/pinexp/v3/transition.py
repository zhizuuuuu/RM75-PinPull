"""Collect an approach prefix in an isolated synchronized SFT controller.

No robot imports, dispatch function, skill release, or positive training label.
The preclose and postclose runs are distinct sessions. Reading a record gives
an offline observation and the retired reference, never an executable queue.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from ..design import keys, load_json, name, number, require
from ..rl_bridge.boundary import Boundary
from ..rl_bridge.capture import CAMERAS
from ..rl_bridge.commands import replay_command_history
from ..rl_bridge.transition import Transition as Draft

PROFILE = "rm75-v3-transition-v1"
PHASES = ("preclose", "postclose")
FILES = ("transition_input.npz", "feedback.npz", "feedback_status.json", "plus_status.npz",
         "arm_modes.npz", "joint_commands.npz", "control_timing.json", "events.jsonl",
         "logging_status.json", "completion.json", "config.json")


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class CollectionBoundary(Boundary):
    """Stop before an inward turn or immediately after its planned endpoint."""

    def __init__(self, *, phase, **kwargs):
        require(phase in PHASES, "unknown collection phase")
        super().__init__(**kwargs)
        self.phase = phase

    def limit(self, sync):
        require(len(sync.grip.steps) == 50 and sync.cfg.execute_steps == 50, "expected full SFT plan")
        # Keep the original gripper schedule as read-only lookahead for the
        # existing merge rules. Only arm waypoint ticks can issue a request.
        if self.phase == "postclose":
            schedule = sync.grip
            retained = super().limit(sync)
            sync.grip = schedule
            return retained
        require(self.cut is None, "SFT retired")
        if self.initial is None:
            self.initial = self.peak = sync.grip_actual
            self.first_seq = sync.snapshot.sequence
        peak = max(self.peak, sync.grip_actual)
        for n, step in enumerate(sync.grip.steps):
            # A planned decrease after an opening is enough to retire a
            # reference. It cannot establish physical travel or alignment.
            if peak-self.initial >= self.config["min_open_counts"] and step.target < peak:
                self.cut = dict(retained=n, discarded=50-n, target=step.target,
                                final_candidate=False, confirmed_request=False)
                # Never substitute a hold or send the first closing point.
                require(n > 0, "inward turn at block start, no prefix to execute")
                tick = int(sync.plan.waypoint_ticks[n-1])
                sync.plan = replace(sync.plan, joints_deg=sync.plan.joints_deg[:tick+1],
                                    waypoint_ticks=sync.plan.waypoint_ticks[:n],
                                    duration_s=tick/sync.cfg.command_hz)
                return n
            peak = max(peak, step.target)
        return 50

    def proof(self, *args, **kwargs):
        raise ValueError("collection does not grant control ownership")


def _files(index):
    require(type(index) is int and 0 <= index <= 99999, "bad block index")
    return (*FILES, f"{index:05d}_actions.npz", f"{index:05d}_observation.npz",
            f"{index:05d}_prediction.json")


def _check_end(samples, expected, max_gap):
    require(bool(samples), "no feedback following endpoint")
    for s in samples:
        status = s.plus_status
        require(status is not None and status.dof_state == 2 and status.online_code == 0
                and status.system == status.dof_error == 0 and s.arm_mode == 0
                and s.raw_state[7] == expected and s.raw_state[32] == 0
                and not np.any(s.raw_state[19:26]), "endpoint not stationary or protected")
    for a, b in zip(samples, samples[1:]):
        require(b.sequence == a.sequence+1 and 0 < b.received_at_s-a.received_at_s <= max_gap,
                "gap after endpoint")


class Transition(Draft):
    """One instance per episode. Use only with the isolated execution patch."""

    def __init__(self, episode_id, config, *, synthetic):
        keys(config, ("profile", "phase", "source_ref", "min_open_counts", "min_close_counts", "max_gap_s"))
        require(config["profile"] == PROFILE, "wrong collection profile")
        name(config["source_ref"], "source_ref")
        self.config = dict(config)
        self.boundary = CollectionBoundary(
            episode_id=episode_id, synthetic=synthetic, phase=config["phase"],
            **{k: config[k] for k in ("min_open_counts", "min_close_counts", "max_gap_s")})
        self.consumed = False
        self.record = dict(schema=PROFILE, phase=config["phase"], **self.boundary.origin, protocol=self.config,
                           stage="approach", decision=None, dispatched=[], eligible_for_rl=False,
                           control_released=False, at_target=None, held=None, constrained=None)

    def capture(self, controller, cameras, session, *, result, index, limits, attendant, clock):
        """On the submitting thread, after execute_chunk returns and before cleanup."""
        try:
            return self._capture(controller, cameras, session, result, index, limits, attendant, clock)
        except BaseException:
            self.consumed = True
            self.record["stage"] = "rejected"
            raise

    def _capture(self, controller, cameras, session, result, index, limits, attendant, clock):
        _files(index)
        require(not self.consumed, "reused cutoff")
        require(controller.boundary is self.boundary and self.boundary.finished, "no completed cut")
        playback = controller._playback
        require(playback is not None and playback.idle_report
                and playback.idle_report == result.get("idle_report"), "wrong endpoint")
        require(playback.last_index+1 == self.boundary.cut["retained"]
                and not playback.want_endpoint, "incomplete or prefetched prefix")
        for k in ("max_frame_age_s", "max_state_image_skew_s", "max_image_skew_s"):
            number(limits[k], k, low=1e-6)
        self.record.update(limits=dict(limits), block_started_s=playback.started_at_s)
        arrays, signals = super().capture(controller, cameras, session, result=result, index=index,
                                          limits=limits, attendant=attendant, clock=clock)
        # Re-check the exact samples used by the freeze, including packets
        # between control reads. Never replace them with a later snapshot.
        cutoff = self.record["cutoff_s"]
        idle = playback.idle_report
        rows = [s for s in controller.robot.state_buffer.history()
                if idle["since_s"] <= s.received_at_s <= cutoff]
        require(rows and rows[-1].sequence == self.record["feedback_seq"]
                and rows[0].received_at_s == idle["since_s"]
                and rows[-1].received_at_s - rows[0].received_at_s >= .100,
                "missing continuous idle feedback")
        expected = playback.coordinated.grip_actual
        _check_end(rows, expected, self.config["max_gap_s"])
        b = self.boundary
        require(b.cut["retained"] > 0 and b.cut["discarded"] > 0, "ambiguous block edge")
        require(b.results and b.results[-1]["actual"] == expected
                and b.peak-b.initial >= b.config["min_open_counts"], "no measured opening")
        if b.phase == "preclose":
            require(not b.cut["confirmed_request"] and expected > b.initial
                    and b.peak == expected, "already closing or no opening")
        else:
            require(b.cut["confirmed_request"] and expected < b.results[-1]["start"]
                    and b.peak-expected >= b.config["min_close_counts"], "unconfirmed closing request")
        require(all(signals[r]["last_s"] >= b.results[-1]["settled_s"] for r in CAMERAS),
                "view predates measured arrival")
        attendant.check()
        controller.check_health()
        self.record.update(initial_opening=b.initial, measured_peak=b.peak, actual=expected,
                           closure_candidate=b.phase == "postclose")
        return arrays, signals

    def finalize(self, path, *, failure, errors, stopped):
        """Call once after trace export, completion.json and SessionLog.close()."""
        path = Path(path)
        r = self.record
        if failure or errors or not stopped:
            r["stage"] = "rejected"
        try:
            if r["stage"] == "captured":
                files = _files(r["block_index"])
                r["sha256"] = {k: checksum(path/k) for k in files}
                r["commands"] = replay_command_history(path)
                _audit(path, r)
        except Exception as exc:
            r.update(stage="rejected", audit_error=str(exc))
            raise
        finally:
            super().finalize(path, failure=failure, errors=errors, stopped=stopped)


def _audit(path, record):
    info = record["commands"]
    cfg = load_json(path/"config.json")
    require(cfg["transition"] == record["protocol"] and cfg["observation"] == record["limits"]
            and cfg["capture"]["episode_id"] == record["episode_id"]
            and cfg["capture"]["synthetic"] is record["synthetic"], "wrong collection config")
    done = load_json(path/"completion.json")
    require(not done["failure"] and not done["cleanup_errors"] and done["sdk_workers_stopped"] is True,
            "incomplete shutdown")
    require(not info["issues"] and info["episode_id"] == record["episode_id"]
            and info["synthetic"] is record["synthetic"] and not info["invalid_callback_count"]
            and not info["feedback_error"], "invalid or unpaired command history")
    require(info["joint_attempts"] == info["joint_returns"] == info["joint_targets"]
            == info["joint_input_matches"] == record["joint_returns"] > 0, "unmatched joints")
    require(info["gripper_calls"] == info["gripper_returns"] == info["gripper_events_matched"]
            == info["gripper_settled_matches"] > 0, "unmatched gripper")
    require(info["last_joint"]["returned_at_s"] <= record["cutoff_s"]
            and info["last_gripper"]["returned_at_s"] <= record["cutoff_s"],
            "command after cutoff")
    with (path/"events.jsonl").open(encoding="utf-8-sig") as f:
        events = [json.loads(line) for line in f]
    def single(kind):
        found = [e for e in events if e["event"] == kind]
        require(len(found) == 1, "missing or repeated " + kind)
        return found[0]
    cut = record["cut"]
    first, freeze, stop = map(single, ("approach_cut", "transition_captured", "stop"))
    i = record["block_index"]
    chunks = [e for e in events if e["event"] == "chunk_complete"]
    require([c["index"] for c in chunks] == list(range(i+1)), "missing block")
    last = chunks[-1]
    require(events.index(first) < events.index(last) < events.index(freeze) < events.index(stop)
            and not stop["arm_stop_attempted"] and stop["workers_stopped"]
            and not any(e["event"] in {"arm_stop_requested", "arm_stop", "operator_stop"}
                        for e in events), "interrupted collection")
    require(all(first[k] == cut[k] for k in ("retained", "discarded", "target", "final_candidate"))
            and last["approach_cut"] == cut and last["executed_steps"] == cut["retained"]
            and last["idle_report"] == record["idle_report"]
            and freeze["index"] == i and freeze["sequence"] == record["feedback_seq"]
            and freeze["cutoff_s"] == record["cutoff_s"] and freeze["high_level_calls"] == 0,
            "changed collection boundary")
    results = [result for c in chunks for result in c["coordination"]["gripper_results"]]
    closing = record["phase"] == "postclose"
    require(record["closure_candidate"] is closing and cut["confirmed_request"] is closing
            and all(record[k] is None for k in ("held", "constrained", "at_target"))
            and record["measured_peak"] == max(s["actual"] for s in results)
            and record["initial_opening"] == results[0]["start"],
            "changed evidence or contact claim")
    require(len(results) == info["gripper_calls"]
            and results[-1]["target"] == info["last_gripper"]["sent"]
            and results[-1]["actual"] == record["actual"]
            and results[-1]["ack_s"] == info["last_gripper"]["ack_s"]
            and info["last_gripper"]["settled_seq"] <= record["feedback_seq"],
            "changed gripper response")
    if "completed_gripper" in record:
        require(results == record["completed_gripper"], "changed gripper history")
    points = [e for e in events[events.index(first):] if e["event"] == "model_action"]
    require([e["model_step"] for e in points] == list(range(cut["retained"])),
            "retired waypoint executed")
    with np.load(path/f"{i:05d}_actions.npz", allow_pickle=False) as f:
        actions = f["actions"]
    require(actions.shape == (50, 13) and np.isfinite(actions).all()
            and not np.any(actions[:,8:]) and np.array_equal(
                actions[:len(points),:8], [e["target_joints_deg"]+[e["gripper_target"]] for e in points]),
            "bad reference")
    timing = load_json(path/f"{i:05d}_prediction.json")["observation_timing"]
    with np.load(path/"feedback.npz", allow_pickle=False) as raw, \
            np.load(path/"transition_input.npz", allow_pickle=False) as frozen, \
            np.load(path/f"{i:05d}_observation.npz", allow_pickle=False) as obs:
        seq, stamp, x = raw["sequence"], raw["received_at_s"], raw["state"]
        start = timing["state_sequence"]-1
        require(0 <= start < len(seq) and seq[start] == timing["state_sequence"]
                and stamp[start] == timing["state_received_at_s"]
                and np.array_equal(x[start], obs["observation.state"]), "wrong SFT observation")
        mask = (stamp >= record["block_started_s"]) & (stamp <= record["cutoff_s"])
        require(np.array_equal(seq[mask], frozen["sequence"])
                and np.array_equal(stamp[mask], frozen["received_at_s"])
                and np.array_equal(x[mask], frozen["state56"].astype(x.dtype)),
                "changed frozen feedback")
    return actions


def load_candidate(session_path, phase="preclose"):
    """Offline handoff to an estimator. No challenge/response or dispatch API."""
    path = Path(session_path)
    r = load_json(path/"transition.json")
    require(r["schema"] == PROFILE and phase in PHASES and r["phase"] == phase
            and r["protocol"]["phase"] == phase and r["protocol"]["profile"] == PROFILE
            and r["stage"] == "captured"
            and r["endpoint_complete"] is True and r["workers_stopped"] is True
            and not r["failure"] and not r["cleanup_errors"]
            and r["decision"] is None and r["dispatched"] == [] and r["control_released"] is False
            and r["eligible_for_rl"] is False and type(r["synthetic"]) is bool, "unusable transition")
    i = r["block_index"]
    for k in _files(i):
        require(checksum(path/k) == r["sha256"][k], "changed file "+k)
    require(r["commands"] == replay_command_history(path), "changed command summary")
    actions = _audit(path, r)
    n = r["cut"]["retained"]
    require(type(n) is int and 0 < n < 50 and n+r["cut"]["discarded"] == 50
            and r["cut"]["confirmed_request"] is (phase == "postclose")
            and r["closure_candidate"] is (phase == "postclose"), "invalid cutoff")
    with np.load(path/"transition_input.npz", allow_pickle=False) as f:
        cutoff = number(r["cutoff_s"], "cutoff_s")
        require(f["episode_id"].item() == r["episode_id"] and f["synthetic"].item() is r["synthetic"]
                and f["input_cutoff_s"].item() == cutoff and f["sequence"][-1] == r["feedback_seq"],
                "wrong frozen input")
        state, t = f["state56"][-1], float(f["received_at_s"][-1])
        require(state.shape == (56,) and state[7] == r["actual"] and
                0 <= cutoff-t <= r["protocol"]["max_gap_s"], "bad final feedback")
        frames = {k: f[k][-1] for k in CAMERAS}
        times = {k: float(f[k+"_s"][-1]) for k in CAMERAS}
    require(all(0 <= cutoff-v <= r["limits"]["max_frame_age_s"] for v in times.values()),
            "stale view")
    for array in (*frames.values(), state, actions):
        array.flags.writeable = False
    return dict(record=r, frames=frames, frame_times_s=times, state56=state, feedback_time_s=t,
                cutoff_s=cutoff, reference=actions, remaining=actions[n:], synthetic=r["synthetic"],
                episode_id=r["episode_id"])
