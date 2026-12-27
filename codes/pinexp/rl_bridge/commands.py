"""Read-only cross-check of low-level calls in one archived RM75 session.

An SDK return, a gripper acknowledgment and a later callback are different
events. None establishes physical motion, contact, a skill or its outcome.
All timestamps use host perf_counter seconds. No controller imports.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
from pathlib import Path

from ..design import load_json, number, require
from ..sft_trace import joint_returns, trace_session


def _session(path):
    folder = Path(path)
    if (folder / "raw").is_dir():
        sessions = list((folder / "raw").glob("*/*_run_*"))
        require(len(sessions) == 1, "choose one archived run directory")
        folder = sessions[0]
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    status = load_json(folder / "feedback_status.json")
    timing = load_json(folder / "control_timing.json")
    require(status["schema"] == "rm75-feedback-1"
            and status["episode_id"] == folder.parent.name
            and status["columns_start_stop"]["joint_position"] == [0, 7]
            and status["columns_start_stop"]["plus_position"] == [7, 13],
            "unexpected episode or feedback layout")
    require(status["clock"] == "host perf_counter at callback entry, seconds"
            and timing["clock"]["function"] == "time.perf_counter"
            and timing["clock"]["monotonic"] is True, "cannot join different clocks")
    return folder, timing, status.get("synthetic")


def _angles(sample, prefix):
    return [sample[f"{prefix}_j{i}_deg"] for i in range(1, 8)]


def _after(feedback, times, stops, entered, returned, until, *, grip):
    # Stops may occur during a call. Exclude their timestamps, the next
    # same-channel dispatch and any readings beyond the requested window.
    i = bisect_left(stops, entered)
    if i < len(stops):
        until = min(until, stops[i])
    window = feedback[bisect_right(times, returned):bisect_left(times, until)]
    if not window:
        return None
    last = window[-1]
    info = dict(count=len(window), first_seq=window[0]["seq"], last_seq=last["seq"],
                first_s=window[0]["time_s"], last_s=last["time_s"],
                arm_mode=last["arm_mode"], dof_state=last["dof_state"])
    if grip:
        openings = [sample["opening"] for sample in window if sample["opening"] is not None]
        info.update(valid=len(openings), minimum=min(openings, default=None),
                    maximum=max(openings, default=None), last=last["opening"])
    else:
        info["last_joints_deg"] = _angles(last, "actual")
    return info


def replay_command_history(bench_dir, *, start_s=None, end_s=None, detail=False):
    """Summarize commands entered within [start_s, end_s), or the whole run.

    Use a bench trial directory with a single run or its exact session folder.
    The optional detail rows reference original tick IDs, NPZ row numbers
    (one based), gripper call IDs and retained feedback sequences. Issues
    describe the whole archive even when a smaller interval is requested.
    """
    start = 0 if start_s is None else number(start_s, "start_s")
    end = float("inf") if end_s is None else number(end_s, "end_s")
    require(start < end, "empty time window")
    folder, timing, synthetic = _session(bench_dir)
    trace = trace_session(folder)
    issues, summary, feedback = trace["issues"], trace["summary"], trace["feedback"]
    times = [sample["time_s"] for sample in feedback]
    states = {sample["seq"]: sample for sample in feedback}
    events = [json.loads(line) for line in (folder / "events.jsonl").read_text(
        encoding="utf-8-sig").splitlines()]
    stops = [number(e["monotonic_s"], "stop time") for e in events
             if e["event"] in ("arm_stop_requested", "operator_stop")]
    stops.extend(number(c["entered_at_s"], "stop entry") for c in
                 timing["calls"] + timing["active_calls"] if c["operation"] == "stop_arm")
    stops.sort()
    if not summary["log_complete"]:
        issues.append("event log incomplete, subsequent readings not associated")

    # The caller logs the target AFTER the SDK returns and BEFORE acquiring
    # the post-call condition. Match that interval, not nearest wall time.
    archive = joint_returns(folder, feedback, issues)
    rows = archive or []
    saved = [r["returned_at_s"] for r in rows]
    ticks = timing["ticks"] + ([timing["active_tick"]] if timing.get("active_tick") else [])
    ticks = [t for t in ticks if t["command_attempted"] is True]
    entries = [number(t["joint_call_entered_at_s"], "joint entry") for t in ticks]
    require(all(a < b for a, b in zip(entries, entries[1:])), "unordered joint entries")
    if timing["counters"].get("ticks_evicted"):
        issues.append("control ticks evicted, joint cross-check partial")
    matched, joints = set(), []
    for i, (tick, entered) in enumerate(zip(ticks, entries)):
        if not start <= entered < end:
            continue
        until = min(end, entries[i + 1]) if i + 1 < len(entries) else end
        item = dict(tick_id=tick["tick_id"], entered_at_s=entered, returned_at_s=None,
                    order=None, input_seq=None, target_deg=None, after=None)
        joints.append(item)
        if tick["command_returned"] is not True:
            issues.append("joint attempt without normal return")
            continue
        returned = number(tick["joint_call_returned_at_s"], "joint return", low=entered)
        logged_by = number(tick["post_command_condition_requested_at_s"], "trace end", low=returned)
        if returned >= until:
            issues.append("joint return outside command interval")
            continue
        item["returned_at_s"] = returned
        k = bisect_left(saved, returned)
        if (k >= len(saved) or k in matched or bisect_right(saved, logged_by) != k+1
                or saved[k] >= until):
            issues.append("missing or ambiguous joint target for timing interval")
            continue
        row = rows[k]
        matched.add(k)
        item.update(order=row["order"], target_deg=_angles(row, "target"))
        seq = row["state_sequence"]
        if ("feedback_sequence" not in tick or tick["feedback_sequence"] != seq
                or seq not in states or states[seq]["time_s"] > entered):
            issues.append("pre-call feedback sequence not independently matched")
        else:
            item.update(input_seq=seq, input_joints_deg=_angles(states[seq], "actual"))
        if summary["log_complete"]:
            item["after"] = _after(feedback, times, stops, entered, saved[k], until, grip=False)
    if start_s is None and end_s is None and len(matched) != len(rows):
        issues.append("unpaired joint archive entries")

    calls = [c for c in trace["calls"] if c["entered_at_s"] is not None]
    grippers = []
    for i, call in enumerate(calls):
        entered = call["entered_at_s"]
        if not start <= entered < end:
            continue
        until = min(end, calls[i+1]["entered_at_s"]) if i+1 < len(calls) else end
        item = {k: call[k] for k in ("call_id", "entered_at_s", "requested", "mapped_target",
                                     "prior_readout", "prior_seq")}
        item.update(sent=None, returned_at_s=None, event_s=None, ack_s=None,
                    settled_seq=None, after=None)
        grippers.append(item)
        if call["ack_status"] != "returned" or call["returned_at_s"] >= until:
            issues.append("gripper missing normal return within command interval")
            continue
        returned = call["returned_at_s"]
        item.update(sent=call["sent"], returned_at_s=returned)
        if call["event_s"] is not None and call["event_s"] < until:
            item["event_s"] = call["event_s"]
        if call["sent"] != call["mapped_target"]:
            issues.append("mapped and sent gripper target differ")
        if summary["log_complete"]:
            after = _after(feedback, times, stops, entered, returned, until, grip=True)
            item["after"] = after
            if after and call["settled_seq"] is not None and (
                    after["first_seq"] <= call["settled_seq"] <= after["last_seq"]):
                item.update(ack_s=call["ack_s"], settled_seq=call["settled_seq"])

    result = dict(schema="pinexp-command-history-1", episode_id=summary["episode_id"],
                  session=folder.name, synthetic=synthetic, start_s=start_s, end_s=end_s,
                  clock="host perf_counter", scope="low-level archived calls only",
                  invalid_callback_count=summary["feedback_invalid_count"],
                  feedback_error=summary["feedback_error"], issues=list(dict.fromkeys(issues)),
                  joint_attempts=len(joints), joint_returns=sum(j["returned_at_s"] is not None for j in joints),
                  joint_targets=sum(j["order"] is not None for j in joints),
                  joint_input_matches=sum(j["input_seq"] is not None for j in joints),
                  joint_with_later_reading=sum(j["after"] is not None for j in joints),
                  last_joint=joints[-1] if joints else None, gripper_calls=len(grippers),
                  gripper_returns=sum(g["sent"] is not None for g in grippers),
                  gripper_events_matched=sum(g["event_s"] is not None for g in grippers),
                  gripper_settled_matches=sum(g["settled_seq"] is not None for g in grippers),
                  last_gripper=grippers[-1] if grippers else None)
    if detail:
        result.update(joints=joints, grippers=grippers)
    return result
