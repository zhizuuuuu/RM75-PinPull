"""Offline causal index for a single marked teleop_raw_v1 trial.

Every association is made at a host receipt time. This is not a reconstruction
of sensor exposures. Outcome, trial inclusion and action labels stay elsewhere.
"""
from __future__ import annotations

import csv
import json
import math
from bisect import bisect_right, bisect_left
from pathlib import Path

AGE_S = .050  # exploratory screen in this dataset, not a device limit
HISTORY_S = .500  # example backward-only wrench feature
CAMERAS = ("hand", "left", "right")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def packet_rows(folder):
    """Keep rejected packets as barriers. A missing error log is not evidence of zero errors."""
    streams = []
    for name, rejected in (("feedback.jsonl", False), ("feedback_errors.jsonl", True)):
        with (folder / name).open(encoding="utf-8-sig") as f:
            stream = []
            for line in f:
                packet = json.loads(line)
                packet["_rejected"] = rejected
                stream.append(packet)
        check_order(stream, "seq")
        streams.extend(stream)
    streams.sort(key=lambda x: x["seq"])
    check_order(streams, "seq")
    return streams


def check_order(rows, key):
    prev = None
    for row in rows:
        t, n = row["time_s"], row[key]
        if not (type(t) in (float, int) and math.isfinite(t) and type(n) is int and n >= 0):
            raise ValueError("missing or invalid timestamp or index")
        if prev is not None and (prev["time_s"] >= t or prev[key] >= n):
            raise ValueError(f"duplicate or reversed time or {key}")
        prev = row


def read_cameras(folder):
    videos = {}
    for role in CAMERAS:
        with (folder / "video" / f"{role}_camera_frames.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [dict(time_s=float(r["monotonic_time_s"]), frame=int(r["video_frame_index"]),
                         capture=int(r["capture_index"])) for r in csv.DictReader(f)]
        check_order(rows, "capture")
        check_order(rows, "frame")
        videos[role] = rows
    return videos


def packet_ok(p):
    x = p.get("state")
    return (not p.get("_rejected") and not p.get("error")
            and p.get("arm_errors") in ({"err_len": 1, "err": ["0"]}, {"err_len": 0, "err": []})
            and p.get("joint_errors") == [0]*7 and p.get("joint_enabled") == [True]*7
            and all(p.get(k) == 0 for k in ("packet_code", "force_coordinate", "online_code",
                                            "system", "dof_error"))
            and p.get("dof_state") in (0, 1, 2, 3)
            and isinstance(x, list) and len(x) == 56
            and all(type(v) in (float, int) and math.isfinite(v) for v in x)
            and 0 <= x[7] <= 1000)


def validate_record(folder: Path):
    meta = read_json(folder / "record.json")
    if (meta.get("trial_id") != folder.name or meta.get("format") != "teleop_raw_v1"
            or meta.get("indices_start_stop", {}).get("wrench") != [13, 19]
            or meta.get("indices_start_stop", {}).get("joint_speed") != [19, 26]):
        raise ValueError("unexpected identity, format or state layout")
    a, b = meta["start_s"], meta["end_s"]
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b) or a > b:
        raise ValueError("missing or reversed formal window")
    return meta


def causal_index(trial, start, end, cameras, packets, *, age_s=AGE_S, history_s=HISTORY_S):
    """Create time-local rows, even for trials that a later audit will exclude.

    A feature needs valid coverage from at or before the left boundary through
    the latest available sample. A gap resets coverage. Never skip a rejected
    packet and reuse the last good value. A zero wrench affects only force.
    """
    if not (math.isfinite(start) and math.isfinite(end) and start <= end and
            math.isfinite(age_s) and age_s > 0 and math.isfinite(history_s) and history_s > 0):
        raise ValueError("invalid time window")
    def formal(rows):
        return [s for s in rows if start <= s["time_s"] <= end]
    cams = {k: formal(cameras[k]) for k in CAMERAS}
    feedback = formal(packets)
    check_order(feedback, "seq")
    for cam in cams.values():
        check_order(cam, "frame")
        check_order(cam, "capture")
    stamps = {k: [v["time_s"] for v in stream] for k, stream in cams.items()}
    times = [f["time_s"] for f in feedback]
    ok = [packet_ok(v) for v in feedback]
    # first sample of current unbroken valid wrench run, or None
    since = []
    for i, p in enumerate(feedback):
        if not ok[i] or not any(p["state"][13:19]):
            since.append(None)
        elif (i == 0 or since[-1] is None or p["seq"] != feedback[i-1]["seq"]+1
              or times[i] - times[i-1] > age_s):
            since.append(i)
        else:
            since.append(since[-1])
    for hand in cams["hand"]:
        t = hand["time_s"]
        row = dict(trial_id=trial, hand_frame=hand["frame"], cutoff_s=t, elapsed_s=t-start)
        reasons = []
        for role in ("left", "right"):
            pos = bisect_right(stamps[role], t)-1
            src = cams[role][pos] if pos >= 0 else None
            age = t - src["time_s"] if src else None
            valid = age is not None and age <= age_s
            row[role + "_frame"] = src["frame"] if valid else None
            row[role + "_time_s"] = src["time_s"] if src else None
            row[role + "_age_ms"] = round(1000*age, 6) if src else None
            row[role + "_valid"] = valid
            if not valid:
                reasons.append(role + ("_stale" if src else "_missing"))
        j = bisect_right(times, t)-1
        p = feedback[j] if j >= 0 else None
        valid = j >= 0 and ok[j] and t-times[j] <= age_s
        if not valid:
            reasons.append("no_packet" if p is None else ("invalid_packet" if not ok[j] else "stale_packet"))
        wrench = valid and since[j] is not None
        history = wrench and times[since[j]] <= t-history_s
        if valid and not wrench:
            reasons.append("zero_wrench")
        if wrench and not history:
            reasons.append("incomplete_wrench_history")
        k = bisect_left(times, t-history_s) if history else None
        # Diagnostic packet ID is never a usable feedback reference by default.
        row.update(last_packet_seq=p["seq"] if p else None,
                   last_packet_s=times[j] if p else None,
                   packet_age_ms=round((t-times[j])*1000, 6) if p else None,
                   feedback_seq=p["seq"] if valid else None, feedback_valid=valid,
                   gripper_position=p["state"][7] if valid else None,
                   wrench_valid=wrench, wrench_history_valid=history,
                   history_first_seq=feedback[k]["seq"] if history else None,
                   history_samples=j+1-k if history else 0,
                   inputs_available=valid and row["left_valid"] and row["right_valid"],
                   reasons="|".join(reasons))
        yield row
