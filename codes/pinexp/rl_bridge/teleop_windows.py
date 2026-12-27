"""Read-only teleop_raw_v1 closure review. No action, contact or outcome labels.

All times are local host receipt times. Elapsed seconds refer to formal start.
Review clips can overlap and are grouped by trial. Do not feed future motion
or other retrospective fields into a policy.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
import csv
import json
from pathlib import Path
import sys

from .. import asof


RULES = dict(cross_counts=20, stable_ms=40, max_gap_ms=50, pre_open_s=1.5,
             post_cross_s=3.5, joint_deg=[.1, .25], lookback_ms=100)


def ms(seconds):
    return round(1000 * seconds, 4)


def position(p):
    return p["state"][7]


def displacement(a, b):
    return max(abs(x-y) for x, y in zip(a["state"][:7], b["state"][:7]))


def plateau(rows, close, stop, *, require_idle=False):
    """Return the first run's onset and its later confirmation separately."""
    first = None
    for i in range(close, stop):
        row = rows[i]
        if row["state"][32] != 0 or (require_idle and row["dof_state"] != 2):
            first = None
        elif first is None or position(rows[first]) != position(row):
            first = i
        elif row["time_s"] - rows[first]["time_s"] >= RULES["stable_ms"]/1000:
            return first, i
    return None, None


def snapshot(rows, times, index, start, cameras):
    if index is None:
        return None
    p = rows[index]
    t, x = p["time_s"], p["state"]
    prev = bisect_right(times, t-RULES["lookback_ms"]/1000)-1
    images = {}
    for role, (stamps, frames) in cameras.items():
        # Only frames available by this packet. Never substitute a future frame.
        k = bisect_right(stamps, t)-1
        age = t-stamps[k] if k >= 0 else None
        images[role] = dict(frame=frames[k]["frame"] if age is not None and age <= asof.AGE_S else None,
                            age_ms=ms(age) if age is not None else None)
    return dict(seq=p["seq"], time_s=t, elapsed_s=round(t-start, 7), opening=x[7],
                speed=x[32], dof_state=p["dof_state"], current=x[44], gripper_force=x[50],
                arm_mode=p.get("arm_mode"), joints_deg=x[:7], joint_speed=x[19:26],
                max_abs_joint_speed=max(map(abs, x[19:26])),
                previous_joint_delta_deg=displacement(rows[prev], p) if prev >= 0 else None,
                lookback_span_ms=ms(t-times[prev]) if prev >= 0 else None,
                wrench=x[13:19] if any(x[13:19]) else None, images=images)


def clips(cameras, left, right):
    result = {}
    for role, (stamps, frames) in cameras.items():
        a, b = bisect_left(stamps, left), bisect_right(stamps, right)
        result[role] = None if a == b else dict(
            video=f"video/{role}_camera.mp4", first_frame=frames[a]["frame"],
            last_frame=frames[b-1]["frame"], frames=b-a,
            first_s=stamps[a], last_s=stamps[b-1])
    return result


def windows(rows, start, end, cameras):
    """Called only on a continuous, validated formal interval."""
    times = [p["time_s"] for p in rows]
    opened = None
    for i in range(1, len(rows)):
        a, b = position(rows[i-1]), position(rows[i])
        if a <= RULES["cross_counts"] < b:
            opened = i
        if opened is None or not b <= RULES["cross_counts"] < a:
            continue
        left = max(start, times[opened] - RULES["pre_open_s"])
        right = min(end, times[i] + RULES["post_cross_s"])
        stop = bisect_right(times, right)
        reopen = next((j for j in range(i+1, stop) if position(rows[j]) > RULES["cross_counts"]), None)
        if reopen is not None:
            stop, right = reopen, times[reopen-1]
        peak = max(range(opened, i), key=lambda j: (position(rows[j]), j))
        flat, confirmed = plateau(rows, i, stop)
        idle, idle_confirmed = plateau(rows, i, stop, require_idle=True)
        change = None
        if confirmed is not None:
            change = next((j for j in range(confirmed+1, stop)
                           if position(rows[j]) != position(rows[confirmed]) or rows[j]["state"][32] != 0), None)

        def detail(index):
            return snapshot(rows, times, index, start, cameras)

        def delay(j, origin=i):
            return ms(times[j]-times[origin]) if j is not None and origin is not None else None

        def movement(origin, threshold):
            if origin is None:
                return None
            hit = next((j for j in range(origin+1, stop)
                        if displacement(rows[origin], rows[j]) >= threshold), None)
            if hit is None:
                return None
            return dict(elapsed_ms=delay(hit, origin), from_cross_ms=delay(hit),
                        from_confirmation_ms=delay(hit, confirmed),
                        max_delta_deg=displacement(rows[origin], rows[hit]), feedback=detail(hit))

        yield dict(window_start_s=round(left-start, 7), window_end_s=round(right-start, 7),
                   clip=clips(cameras, left, right), open_cross=detail(opened), last_peak=detail(peak),
                   first_drop=detail(peak+1), close_cross=detail(i), next_feedback=detail(i+1 if i+1 < stop else None),
                   flat_start=detail(flat), flat_confirmed=detail(confirmed), next_change=detail(change),
                   idle_start=detail(idle), idle_confirmed=detail(idle_confirmed),
                   to_flat_start_ms=delay(flat), to_flat_confirmed_ms=delay(confirmed),
                   to_idle_confirmed_ms=delay(idle_confirmed),
                   to_next_change_ms=delay(change, confirmed),
                   same_flat_to_idle=(change is None or change > idle_confirmed)
                   if idle_confirmed is not None and confirmed is not None else None,
                   joint_displacement=[dict(threshold_deg=value, from_cross=movement(i, value),
                                            from_confirmation=movement(confirmed, value))
                                       for value in RULES["joint_deg"]])
        opened = None


def analyze(rows, start, end, camera_rows, *, discarded=False):
    """Exclude an entire formal interval on data loss. No gap interpolation."""
    rows = [p for p in rows if start <= p["time_s"] <= end]
    asof.check_order(rows, "seq")
    gaps = [b["time_s"]-a["time_s"] for a, b in zip(rows, rows[1:])]
    edges = [rows[0]["time_s"]-start, end-rows[-1]["time_s"]] if rows else [end-start]
    bad = [p for p in rows if not asof.packet_ok(p)]
    good = [p for p in rows if asof.packet_ok(p)]
    quality = dict(formal_packets=len(rows), invalid=len(bad),
                   first_invalid_seq=bad[0]["seq"] if bad else None,
                   first_invalid_elapsed_s=round(bad[0]["time_s"]-start, 7) if bad else None,
                   first_invalid_diagnostic=bad[0].get("diagnostic", bad[0].get("error")) if bad else None,
                   last_valid_seq=good[-1]["seq"] if good else None,
                   final_gap_from_valid_ms=ms(end-good[-1]["time_s"]) if good else None,
                   sequence_breaks=sum(b["seq"] != a["seq"]+1 for a,b in zip(rows, rows[1:])),
                   max_gap_including_edges_ms=ms(max(gaps+edges)),
                   force_stop_count=sum(p.get("dof_state") == 3 for p in rows),
                   masked_wrench_seq=[p["seq"] for p in good if not any(p["state"][13:19])])
    if (not rows or bad or quality["sequence_breaks"] or quality["force_stop_count"]
            or max(gaps+edges) > asof.AGE_S):
        return dict(status="excluded_feedback", feedback=quality, windows=[])
    if discarded:
        return dict(status="discarded", feedback=quality, windows=[])
    cameras = {}
    for role in asof.CAMERAS:
        frames = [f for f in camera_rows.get(role, []) if start <= f["time_s"] <= end]
        asof.check_order(frames, "frame")
        cameras[role] = [f["time_s"] for f in frames], frames
    result = list(windows(rows, start, end, cameras))
    alignment = list(asof.causal_index("review", start, end, camera_rows, rows))
    return dict(status="review" if result else "no_crossing", feedback=quality, windows=result,
                hand_frames=len(alignment), incomplete_hand_alignments=sum(
                    not r["inputs_available"] for r in alignment))


def scan_trial(folder):
    folder = Path(folder)
    result = dict(trial_id=folder.name, eligible_for_rl=False, autonomous=False, windows=[],
                  source_folder=folder.parent.name)
    try:
        meta = asof.read_json(folder/"record.json")
        if (meta.get("source") != "independent_teleoperation" or meta.get("autonomous") is not False
                or meta.get("eligible_for_rl") is not False or meta.get("command_log") is not False):
            raise ValueError("not an independent teleoperation record")
        result.update(kind=meta.get("kind"), target=meta.get("target"), record_status=meta.get("status"),
                      record_errors=meta.get("errors", []))
        if meta.get("status") not in {"saved", "review_needed", "preview_only", "incomplete"}:
            return dict(result, status="not_finalized")
        events = (folder/"events.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if not events or json.loads(events[-1]).get("name") != "finalized":
            return dict(result, status="not_finalized")
        if meta.get("start_s") is None or meta.get("end_s") is None:
            return dict(result, status="no_formal_window")
        meta = asof.validate_record(folder)
        for key, bounds in dict(joint_position=[0,7], gripper_position=[7,13], gripper_speed=[32,38],
                                gripper_current=[44,50], gripper_force=[50,56]).items():
            if meta["indices_start_stop"].get(key) != bounds:
                raise ValueError("unexpected state layout for " + key)
        rows = asof.packet_rows(folder)
        start, end = meta["start_s"], meta["end_s"]
        result.update(start_s=start, end_s=end, preview_rejected=sum(
            r["time_s"] < start and r["_rejected"] for r in rows))
        camera_rows = asof.read_cameras(folder)
        for role in asof.CAMERAS:
            video = folder/"video"/(role+"_camera.mp4")
            reg = asof.read_json(folder/"video"/(role+"_camera_recording.json"))
            if (not video.is_file() or not video.stat().st_size or reg.get("error")
                    or reg.get("recorded_frames") != len(camera_rows[role])
                    or reg.get("encoder_thread_stopped") is not True or reg.get("dropped_frames") != 0):
                raise ValueError("incomplete video registration for " + role)
        result.update(analyze(rows, start, end, camera_rows, discarded=folder.parent.name == "trash"))
    except (ValueError, OSError, TypeError, KeyError, csv.Error) as exc:
        result.update(status="unreadable", reason=str(exc))
    return result


def row_index(trials):
    for t in trials:
        for attempt, w in enumerate(t["windows"], 1):
            p, flat, idle = w["close_cross"], w["flat_confirmed"] or {}, w["idle_confirmed"] or {}
            row = dict(trial_id=t["trial_id"], attempt=attempt, kind=t["kind"], target=t["target"],
                       window_start_s=w["window_start_s"], window_end_s=w["window_end_s"],
                       open_cross_s=w["open_cross"]["elapsed_s"], close_cross_s=p["elapsed_s"],
                       close_seq=p["seq"], peak=w["last_peak"]["opening"],
                       flat_start_ms=w["to_flat_start_ms"], flat_confirmed_ms=w["to_flat_confirmed_ms"],
                       flat_seq=flat.get("seq"), flat_pos=flat.get("opening"), flat_state=flat.get("dof_state"),
                       flat_current=flat.get("current"), prior_joint_delta_deg=flat.get("previous_joint_delta_deg"),
                       idle_confirmed_ms=w["to_idle_confirmed_ms"], idle_pos=idle.get("opening"),
                       same_flat_to_idle=w["same_flat_to_idle"], eligible_for_rl=False)
            for event in w["joint_displacement"]:
                key = str(event["threshold_deg"]).replace(".", "_")
                for origin in ("from_cross", "from_confirmation"):
                    row[f"joint_{key}_{origin}_ms"] = (event[origin] or {}).get("elapsed_ms")
            for role, clip in w["clip"].items():
                for edge in ("first_frame", "last_frame"):
                    row[role+"_"+edge] = (clip or {}).get(edge)
                row[role+"_at_confirmation"] = flat.get("images", {}).get(role, {}).get("frame")
            yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path, help="trial or raw directory")
    parser.add_argument("--out", type=Path, help="new directory outside raw, default JSON stdout")
    args = parser.parse_args(argv)
    folders = {}
    for source in args.sources:
        source = source.resolve()
        items = [source] if (source/"record.json").is_file() else sorted(p for p in source.iterdir() if p.is_dir())
        for folder in items:
            if folder.name in folders and folders[folder.name] != folder:
                parser.error("duplicate trial id in different directories")
            folders[folder.name] = folder
    if not folders:
        parser.error("no trials")
    trials = [scan_trial(p) for p in folders.values()]
    data = dict(format="teleop_windows_v1", rules=RULES, eligible_for_rl=False,
                source="independent_teleoperation", trials=trials)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n"
    if not args.out:
        sys.stdout.write(text)
        return
    path = args.out.resolve()
    if {"raw", "trash", "bench"}.intersection(path.parts) or any(path.is_relative_to(p) for p in folders.values()):
        parser.error("refusing to write inside raw data")
    path.mkdir(parents=True, exist_ok=False)
    (path/"index.json").write_text(text, encoding="utf-8")
    index = list(row_index(trials))
    if index:
        with (path/"windows.csv").open("x", newline="", encoding="utf-8-sig") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(index[0]))
            writer.writeheader()
            writer.writerows(index)


if __name__ == "__main__":
    main()
