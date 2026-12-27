#!/usr/bin/env python3
"""Offline health check for a closed Windows session, without robot or cloud code."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile

import numpy as np

# Also support direct script execution and PinExp's path-based import.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from shared.contract import TASK_PROMPTS, validate_actions, validate_metadata
finally:
    sys.path.pop(0)

CAMERAS = ("left_camera", "hand_camera", "right_camera")


def read(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(value, dict), f"{path.name} must be an object")
    return value


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_feedback(root, config):
    status = read(root / "feedback_status.json")
    capture = config["capture"]
    require(status["schema"] == "rm75-feedback-1" and
            all(status[k] == v for k, v in capture.items()), "capture metadata mismatch")
    origin = status.get("synthetic", False)
    require(type(origin) is bool and config.get("synthetic", origin) is origin,
            "synthetic flag mismatch")
    require(status["columns_start_stop"]["force"] == [13, 19]
            and status["columns_start_stop"].get("zero_force", [26, 32] if origin else None) == [26, 32],
            "force channel mapping mismatch")
    hz = config["robot"]["feedback_hz"]
    require(type(hz) in (int, float) and math.isfinite(hz) and hz > 0
            and status.get("requested_hz", hz) == hz
            and status["force_coordinate"] == config["robot"].get("force_coordinate", status["force_coordinate"]),
            "feedback rate or force coordinates differ from configuration")
    with np.load(root / "feedback.npz", allow_pickle=False) as data:
        seq, ts, state = data["sequence"], data["received_at_s"], data["state"]
    n = len(ts)
    require(n >= 2 and n == status["retained"] and seq.shape == ts.shape == (n,)
            and state.shape == (n, 56), "missing or malformed feedback rows")
    require(ts.dtype.kind == "f" and state.dtype.kind == "f" and np.isfinite(ts).all()
            and np.all(np.diff(ts) > 0) and np.isfinite(state).all(),
            "feedback timestamp order or nonfinite data")
    require(seq.dtype.kind in "iu" and np.array_equal(seq, np.arange(1, n + 1))
            and status["valid_callback_count"] == n
            and not status["overwritten"] and not status["invalid_callback_count"]
            and not status["error"] and status["timestamps_increasing"] is True
            and status["all_valid_callbacks_retained"] is True, "lost or invalid feedback callbacks")
    gaps = np.diff(ts)
    summary = {
        "synthetic": origin, "samples": n, "start_s": float(ts[0]), "end_s": float(ts[-1]),
        "observed_hz": float((n - 1) / (ts[-1] - ts[0])),
        "max_interval_s": float(gaps.max()),
        "intervals_over_two_periods": int(np.sum(gaps > 2 / hz)),
        "force_std_native": state[:, 13:19].astype(float).std(axis=0).tolist(),
        "zero_force_std_native": state[:, 26:32].astype(float).std(axis=0).tolist(),
    }
    return summary, ts, state


def read_commands(root, feedback, events=None, *, stop_between_chunks=False):
    with np.load(root / "joint_commands.npz", allow_pickle=False) as data:
        seq, ts, targets = data["state_sequence"], data["returned_at_s"], data["target_joints_deg"]
        require(data["overwritten"].item() == 0 and data["errors"].item() == 0,
                "command capture overflow or errors")
    n = len(ts)
    require(n > 0 and seq.shape == ts.shape == (n,) and targets.shape == (n, 7)
            and np.isfinite(targets).all() and np.isfinite(ts).all() and np.all(np.diff(ts) > 0),
            "missing or malformed joint commands")
    require(feedback is not None and seq.dtype.kind == "i" and seq.min() > 0
            and seq.max() <= len(feedback[0]) and np.all(np.diff(seq) >= 0)
            and np.all(feedback[0][seq - 1] <= ts),
            "command refers to absent or later state")
    result = dict(returned=n, start_s=float(ts[0]), end_s=float(ts[-1]))
    if events is not None:
        require(ts[-1] <= feedback[0][-1], "joint command outside recorded feedback")
        # The same worker records a returned call before emitting model_action.
        # Each such event must match the latest preceding return and its input state.
        changes = [e for e in events if e["event"] == "model_action"]
        anchors = np.searchsorted(ts, [e["monotonic_s"] for e in changes], side="right") - 1
        require(len(anchors) and anchors[0] >= 0 and np.all(np.diff(anchors) > 0),
                "missing SDK return for a model action")
        expected = np.asarray([e["target_joints_deg"] for e in changes])
        measured = np.asarray([e["measured_joints_deg"] for e in changes])
        require(np.array_equal(targets[anchors], expected), "joint command differs from model event")
        require(np.array_equal(feedback[1][seq[anchors] - 1, :7], measured),
                "joint command feedback differs from measured joints")
        if stop_between_chunks:
            # In this mode there are no autonomous hold writes between chunks.
            require(anchors[0] == 0 and np.array_equal(
                targets, np.repeat(expected, np.diff(np.r_[anchors, n]), axis=0)),
                "unexpected first or repeated joint target")
            starts = [e["monotonic_s"] for e in events if e["event"] == "prediction_feedback"]
            first = [a for a, e in zip(anchors, changes) if e["model_step"] == 0]
            require(len(starts) == len(first) and np.array_equal(np.searchsorted(ts, starts), first),
                    "command recorded before prediction or missing first return")
        result.update(matched_model_steps=len(anchors), repeated_targets_checked=stop_between_chunks)
    return result


def read_camera(root, cam, decode):
    meta = read(root / "video" / (cam + "_recording.json"))
    video = root / "video" / (cam + ".mp4")
    require(video.stat().st_size and not meta["error"] and meta["encoder_thread_stopped"]
            and meta["camera"] == cam, "missing video or encoder failure")
    with (root / "video" / (cam + "_frames.csv")).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = len(rows)
    require(n > 0 and n == meta["recorded_frames"] and
            n + meta["dropped_frames"] == meta["captured_frames"], "frame count mismatch")
    times, captures = [], {}
    last = -1
    for i, row in enumerate(rows):
        stamp, index = float(row["monotonic_time_s"]), int(row["capture_index"])
        require(int(row["video_frame_index"]) == i and last < index < meta["captured_frames"],
                "video or capture index mismatch")
        require(math.isfinite(stamp) and (not times or stamp > times[-1])
                and abs(stamp - meta["session_start_monotonic_s"] - float(row["session_time_s"])) < 1e-6,
                "non-monotonic or inconsistent camera timestamps")
        times.append(stamp)
        captures[index + 1] = stamp
        last = index
    if decode:
        p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-count_frames", "-show_entries", "stream=nb_read_frames",
                            "-of", "csv=p=0", str(video)], capture_output=True, timeout=300)
        require(not p.returncode and not p.stderr and p.stdout.strip() == str(n).encode(),
                "video decode error or count mismatch")
    summary = dict(recorded=n, dropped=meta["dropped_frames"], start_s=times[0], end_s=times[-1],
                   max_interval_s=float(np.diff(times).max()) if n > 1 else None, decoded=decode)
    if "fps" in meta:
        fps = meta["fps"]
        require(type(fps) in (int, float) and math.isfinite(fps) and fps > 0, "invalid camera fps")
        summary["intervals_over_two_periods"] = int(np.sum(np.diff(times) > 2 / fps))
    return summary, captures, times


def _pts_sequence(times):
    pts = np.asarray(times, dtype=float)
    require(pts.ndim == 1 and len(pts) >= 2 and np.isfinite(pts).all()
            and np.all(np.diff(pts) > 0), "missing, invalid or unordered phone frame PTS")
    return pts


def phone_pts(path):
    """Decode the first video stream once, preserving its original presentation timestamps."""
    clip = Path(path).resolve(strict=True)
    require(clip.is_file(), "expected a local phone video file")
    proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                           "-show_frames", "-show_entries", "frame=pts_time,pkt_pts_time", "-of", "json",
                           str(clip)], capture_output=True, timeout=300)
    require(not proc.returncode and not proc.stderr, "phone video decoding failed")
    frames = json.loads(proc.stdout).get("frames", [])
    # FFmpeg 4 uses pkt_pts_time. Do not substitute DTS, frame/FPS or a guessed timestamp.
    values = [row.get("pts_time", row.get("pkt_pts_time")) for row in frames]
    require(None not in values, "phone frame has no PTS")
    return _pts_sequence(values).tolist()


def align_phone(path, episode_id, camera_times, phone_times=None):
    """Map PTS seconds into the host domain using two or more shared visual markers."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    require(episode_id and len(rows) >= 2, "need an episode ID and two or more phone markers")
    cam, clip = rows[0]["camera"], rows[0]["clip_id"]
    require(clip.strip() and cam in camera_times, "missing phone clip ID or reference camera")
    phone, host = [], []
    for r in rows:
        require((r["episode_id"], r["camera"], r["clip_id"]) == (episode_id, cam, clip),
                "mixed episode, camera or clip")
        frame = int(r["video_frame_index"])
        require(0 <= frame < len(camera_times[cam]), "marker frame not recorded")
        phone.append(float(r["phone_pts_s"]))
        host.append(camera_times[cam][frame])
    require(np.isfinite(phone).all() and np.all(np.diff(phone) > 0)
            and np.all(np.diff(host) > 0), "invalid or unordered phone markers")
    indices, errors, verified = [], [], False
    if phone_times is not None:
        pts = _pts_sequence(phone_times)
        require(pts[0] - 1e-6 <= phone[0] and phone[-1] <= pts[-1] + 1e-6,
                "marker outside decoded phone PTS range")
        indices = [int(np.abs(pts - t).argmin()) for t in phone]
        require(np.all(np.diff(indices) > 0), "markers refer to the same decoded phone frame")
        errors = (np.asarray(phone) - pts[indices]).tolist()
        verified = all(abs(d) <= 1e-6 for d in errors)
    slope = (host[-1] - host[0]) / (phone[-1] - phone[0])
    residuals = [h - (host[0] + slope * (t - phone[0]))
                 for t, h in zip(phone[1:-1], host[1:-1])]
    offset = host[0] - slope * phone[0]
    require(np.isfinite([slope, offset, *residuals]).all() and slope > 0, "invalid PTS fit")
    return dict(clip_id=clip, camera=cam, marker_count=len(rows), phone_pts_range_s=[phone[0], phone[-1]],
                host_range_s=[host[0], host[-1]], slope=slope, offset_s=offset,
                elapsed_difference_s=(host[-1] - host[0]) - (phone[-1] - phone[0]),
                interior_residual_s=residuals, independently_verified=False,
                phone_frame_indices=indices, pts_error_s=errors, phone_pts_verified=verified)


def observations(root, capture, cameras, feedback):
    """Match exact recorded sequences to NPZ, not an interpolated state."""
    inspect = capture["mode"] == "inspect"
    files = [root / "inspection.json"] if inspect else sorted(root.glob("*_prediction.json"))
    require(files, "no recorded observations")
    if not inspect:
        for suffix in ("_actions.npz", "_observation.npz"):
            require(len(list(root.glob("*" + suffix))) == len(files),
                    "prediction, action and observation file counts differ")
    samples = []
    for i, path in enumerate(files):
        prefix = "" if inspect else f"{i:05d}_"
        if not inspect:
            require(path.name == prefix + "prediction.json", "missing prediction index")
        meta = read(path)
        timing = meta["timing" if inspect else "observation_timing"]
        seq, t = timing["state_sequence"], timing["state_received_at_s"]
        require(math.isfinite(t) and type(seq) is int and seq > 0 and (not samples or samples[-1][0] < seq),
                "invalid state sequence or timestamp")
        with np.load(root / (prefix + "observation.npz"), allow_pickle=False) as data:
            if "task" in capture:
                require(data["prompt"].item() == TASK_PROMPTS[capture["task"]],
                        "observation prompt differs from requested target")
            state = data["observation.state"]
            require(state.shape == (56,) and np.isfinite(state).all(), "invalid observed state")
            if feedback is not None:
                ts, full = feedback
                require(seq <= len(ts) and ts[seq - 1] == t and np.array_equal(state, full[seq - 1]),
                        "state snapshot differs from recorded feedback")
            stamps = []
            for cam in CAMERAS:
                key = "observation.images." + cam
                frame = data[key]
                require(frame.ndim == 3 and frame.shape[-1] == 3 and min(frame.shape) > 0
                        and frame.dtype == np.uint8,
                        "missing or malformed image")
                number = timing["frame_sequences"][key]
                require(type(number) is int and number in cameras[cam], "frame sequence not recorded")
                stamps.append(cameras[cam][number])
            require(abs(max(stamps) - min(stamps) - timing["image_skew_s"]) < 1e-6
                    and abs(max(abs(x - t) for x in stamps) - timing["state_image_skew_s"]) < 1e-6,
                    "camera or state skew mismatch")
            cutoff = min(stamps) + timing["frame_age_s"]
            require(math.isfinite(cutoff) and max(t, *stamps) <= cutoff + 1e-6,
                    "observation cutoff precedes input")
        actions, response = None, None
        if not inspect:
            response = meta["client_timing"]["response_received_at_s"]
            require(math.isfinite(response) and cutoff <= response + 1e-6,
                    "response precedes observation cutoff")
            with np.load(root / (prefix + "actions.npz"), allow_pickle=False) as data:
                actions = data["actions"]
                validate_actions(actions)
        samples.append((seq, t, actions, response))
    return samples


def events_audit(events, samples, steps, feedback):
    i, active, position = 0, False, 0
    for e in events:
        kind = e["event"]
        if kind == "prediction_feedback":
            require(not active and i < len(samples) and e["observation_sequence"] == samples[i][0],
                    "command sequence differs from observation")
            if len(samples[i]) > 3:
                response = samples[i][3]
                require(math.isfinite(e["monotonic_s"]) and e["monotonic_s"] >= response,
                        "prediction event precedes client response")
            active = True
        if kind in ("model_action", "gripper_command"):
            stamp = e["monotonic_s"]
            require(math.isfinite(stamp), "invalid event timestamp")
            if feedback is not None:
                require(feedback[0][0] <= stamp <= feedback[0][-1], "event outside feedback time range")
        if kind == "gripper_command":
            require(math.isfinite(e["requested"]) and math.isfinite(e["sent"]), "gripper fields")
        if kind == "model_action":
            require(active and e["model_step"] == position and position < steps,
                    "interrupted or duplicated action prefix")
            seq, t, actions = samples[i][:3]
            require(stamp >= t and np.array_equal(actions[position, :7], e["target_joints_deg"])
                    and e["gripper_target"] == actions[position, 7], "target differs from prediction")
            measured = np.asarray(e["measured_joints_deg"])
            require(measured.shape == (7,) and np.isfinite(measured).all(), "bad measured joint vector")
            position += 1
        if kind == "chunk_complete":
            require(active and e["index"] == i and e["executed_steps"] == position == steps,
                    "chunk length or ordering mismatch")
            active, position, i = False, 0, i + 1
    require(not active and i == len(samples), "unmatched predictions or partial execution")
    return i


def _config(root):
    config = read(root / "config.json")
    step = config["policy"]["checkpoint_step"]
    require(type(step) is int and step > 0, "invalid checkpoint step")
    require(type(config.get("synthetic", False)) is bool, "invalid synthetic flag")
    if "capture" in config:
        c = config["capture"]
        require(c["mode"] in ("predict", "inspect", "run") and c["task"] in TASK_PROMPTS
                and c["episode_id"].strip() and type(c["requested_observations"]) is int
                and c["requested_observations"] > 0, "invalid capture metadata")
        if c["mode"] == "inspect":
            duration = c.get("inspect_seconds", 0)
            require(type(duration) in (float, int) and math.isfinite(duration) and duration >= 0,
                    "invalid requested inspection duration")
        if c["mode"] == "run":
            require(type(config["execution"]["stop_between_chunks"]) is bool,
                    "invalid stop_between_chunks value")
    return config


def _events(root):
    events = [json.loads(s) for s in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    require(all(isinstance(e["event"], str) and e["event"].strip() for e in events), "invalid event")
    return events


def audit(root, sync=None, decode=False, *, phone_video=None, phone_times=None):
    root = Path(root)
    errors, warnings = [], []
    out = dict(session=root.name, errors=errors, warnings=warnings, physical_result=None,
               phone_sync=None, cameras={}, feedback=None, synthetic=None, task=None,
               episode_id=None, mode=None, verified_server_step=None, status="review")

    def check(name, fn):
        try:
            return fn()
        except (ValueError, KeyError, IndexError, OSError, TypeError, AttributeError,
                ArithmeticError, BadZipFile, EOFError, csv.Error, subprocess.TimeoutExpired) as exc:
            errors.append(f"{name}: {exc}")
            return None

    config = check("config", lambda: _config(root))
    if config is None:
        return out
    capture = config.get("capture", {"mode": "run"})
    out.update(episode_id=capture.get("episode_id"), mode=capture["mode"],
               configured_step=config["policy"]["checkpoint_step"], task=capture.get("task"),
               synthetic=config.get("synthetic", False))
    log = check("event writer", lambda: read(root / "logging_status.json"))
    if log is not None and (log.get("dropped_events") != 0 or log.get("writer_error", True)
                            or log.get("writer_stopped") is not True):
        errors.append("incomplete event log")
    closed = check("session close", lambda: read(root / "completion.json"))
    if closed is not None and (closed.get("failure", True) or closed.get("cleanup_errors") != []
                               or closed.get("sdk_workers_stopped") is not True):
        errors.append("session failure or incomplete shutdown")
    stream = check("continuous feedback", lambda: read_feedback(root, config))
    feedback = None
    if stream:
        out["feedback"], ts, state = stream
        out["synthetic"] = out["feedback"]["synthetic"]
        feedback = (ts, state)
        if out["feedback"]["intervals_over_two_periods"]:
            warnings.append("long feedback intervals, inspect timestamps")
        if not np.any(np.ptp(state[:, 13:19], axis=0)):
            warnings.append("constant force channels")
        if capture["mode"] == "inspect" and ts[-1] - ts[0] < capture.get("inspect_seconds", 0):
            warnings.append("feedback span shorter than requested static recording")
    if capture["mode"] in ("predict", "run"):
        def verify_server():
            server = read(root / "server_metadata.json")
            require(server.get("checkpoint_step") == out["configured_step"],
                    "checkpoint step differs from config")
            require(server.get("synthetic", out["synthetic"]) is out["synthetic"],
                    "synthetic server metadata mismatch")
            if out["synthetic"] and set(server) == {"checkpoint_step"}:
                warnings.append("synthetic fixture has no model identity")
                return None
            validate_metadata(server, out["configured_step"])
            return server["checkpoint_step"]
        out["verified_server_step"] = check("server", verify_server)
    events = check("events", lambda: _events(root))
    if events is not None:
        out["event_counts"] = dict(Counter(e["event"] for e in events))
        if capture["mode"] != "run" and (any(e["event"] in ("model_action", "gripper_command")
                                            for e in events) or (root / "joint_commands.npz").exists()):
            errors.append("unexpected commands in a non-motion session")
    if capture["mode"] == "run" and "capture" in config:
        out["joint_commands"] = check("joint dispatch", lambda: read_commands(
            root, feedback, events, stop_between_chunks=config["execution"]["stop_between_chunks"]))
    captures, times = {}, {}
    for cam in CAMERAS:
        video = check(cam, lambda: read_camera(root, cam, decode))
        if video:
            out["cameras"][cam], captures[cam], times[cam] = video
            if out["cameras"][cam]["dropped"]:
                errors.append(f"{cam}: dropped video frames")
            if out["cameras"][cam].get("intervals_over_two_periods"):
                warnings.append(f"{cam}: long camera intervals, inspect timestamps")
            if capture["mode"] == "inspect" and times[cam][-1]-times[cam][0] + 1e-6 < capture.get("inspect_seconds", 0):
                warnings.append(f"{cam}: video span shorter than requested static recording")
            commands = out.get("joint_commands")
            if commands and not (times[cam][0] <= commands["start_s"] <= commands["end_s"] <= times[cam][-1]):
                warnings.append(f"{cam}: video does not span all joint returns")
    if phone_video is not None and phone_times is not None:
        errors.append("provide phone_video or phone_times, not both")
    if phone_video is not None:
        phone_times = check("phone video", lambda: phone_pts(phone_video))
    if sync:
        synced = check("phone markers", lambda: align_phone(sync, out["episode_id"], times, phone_times))
        out["phone_sync"] = synced
        if synced:
            if not synced["phone_pts_verified"]:
                warnings.append("phone marker PTS not verified against decoded frames")
            if synced["marker_count"] == 2:
                warnings.append("only two phone markers, no independent residual check")
            period = float(np.median(np.diff(times[synced["camera"]])))
            # Linear rescaling can hide a completely wrong, but collinear, set of
            # event pairs. Warn on duration mismatch even with zero fit residual.
            if abs(synced["elapsed_difference_s"]) > 2 * period:
                warnings.append("phone and reference elapsed times differ by over two median frame intervals")
            if any(abs(r) > period for r in synced["interior_residual_s"]):
                warnings.append("phone alignment residual exceeds a median reference frame interval")
            commands = out.get("joint_commands")
            a, b = synced["host_range_s"]
            if commands and not (a <= commands["start_s"] <= commands["end_s"] <= b):
                warnings.append("phone markers do not span all joint returns")
    else:
        warnings.append("no phone markers supplied")
    if not decode:
        warnings.append("video frame count not decoded")
    samples = check("observation", lambda: observations(root, capture, captures, feedback))
    if samples is not None:
        out["observation_count"] = len(samples)
        if capture.get("requested_observations", len(samples)) != len(samples):
            errors.append("observation count differs from request")
        if events is not None and capture["mode"] == "run":
            out["matched_chunks"] = check("action alignment", lambda:
                events_audit(events, samples, config["execution"]["execute_steps"], feedback))
    out["status"] = "review" if errors else "record_checks_passed"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("--sync", type=Path, help="Phone marker CSV")
    p.add_argument("--phone-video", type=Path, help="Local phone video for checking actual frame PTS")
    p.add_argument("--phone-pts-out", type=Path, help="New CSV of zero-based frame indices and PTS")
    p.add_argument("--decode-video", action="store_true", help="Count video frames with local ffprobe")
    p.add_argument("--out", type=Path, help="New JSON report path")
    args = p.parse_args()
    pts = None
    if args.phone_pts_out:
        if not args.phone_video:
            p.error("--phone-pts-out requires --phone-video")
        pts = phone_pts(args.phone_video)
        args.phone_pts_out.parent.mkdir(parents=True, exist_ok=True)
        with args.phone_pts_out.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["phone_frame_index", "phone_pts_s"])
            writer.writerows(enumerate(pts))
    result = audit(args.session, args.sync, args.decode_video, phone_times=pts,
                   phone_video=None if pts is not None else args.phone_video)
    body = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8") as f:
            f.write(body)
    print(body, end="")
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
