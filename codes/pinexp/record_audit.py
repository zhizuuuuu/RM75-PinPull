"""Read-only check of a completed single-operator recording. Prints JSON to stdout.

Usage: python -m pinexp.record_audit PATH_TO_RECORD_DIRECTORY
This is data quality review only. No robot, network, camera or SDK APIs.
"""
import argparse
from pathlib import Path
import json

from .asof import (AGE_S, CAMERAS, causal_index, packet_rows, packet_ok, read_json,
                   read_cameras, validate_record)


def audit(folder):
    import av
    folder = Path(folder)
    meta = validate_record(folder)
    if meta.get("status") not in {"saved", "review_needed", "incomplete"}:
        raise ValueError("not a finalized recording")
    events = [json.loads(s) for s in (folder/"events.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    if not events or events[-1]["name"] != "finalized":
        raise ValueError("missing final event")
    start, end = meta["start_s"], meta["end_s"]
    cams, packets = read_cameras(folder), packet_rows(folder)
    issues = []
    if meta.get("errors") or meta["status"] == "incomplete":
        issues.append("record_or_shutdown_error")
    saved = meta["feedback"]
    if (sum(not p["_rejected"] for p in packets) != saved.get("written_count")
            or sum(p["_rejected"] for p in packets) != saved.get("invalid_count")
            or saved.get("valid_count") != saved.get("written_count")):
        issues.append("packet_totals_mismatch")
    formal = [p for p in packets if start <= p["time_s"] <= end]
    good = [p for p in formal if packet_ok(p)]
    if len(formal) != len(good):
        issues.append("invalid_in_window")
    if any(y["seq"]!=x["seq"]+1 for x,y in zip(formal, formal[1:])):
        issues.append("packet_number_gap")
    stamps = [start] + [p["time_s"] for p in good] + [end]
    max_gap = max(y-x for x,y in zip(stamps, stamps[1:]))
    if not good or max_gap > AGE_S:
        issues.append("feedback_gap_including_edges")
    values = [p["state"][7] for p in good]
    if len(set(values)) < 2:
        issues.append("no_aperture_change")
    masked = [p["seq"] for p in good if not any(p["state"][13:19])]
    if masked:
        issues.append("mask_wrench")
    rows = list(causal_index(folder.name,start,end,cams,packets))
    n = sum(r["inputs_available"] for r in rows)
    if not n:
        issues.append("no_complete_rgb_and_state")
    missing_after_warmup = sum(not r["inputs_available"] for r in rows if r["elapsed_s"] > AGE_S)
    if missing_after_warmup:
        issues.append("partial_rgb_or_state")
    videos = {}
    for role in CAMERAS:
        tab = cams[role]
        formal_cam = [r for r in tab if start <= r["time_s"] <= end]
        rec = read_json(folder / "video" / f"{role}_camera_recording.json")
        path = folder / "video" / f"{role}_camera.mp4"
        if not path.is_file():
            raise ValueError("missing video")
        # File object prevents treating user input as a streaming URL.
        with path.open("rb") as handle, av.open(handle,format="mp4") as media:
            media.streams.video[0].thread_type = "AUTO"
            count = sum(1 for _ in media.decode(video=0))
        if (not formal_cam or len(tab) != count or count != rec.get("recorded_frames")
                or rec.get("error") or rec.get("dropped_frames") or not rec.get("encoder_thread_stopped")
                or any(r["frame"] != i for i,r in enumerate(tab))
                or any(y["capture"]!=x["capture"]+1 for x,y in zip(formal_cam,formal_cam[1:]))):
            issues.append(role+"_video_integrity")
        times = [start] + [r["time_s"] for r in formal_cam] + [end]
        videos[role] = dict(decoded=count,formal=len(formal_cam),
                            first_ms=round((times[1]-start)*1000,3),
                            tail_ms=round((end-times[-2])*1000,3),
                            max_gap_ms=round(max(y-x for x,y in zip(times,times[1:]))*1000,3))
        if not formal_cam or max(times[1]-start,end-times[-2]) > AGE_S:
            issues.append(role+"_window_edge")
    return dict(trial=folder.name, kind=meta["kind"], duration_s=round(end-start,4),
                valid=len(good), rejected=len(formal)-len(good),
                pre_rejected=sum(not packet_ok(p) for p in packets if p["time_s"]<start),
                tail_ms=round((end-stamps[-2])*1000,3), max_gap_ms=round(max_gap*1000,3),
                gripper_min=min(values,default=None), gripper_max=max(values,default=None),
                wrench_mask_seq=masked, videos=videos, rgb_and_state=n,
                missing_after_startup=missing_after_warmup, issues=issues,
                review_only=True, rl_authorized=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("record",type=Path)
    arg=p.parse_args()
    print(json.dumps(audit(arg.record), indent=2, ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
