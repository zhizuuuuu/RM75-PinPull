"""Audit a session against its physical clock. No contact or outcome labels inferred."""
from pathlib import Path
import csv
import json
import numpy as np
from .media import VIEWS


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ordered(x):
    x = np.asarray(x)
    if not len(x) or not np.isfinite(x).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Missing, non-finite or unordered timestamps")
    return x


def frames(folder, camera):
    with (folder/"video"/f"{camera}_camera_frames.csv").open(encoding="utf-8-sig") as f:
        items = list(csv.DictReader(f))
    ids = [int(r["capture_index"])+1 for r in items]
    if [int(r["video_frame_index"]) for r in items] != list(range(len(items))):
        raise ValueError(f"Video frames out of order: {folder}/{camera}")
    if not ids or min(ids)<1:
        raise ValueError("Missing or negative camera index")
    ordered(ids)
    times = ordered([float(r["monotonic_time_s"]) for r in items])
    return times, dict(zip(ids, range(len(ids))))


def vectors(t, state, origin):
    if state.shape != (len(t), 56) or not np.isfinite(state).all():
        raise ValueError("Invalid robot state")
    return np.column_stack((ordered(t)-origin, state[:, 7], state[:, 13:19],
                            state[:, 26:32], state[:, :7])).round(7).tolist()


def extract(folder):
    cams = [frames(folder, view) for view in VIEWS]
    session = folder.name
    events = [json.loads(s) for s in (folder/"events.jsonl").read_text().splitlines()]
    cfg = read(folder/"config.json")
    info = read(folder/"logging_status.json")
    if info['dropped_events'] or info['writer_error'] or not info['writer_stopped']:
        raise ValueError(f"Incomplete event log: {session}")
    obs = {}
    for file in sorted(folder.glob("*_observation.npz")):
        idx = int(file.stem.split("_")[0])
        meta = read(folder/f"{idx:05d}_prediction.json")
        timing = meta["observation_timing"]
        with np.load(file, allow_pickle=False) as data:
            state = data["observation.state"]
            prompt = data["prompt"].item()
        with np.load(folder/f"{idx:05d}_actions.npz", allow_pickle=False) as data:
            prediction = data["actions"]
        if prediction.shape != (50, 13) or not np.isfinite(prediction).all():
            raise ValueError("Invalid action chunk")
        seq = timing["state_sequence"]
        if seq in obs or obs and prompt != next(iter(obs.values()))["prompt"]:
            raise ValueError("Mixed targets or repeated state")
        frame_ids = [mapping[timing["frame_sequences"][f"observation.images.{v}_camera"]]
                     for v, (_, mapping) in zip(VIEWS, cams)]
        stamps = [t[i] for i, (t, _) in zip(frame_ids, cams)]
        state_at = timing["state_received_at_s"]
        skew = max(abs(t-state_at) for t in stamps)
        if (abs(skew-timing["state_image_skew_s"]) > 1e-5 or
                max(*stamps, state_at) > meta["client_timing"]["response_received_at_s"]):
            raise ValueError(f"Inconsistent camera timestamps: {session}, {idx}")
        obs[seq] = dict(idx=idx, t=state_at, visible=max(*stamps, state_at), frames=frame_ids,
                        skew=skew, state=state, pred=prediction[:, :8], prompt=prompt,
                        ms=meta["client_timing"]["roundtrip_ms"], played=0)
    labels = list(obs.values())
    ts = ordered([b["t"] for b in labels])
    start = min([t[0] for t, _ in cams] + [ts[0]])
    stop = max(t[-1] for t, _ in cams)
    if (folder/"feedback.npz").exists():
        with np.load(folder/"feedback.npz", allow_pickle=False) as f:
            start = min(start, float(ordered(f["received_at_s"])[0]))
    steps, commands = [], []
    current = None
    for r in events:
        if r["event"] == "prediction_feedback":
            current = obs[r["observation_sequence"]]
        elif r["event"] == "model_action":
            j = r["model_step"]
            if current is None or j != current["played"] or not np.allclose(
                    current["pred"][j], r["target_joints_deg"]+[r["gripper_target"]], atol=1e-5):
                raise ValueError(f"Action / prediction mismatch {session}, {j}")
            current["played"] += 1
            steps.append([r["monotonic_s"]-start, *r["target_joints_deg"], *r["measured_joints_deg"],
                          r["gripper_target"], current["idx"], j])
        elif r["event"] == "gripper_command":
            commands.append([round(r["monotonic_s"]-start, 7), r["sent"]])
    if steps:
        ordered([s[0] for s in steps])
        stop = max(stop, steps[-1][0]+start)
    dense, dispatch = [], []
    if "capture" in cfg or (folder/"feedback.npz").exists():
        status = read(folder/"feedback_status.json")
        if (not status['all_valid_callbacks_retained'] or status['error']
                or status['invalid_callback_count'] or status['episode_id'] != cfg['capture']['episode_id']):
            raise ValueError("Incomplete feedback or identifier mismatch")
        with np.load(folder/"feedback.npz", allow_pickle=False) as f:
            if not np.array_equal(f["sequence"], np.arange(1, len(f["received_at_s"])+1)):
                raise ValueError("Lost feedback")
            dense = vectors(f["received_at_s"], f["state"], start)
    if (folder/"joint_commands.npz").exists():
        with np.load(folder/"joint_commands.npz", allow_pickle=False) as f:
            if int(f["errors"]) or int(f["overwritten"]):
                raise ValueError("Incomplete dispatch trace")
            if len(f["returned_at_s"]):
                dispatch = np.column_stack((ordered(f["returned_at_s"])-start,
                                            f["target_joints_deg"])).round(7).tolist()
    points = vectors(ts, np.stack([o["state"] for o in labels]), start)
    bounds = [dense, dispatch, commands]
    stop = max([stop] + [a[-1][0]+start for a in bounds if a])
    return dict(id=session, episode=cfg.get("capture", {}).get("episode_id"),
                model=cfg['policy']['checkpoint_step'], target=labels[0]["prompt"],
                origin=start, duration=stop-start, times=[(t-start).round(7).tolist() for t, _ in cams],
                obs=[dict(i=o["idx"], t=round(o["visible"]-start, 7), frames=o["frames"],
                          skew=round(o["skew"]*1000, 3), ms=round(o["ms"], 3),
                          played=o["played"], pred=o["pred"].astype(float).round(6).tolist())
                     for o in labels],
                points=points, dense=dense, dispatch=dispatch,
                steps=np.asarray(steps).round(6).tolist(), commands=commands)


def quantile(xs):
    if not len(xs):
        return None
    return dict(zip(("min","median","p95","max"), np.percentile(xs, [0,50,95,100]).round(5).tolist()))


def audit(runs):
    by_run, records, gaps = [], [], []
    for r in runs:
        delta = np.diff([p[0] for p in r["points"]])
        gaps.extend(delta)
        stats = dict(session=r["id"], prompt=r["target"], model=r["model"],
                     observations=len(r["points"]), steps=len(r["steps"]),
                     grip_commands=len(r["commands"]), continuous=len(r["dense"]),
                     max_gap_s=round(float(max(delta)),5) if len(delta) else None)
        by_run.append(stats)
        for o,p in zip(r["obs"],r["points"]):
            pt = dict(session=r["id"], index=o["i"], state_monotonic_s=round(r["origin"]+p[0],7),
                      input_ready_s=round(r["origin"]+o["t"],7), skew_ms=o["skew"],
                      roundtrip_ms=o["ms"], played=o["played"], grip=p[1])
            pt.update(zip(["raw_"+str(i) for i in range(6)]+["zero_"+str(i) for i in range(6)]
                          +["joint_"+str(i+1) for i in range(7)], p[2:]))
            records.append(pt)
    summary = dict(runs=len(runs), observations=len(records), intervals=len(gaps),
                   within_run_gap_s=quantile(gaps), camera_state_skew_ms=quantile([v["skew_ms"] for v in records]),
                   roundtrip_ms=quantile([v["roundtrip_ms"] for v in records]),
                   force_channels={key:quantile([row[key] for row in records])
                                   for key in records[0] if key.startswith(("raw_", "zero_"))},
                   decoded_video_frames=sum(len(t) for r in runs for t in r["times"]),
                   step_matches=sum(v["steps"] for v in by_run), gripper_commands=sum(v["grip_commands"] for v in by_run),
                   sessions_with_feedback_file=sum(bool(r['dense']) for r in runs),
                   source="run sessions with saved observation; pre-action samples; no independent labels")
    return by_run, records, summary
