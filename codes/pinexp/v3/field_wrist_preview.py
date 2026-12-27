"""Read-only comparison using a common as-of wrist observation.

Consumes an externally authorized, connected field_preview.PreviewHost. The
latest callback is captured separately from the immutable model input. No
callbacks are interpolated or substituted. Both preview paths reserve the
same directory so one authorization never implies two inferences.
"""
from __future__ import annotations

from bisect import bisect_right
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from .. import asof
from ..design import digest, load_json, number, require
from . import field_input as field, field_preview as preview, rgbd, session, visual

SCHEMA = "rm75-static-wrist-preview-v1"


def _misses(rig):
    """Native capture notices that could otherwise be masked by a later pair."""
    counts = {"wrist":len(getattr(getattr(rig,"wrist",None),"missing_framesets",()))}
    counts.update({k:len(s.misses) for k,s in getattr(rig,"sides",{}).items()})
    return counts


def _selection(trace, limits):
    """Return indices into the observed reads. Stop at the first eligible wrist."""
    reads = trace["reads"]
    require(reads, "no camera sample")
    start = trace["start_s"]
    deadline = start+trace["timeout_s"]
    first = reads[0]["times"]
    required = max(first["left"],first["right"])
    previous = None
    for i,item in enumerate(reads):
        if previous:
            deadline = min(deadline,min(first["left"],first["right"])+limits["max_frame_age_s"])
        if item["at_s"] > deadline:
            raise TimeoutError("camera alignment budget expired")
        now = number(item["at_s"],"frame read",previous["at_s"] if previous else start,deadline)
        times, ids = item["times"], item["ids"]
        require(item["missing"]==trace["initial_missing"],"frame loss during read")
        require(set(times)==set(ids)==set(visual.VIEWS),"missing camera stream")
        for k in visual.VIEWS:
            number(times[k],k+" frame",max(0.,now-limits["max_frame_age_s"]),now)
            require(type(ids[k]) is int and ids[k]>0,"camera identity")
            if previous:
                newer = ids[k]>previous["ids"][k] and times[k]>previous["times"][k]
                same = ids[k]==previous["ids"][k] and times[k]==previous["times"][k]
                require(newer or (k!="hand" and same),"side frame later than wrist or stalled camera")
        require(max(times.values())-min(times.values())<=limits["max_image_skew_s"],"camera skew")
        if times["hand"] >= required:
            require(i==len(reads)-1,"skipped eligible wrist")
            selected = {k:max(j for j in range(i+1) if reads[j]["times"][k]<=times["hand"])
                        for k in visual.VIEWS}
            oldest = min(reads[j]["times"][k] for k,j in selected.items())
            require(now-oldest<=limits["max_frame_age_s"] and
                    times["hand"]-oldest<=limits["max_image_skew_s"],"retained side frame expired")
            return selected
        previous = item
    return None


def read_wrist_frames(rig, *, source, timeout_s, trace):
    """Read warmed cameras only. Keep earlier sides while waiting for a wrist pair.

    The first eligible wrist ends capture. A failure never initiates a new attempt.
    The caller archives trace even on exceptions. No controller or inference calls.
    """
    require(not trace, "one trace per read")
    clock, limits = source.clock, source.limits
    trace.update(start_s=clock(),timeout_s=number(timeout_s,"camera timeout",1e-9),
                 initial_missing=_misses(rig),reads=[])
    deadline = trace["start_s"]+timeout_s
    batches = []
    while True:
        remaining = deadline-clock()
        if remaining<=0:
            raise TimeoutError("no wrist pair before the camera deadline")
        batch = rig.read_frames(timeout_s=remaining)
        batches.append(batch)
        frames = {k:batch[field._image_key(k)] for k in visual.VIEWS}
        at = clock()
        times = {k:f.captured_at_s for k,f in frames.items()}
        trace["reads"].append(dict(at_s=at,times=times,ids={k:f.sequence for k,f in frames.items()},
                                   missing=_misses(rig)))
        selected = _selection(trace,limits)
        for role,f in frames.items():
            require(f.rgb.dtype==np.uint8 and
                    f.rgb.shape==(*reversed(source.config["visual"]["views"][role]["size_wh"]),3),
                    "unexpected native image")
        if selected is not None:
            trace["selected"]=selected
            return dict(batch, **{field._image_key(k):batches[j][field._image_key(k)]
                                  for k,j in selected.items()})
        # Only temporal misalignment can prompt another read. Do not cover up a
        # missing or corrupt first frameset by reading until the camera recovers.
        hand = frames["hand"]
        z,scale=batch["depth"]
        meta,stamp=rig.wrist_tap.match(hand,z,scale)
        v=source.config["visual"]
        field._depth(meta,stamp,z,v["depth"],v["views"]["hand"],at,terminal=False)
        deadline=min(deadline,min(times["left"],times["right"])+limits["max_frame_age_s"])
        if not source.synthetic:
            wrist=rig.wrist
            with wrist._condition:
                wrist._check_open()
                while wrist._latest is None or wrist._latest.sequence <= hand.sequence:
                    remaining=deadline-clock()
                    if remaining<=0:
                        raise TimeoutError("no newer paired wrist frame before deadline")
                    wrist._condition.wait(remaining)
                    wrist._check_open()


def _sample(record):
    from client.robot_io import PlusStatus, RobotSnapshot
    values = dict(record)
    status = PlusStatus(**values.pop("plus_status"))
    result = RobotSnapshot(plus_status=status, **values)
    require(digest(preview._feedback(result)) == digest(record), "changed callback precision")
    return result


def _snapshot(buffer, frames, source):
    """Take the existing buffer's latest sample and history in one read section.

    RM75StateBuffer uses a reentrant Condition. Never wait for another callback
    or retain the lock during sensor processing, inference or file I/O.
    """
    stamps = {k:frames[field._image_key(k)].captured_at_s for k in visual.VIEWS}
    current, error = None, None
    with nullcontext() if source.synthetic else buffer._condition:
        try:
            current = buffer.get_state(timeout_s=0., max_age_s=source.limits["max_state_age_s"])
        except (RuntimeError, TimeoutError) as exc:
            error = type(exc).__name__ + ": " + str(exc)
        cutoff = source.clock()
        history = buffer.history()
        stats = buffer.stats()
    # Retain every available callback in the original preview history window,
    # including any callback strictly later than the selected model origin.
    rows = [preview._feedback(r) for r in history if
            stamps["hand"]-.45 <= r.received_at_s <= cutoff]
    return dict(freeze_s=cutoff, frame_s=stamps, current_error=error,
                current=preview._feedback(current) if current is not None else None,
                feedback_error=stats["error"], invalid_count=stats["invalid_callback_count"], rows=rows)


def _assess(stream, cfg, deadline):
    """Recompute eligibility and drift from all retained callbacks in original order."""
    from client import feedback_window as windows
    from shared.contract import validate_state

    times = stream["frame_s"]
    hand, freeze = times["hand"], stream["freeze_s"]
    require(set(times) == set(visual.VIEWS), "wrong camera set")
    number(freeze, "freeze", 0, deadline)
    number(hand, "wrist arrival", 0, freeze)
    rows = [_sample(r) for r in stream["rows"]]
    reasons = []
    if stream["feedback_error"] or stream["invalid_count"] != 0:
        reasons.append("invalid feedback callback")
    if stream["current_error"] or stream["current"] is None:
        reasons.append("latest callback unavailable")
    if any(t>hand for t in times.values()):
        reasons.append("side frame later than wrist")
    if not rows or any(type(r.sequence) is not int or not hand-.45<=r.received_at_s<=freeze
                       for r in rows) or any(a.sequence>=b.sequence or a.received_at_s>=b.received_at_s
                                            for a,b in zip(rows,rows[1:])):
        reasons.append("missing or unordered history")
        return dict(reasons=reasons), None, rows
    if stream["current"] != stream["rows"][-1]:
        reasons.append("latest callback differs from retained stream")
    i = bisect_right([r.received_at_s for r in rows], hand)-1
    if i < 0:
        reasons.append("no callback at or before wrist")
        return dict(reasons=reasons), None, rows
    origin, last, span = rows[i], rows[-1], rows[i:]
    if hand-origin.received_at_s > asof.AGE_S:
        reasons.append("stale wrist origin")
    limits = field._limits()
    for tag, sample in (("origin",origin), ("current",last)):
        try:
            field._expiry(cfg,limits,times,sample.received_at_s,0.,freeze,deadline)
        except ValueError as exc:
            reasons.append(tag + ": " + str(exc))
    gap = min(windows.MAX_GAP_S,asof.AGE_S)
    bad_gaps = [b.sequence for a,b in zip(rows,rows[1:]) if
                b.sequence != a.sequence+1 or b.received_at_s-a.received_at_s > gap]
    if bad_gaps:
        reasons.append("sequence or timing gap in retained history")
    q = np.asarray([r.raw_state[:7] for r in span],dtype=np.float64)
    delta = q - q[0]
    peak = np.max(np.abs(delta),axis=0)
    # The deployed helper permits integer millidegrees only on an exact
    # float32 round trip. Its snapshot limit remains 10 mdeg throughout.
    detail = {}
    drift_ok = windows._snapshot_within_limit(q,0,peak,windows.ATTENDED_SPREAD_DEG,detail)
    if not drift_ok:
        reasons.append("snapshot drift exceeds deployment limit")
    bad_status, bad_motion, bad_opening = [], [], []
    for row in span:
        state = validate_state(row.raw_state)
        p = row.plus_status
        if row.arm_mode != 0 or p.system != 0 or p.dof_state != 2 or p.dof_error != 0 or p.online_code != 0:
            bad_status.append(row.sequence)
        if np.any(state[19:26]) or state[32] != 0:
            bad_motion.append(row.sequence)
        if not 0 <= state[7] <= 1000 or state[7] != origin.raw_state[7]:
            bad_opening.append(row.sequence)
    for seqs,label in ((bad_status,"mode or RM+ fault"), (bad_motion,"nonzero speed"),
                       (bad_opening,"opening changed or invalid")):
        if seqs:
            reasons.append(label)
    result = dict(reasons=reasons, history_count=len(rows), origin_index=i, origin_seq=origin.sequence,
                  origin_s=origin.received_at_s, current_seq=last.sequence,current_s=last.received_at_s,
                  callbacks_after_origin=len(span)-1, common_state="last_callback_at_or_before_wrist",
                  origin_age_at_wrist_ms=(hand-origin.received_at_s)*1000,
                  origin_age_at_freeze_ms=(freeze-origin.received_at_s)*1000,
                  current_age_at_freeze_ms=(freeze-last.received_at_s)*1000,
                  current_minus_hand_ms=(last.received_at_s-hand)*1000,
                  freeze_minus_hand_ms=(freeze-hand)*1000, freeze_s=freeze,
                  gap_limit_s=gap,gap_at_seq=bad_gaps,bad_status=bad_status,
                  nonzero_speed=bad_motion,changed_opening=bad_opening,
                  drift_limit_deg=windows.MAX_SNAPSHOT_DRIFT_DEG, drift_check=detail,
                  drift_peak_by_axis_deg=peak.tolist(),drift_max_deg=float(peak.max()),
                  drift_end_deg=delta[-1].tolist(),drift_sequence_deg=delta.tolist(),
                  exact_joint_equality=not np.any(delta).item())
    return result, origin, rows[:i+1]


def _packet(raw, state, proof):
    return dict(target=field.TASK, seq=state["seq"],time_s=state["time_s"],
                feedback_s=state["feedback_s"],frame_s=proof["frame_s"],
                frames={k:raw[k] for k in visual.VIEWS},options=state["options"],
                profile=str(raw["profile"]),
                **{k:raw[k] for k in ("reference","state56",*rgbd.FIELDS)})


def _check_match(proof,stream,assessment,origin,packet,cfg):
    trace=stream["camera"]
    selected=_selection(trace,proof["limits"])
    require(selected is not None and trace["selected"]==selected and
            trace["reads"][-1]["at_s"] <= stream["freeze_s"] and all(
                trace["reads"][j]["times"][k]==proof["frame_s"][k] and
                trace["reads"][j]["ids"][k]==proof["ids"][k] for k,j in selected.items()),
            "different camera alignment")
    require(proof["frame_s"] == stream["frame_s"] and
            proof["sensor_cutoff_s"] >= stream["freeze_s"] and
            proof["seq"] == origin.sequence == assessment["origin_seq"] and
            proof["feedback_s"] == origin.received_at_s and
            np.array_equal(packet["state56"],origin.raw_state), "different inference origin")
    # The current sample and the older common sample both have to satisfy the
    # original limits at the actual FieldInput freeze, including processing time.
    field._expiry(cfg,proof["limits"],proof["frame_s"],assessment["current_s"],
                  0.,proof["sensor_cutoff_s"],proof["deadline_s"])


def inspect_connected(host):
    """Single diagnostic on an already authorized and warmed static host."""
    require(type(host) is preview.PreviewHost and host.reader.motion_enabled is False,
            "static host required")
    cfg, options = preview.diagnostic_config(host.profile, synthetic=host.synthetic,
                                             candidate_deltas=host.candidate_deltas)
    buffer = host.reader.state_buffer
    root = host.folder/"preview"
    if host.synthetic:
        require("bench" not in root.resolve().parts and all(
            getattr(x,"synthetic",None) is True for x in (buffer,host.rig,host.client)),
            "isolated fixture required")
    else:
        require(host.clock is None and "sim" not in root.resolve().parts and
                host.reader.robot is not None and host.reader._owned and not host.reader._finished,
                "external static reader not ready")
        preview._live_inputs(host.rig,buffer,host.client)
    info = dict(schema=SCHEMA,episode_id=host.episode_id,synthetic=host.synthetic,**preview.READ_ONLY)
    root.mkdir(parents=True,exist_ok=False)
    phase, stream, assessment, camera = "source", None, None, {}
    try:
        source = field.FieldInput(cfg,episode_id=host.episode_id,evidence_dir=root/"inputs",
                                  client=host.client,clock=host.clock)
        start = source.clock()
        deadline = start+cfg["horizon_s"]
        session.save(root/"diagnostic.json",dict(**info,config=cfg,options=options,
                                                  start_s=start,deadline_s=deadline))
        phase = "camera"
        timeout = load_json(field.DEPLOY/"configs/deployment.json")["observation"]["startup_timeout_s"]
        frames = read_wrist_frames(host.rig,source=source,timeout_s=timeout,trace=camera)
        phase = "callbacks"
        stream = _snapshot(buffer,frames,source)
        stream["camera"]=camera
        require(start <= stream["freeze_s"],"regressed clock")
        session.save(root/"stream.json",stream)
        assessment, origin, prefix = _assess(stream,cfg,deadline)
        require(not assessment["reasons"],", ".join(assessment["reasons"]))
        phase = "synchronization_or_prediction"
        packet = source.build(frames,origin,wrist=host.rig.wrist_tap,
                              options=deepcopy(options),deadline_s=deadline)
        proof = load_json(source.last_evidence)
        _check_match(proof,stream,assessment,origin,packet,cfg)
        phase = "archive"
        state = session.observation(root,0,packet,deadline,config=cfg)
        preview._save_views(root,packet)
        saved_s = number(source.clock(),"saved",packet["time_s"])
        again = field.verify_input(source.last_evidence,root/"0000-input.npz",cfg,episode_id=host.episode_id)
        require(digest(again)==digest(state),"different model input")
        phase = "advice"
        advice = preview._advice(host.advisor,cfg,packet,prefix,host.episode_id)
        session.save(root/"advice.json",advice)
        advised_s = number(source.clock(),"advised",saved_s)
        report = dict(**info,status="diagnostic_only",agreement=assessment,
                      observation=preview._summary(proof,packet,prefix,advice),options=options,
                      raw_saved_s=saved_s,advice_saved_s=advised_s,files=preview._files(root))
        report["near"] = preview.near_evidence(report)
        session.save(root/"report.json",report)
        return report
    except BaseException as exc:
        session.save(root/"interrupted.json",dict(**info,phase=phase,agreement=assessment,camera=camera,
                     error=type(exc).__name__,detail=str(exc),retained=preview._files(root)))
        raise


def verify_preview(folder, *, advisor=None, review=None):
    """Recheck every retained sample, the model cutoff and both model inputs."""
    root = Path(folder)
    require(not (root/"interrupted.json").exists(),"interrupted wrist preview")
    report, spec = load_json(root/"report.json"),load_json(root/"diagnostic.json")
    eid, cfg = spec["episode_id"], spec["config"]
    require(report["files"]==preview._files(root) and report["schema"]==spec["schema"]==SCHEMA and
            report["episode_id"]==eid and report["synthetic"] is spec["synthetic"] is cfg["synthetic"]
            and report["status"]=="diagnostic_only" and all(report[k] is spec[k] is False
                                                       for k in preview.READ_ONLY),"different wrist archive")
    stream = load_json(root/"stream.json")
    deadline = spec["deadline_s"]
    require(spec["start_s"]<=stream["freeze_s"] and
            deadline==spec["start_s"]+cfg["horizon_s"],"different clock")
    assessment, origin, prefix = _assess(stream,cfg,deadline)
    require(not assessment["reasons"] and digest(assessment)==digest(report["agreement"]),
            "callback or timing mismatch")
    sidecar,path = root/"inputs/0000.json",root/"0000-input.npz"
    proof = load_json(sidecar)
    state = field.verify_input(sidecar,path,cfg,episode_id=eid)
    raw = session._read(path,state["ref"])
    packet = _packet(raw,state,proof)
    _check_match(proof,stream,assessment,origin,packet,cfg)
    require(spec["options"]==state["options"]==report["options"] and
            proof["deadline_s"]==deadline and
            proof["time_s"]<=report["raw_saved_s"]<=report["advice_saved_s"],"different scope")
    for key in (*visual.VIEWS,"aligned_z16"):
        with Image.open(root/(key+".png")) as image:
            require(np.array_equal(np.asarray(image),raw[key]),"changed archived view")
    advice = load_json(root/"advice.json")
    repeated = preview._advice(advisor,cfg,packet,prefix,eid)
    require(digest(advice)==digest(repeated) and
            digest(preview._summary(proof,packet,prefix,advice))==digest(report["observation"]) and
            preview.near_evidence(report)==report["near"],"different BC advice or input summary")
    return dict(**preview.READ_ONLY, episode_id=eid, synthetic=cfg["synthetic"],
                report=session._ref(root/"report.json"),agreement=assessment,
                advice_recomputed="metadata" in repeated, near=preview.near_evidence(report,review))
