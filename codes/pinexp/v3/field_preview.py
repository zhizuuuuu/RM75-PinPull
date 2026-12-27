"""One attended, read-only RGB-D / SFT diagnostic with optional BC comparison.

The external host owns all connections, confirmation, recording and cleanup.
No device startup, settings changes, command handles, controller, action selection,
training Session or release path. Run offline verification on the resulting files.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
from PIL import Image

from ..design import digest, load_json, name, number, require
from . import field_input as field, front, rgbd, session, visual

SCHEMA = "rm75-static-field-preview-v1"
READ_ONLY = dict(dispatched=False, motion_authorized=False, eligible_for_rl=False,
                 registered_trial=False, hardware_acceptance=False)
WORK = Path(__file__).resolve().parents[2]/"work"
KIT = WORK/"offline/20261225-02-static-readback"
PROFILE = WORK/"bench/20261225-teleop/raw/20261225_162520_43ef5f14/video/depth_profile.json"


@dataclass(frozen=True)
class PreviewHost:
    """Unconnected objects. The site owner retains exclusive lifecycle control."""
    folder: Path
    episode_id: str
    rig: object
    reader: object
    client: object
    profile: dict
    candidate_deltas: list
    advisor: object
    synthetic: bool
    clock: object

    def inspect_connected(self):
        """Caller has already authorized one inference and warmed all inputs."""
        require(self.reader.motion_enabled is False, "motion handle not allowed")
        if not self.synthetic:
            require(self.reader.robot is not None and self.reader._owned and
                    not self.reader._finished, "external static reader not ready")
        # RM75Robot.connect replaces the state buffer. Bind it only at this point.
        return preview_once(self.folder/"preview", episode_id=self.episode_id, rig=self.rig,
                            state_buffer=self.reader.state_buffer, client=self.client,
                            profile=self.profile, synthetic=self.synthetic,
                            candidate_deltas=self.candidate_deltas, advisor=self.advisor, clock=self.clock)


def preview_host(folder, *, episode_id, candidate_deltas=(), advisor=None, fixture=None):
    """Assemble the existing diagnostic objects without connecting or writing.

    The caller reserves a NEW root, including video/ and push_check.json, before
    its authorized external lifecycle starts. Never reuse an old static run.
    A fixture is a bundle of simulated reader, client, rig, profile and clock.
    """
    root = Path(folder)
    name(episode_id, "episode")
    require(not root.exists(), "prior directory")
    candidates = deepcopy(list(candidate_deltas))
    if fixture is not None:
        require("bench" not in root.resolve().parts and fixture.synthetic is True and all(
            x.synthetic is True for x in (fixture.reader,fixture.client,fixture.rig)),
            "isolated fixture required")
        return PreviewHost(root, episode_id, fixture.rig, fixture.reader, fixture.client,
                           fixture.profile, candidates, advisor, True, fixture.clock)

    from client.feedback_capture import CAPACITY
    from client.policy_client import PolicyClient
    from client.settings import load_settings, validate_hardware_config
    from rgbd_capture.capture import RGBDRig, configure
    from shared import clock

    require("sim" not in root.resolve().parts, "field objects cannot produce a simulated record")
    reader_path, template = KIT/"checks/receiver.py", KIT/"templates/predict-only.json"
    require(sha256(reader_path.read_bytes()).hexdigest() ==
            "5d6ffd9e4ac83f9a054934e1dc53c0a6a201aebcdcc5c187b7a28394cb66de0a" and
            sha256(template.read_bytes()).hexdigest() ==
            "d81fe4ad6a105bc80bb05f2c0dc6c35b8c49293ffa5593fc5dff6547d306a14f", "changed static kit")
    spec = spec_from_file_location("rm75_static_reader", reader_path)
    receiver = module_from_spec(spec)
    spec.loader.exec_module(receiver)
    cfg = load_settings(template)
    deployed = load_settings(field.DEPLOY/"configs/deployment.json")
    require(all(cfg[k] == deployed[k] for k in ("robot","cameras","policy","observation","logging")) and
            all(cfg["confirmations"][k] is False for k in (
                "motion_limits","control_and_stop","gripper_mapping","autodl_inference")),
            "changed preflight configuration")
    validate_hardware_config(cfg, motion=False, inference=False)
    configure(cfg)
    profile = load_json(PROFILE)
    protocol, _ = diagnostic_config(profile, synthetic=False, candidate_deltas=candidates)
    require(digest(protocol["visual"]["depth"]) == load_json(
        WORK/"offline/20261226-01-five-demos/results/base/summary.json")["profile_sha256"],
        "depth profile differs from demonstrations")
    robot = dict(cfg["robot"], record_plus_status=True, verify_arm_status=True,
                 feedback_history_capacity=CAPACITY)
    reader = receiver.StaticReader(robot, motion_enabled=False, log_path=root/"push_check.json")

    class SynchronizedRig(field.WristTapMixin, RGBDRig):
        pass

    rig = SynchronizedRig(cfg["cameras"], recording_config=cfg["logging"]["video"],
                          recording_dir=root/"video", session_start_s=clock.monotonic())
    policy = cfg["policy"]
    client = PolicyClient(policy["uri"],timeout_s=policy["transport_timeout_s"],
                          checkpoint_step=policy["checkpoint_step"])
    return PreviewHost(root, episode_id, rig, reader, client, profile, candidates, advisor, False, None)


def diagnostic_config(profile, *, synthetic, candidate_deltas=()):
    """Form a measurement-only schema. Never derive offsets from the BC output."""
    from shared.contract import MODEL_SHA256
    from rgbd_capture.sync_audit import MAX_SKEW_MS

    deploy = load_json(field.DEPLOY / "configs/deployment.json")
    execution = deploy["execution"]
    require(type(synthetic) is bool and execution["model_hz"] == 30, "unexpected scope or model rate")
    depth = rgbd.profile(profile, max_skew_s=MAX_SKEW_MS/1000, normalize_m=1.)
    views = {}
    for k in visual.VIEWS:
        camera = deploy["cameras"][k+"_camera"]
        wh = depth["color"]["wh"] if synthetic else [camera["width"], camera["height"]]
        views[k] = dict(size_wh=wh, crop_xyxy=[0,0,*wh])
    # Session's visual schema requires a nonempty catalog and positive scales.
    # When no offsets were explicitly supplied the zero row is excluded from
    # options. The input has only 'observe' and the advisor reports no comparison.
    catalog = [list(x) for x in candidate_deltas]
    options = [visual.choice("refine", d) for d in catalog] or [visual.choice("observe")]
    v = dict(views=views, depth=depth, segment_length=6, pose_scale_deg=[1.]*7,
             reference_scale_deg=[1.]*7, catalog_deg=catalog or [[0.]*7])
    q = np.asarray(v["catalog_deg"], dtype=float)
    require(q.shape == (len(v["catalog_deg"]), 7) and np.isfinite(q).all(), "expected seven offsets")
    cfg = dict(schema=visual.SCHEMA, synthetic=synthetic, visual=v,
               versions=dict(base="synthetic" if synthetic else MODEL_SHA256, perception=digest(v),
                             controller="none", protocol=SCHEMA, tool="flange-diagnostic"),
               batches=dict(train=["unused"], dev=[], eval=[]),
               limit=np.maximum(1., np.max(np.abs(q),axis=0)).tolist(),
               horizon_s=deploy["policy"]["transport_timeout_s"] + deploy["observation"]["startup_timeout_s"],
               age_s=execution["max_observation_age_s"], neighbors=1, radius=1., action_radius=0.,
               timing_version=None, gamma=1., reward=dict(first=1.,miss=1.,potential=0.,time=0.,effort=0.))
    return front.config(cfg), options


def _live_inputs(rig, state_buffer, client):
    from client.robot_io import RM75StateBuffer
    from client.policy_client import PolicyClient
    from rgbd_capture.capture import RGBDRig, configure
    require(isinstance(rig, field.WristTapMixin) and isinstance(rig, RGBDRig) and
            not getattr(rig, "synthetic", False), "paired field rig required")
    require(type(state_buffer) is RM75StateBuffer and type(client) is PolicyClient,
            "expected the deployed feedback buffer and policy client")
    deploy = configure(load_json(field.DEPLOY / "configs/deployment.json"))
    require(state_buffer._verify_arm_ip == deploy["robot"]["ip"], "feedback origin not verified")
    for key, camera in deploy["cameras"].items():
        for item in ("serial", "width", "height", "fps", "observation_key"):
            require(rig.config[key][item] == camera[item], "different camera source")
    require(client._ws is not None and client.uri == deploy["policy"]["uri"],
            "external configured policy connection required")


def _feedback(row):
    return dict(sequence=row.sequence, received_at_s=row.received_at_s, raw_state=row.raw_state.tolist(),
                plus_status=asdict(row.plus_status), arm_mode=row.arm_mode,
                grip_idle_since=row.grip_idle_since)


def _capture(buffer, hand_s, source):
    snap = buffer.get_state(timeout_s=0., max_age_s=source.limits["max_state_age_s"])
    stats = buffer.stats()
    require(not stats["error"] and stats["invalid_callback_count"] == 0, "feedback fault")
    status = snap.plus_status
    require(snap.arm_mode == 0 and status.system == status.online_code == status.dof_error == 0 and
            status.dof_state == 2 and not np.any(snap.raw_state[19:26]) and snap.raw_state[32] == 0,
            "stationary arm and idle gripper not confirmed")
    # Freeze before sending. An asynchronous callback after this sequence cannot
    # become a BC input, even if its state would be more convenient.
    rows = [r for r in buffer.history() if r.sequence <= snap.sequence and
            r.received_at_s >= min(hand_s,snap.received_at_s) - .45]
    if not rows or rows[-1].sequence != snap.sequence:
        rows = [snap]  # real latest sample only, no fabricated historical callback
    require(_feedback(rows[-1]) == _feedback(snap) and all(
        a.sequence < b.sequence and a.received_at_s < b.received_at_s
        for a,b in zip(rows, rows[1:])), "mismatched feedback history")
    return snap, rows


def _advice(advisor, cfg, packet, rows, eid):
    try:
        from .bc_advice import Advisor
        if advisor is None:
            advisor = Advisor()
        require(type(advisor) is Advisor, "unrecognized advisor")
        out = advisor.evaluate(cfg, packet, rows, synthetic=cfg["synthetic"], episode_id=eid)
        require(out["episode_id"] == eid and out["synthetic"] is cfg["synthetic"] and
                out["dispatched"] is out["eligible_for_rl"] is out["motion_authorized"] is False,
                "bad advice provenance")
        return out
    except (ImportError, OSError, ValueError, KeyError, TypeError) as exc:
        return dict(status="unavailable", episode_id=eid, synthetic=cfg["synthetic"],
                    reasons=[type(exc).__name__ + ": " + str(exc)], **READ_ONLY)


def _summary(proof, raw, rows, advice):
    stamps, feedback = proof["frame_s"], proof["feedback_s"]
    frozen = proof["sensor_cutoff_s"]
    state = raw["state56"]
    hand = stamps["hand"]
    return dict(
        clock=proof["clock"], feedback_seq=proof["seq"], snapshot_s=feedback,
        frame_s=stamps, frame_sequences=proof["ids"], original_wrist_stamp=proof["stamp"],
        cutoff_s=frozen, max_image_skew_ms=(max(stamps.values())-min(stamps.values()))*1000,
        max_state_image_skew_ms=max(abs(t-feedback) for t in stamps.values())*1000,
        oldest_input_age_ms=(frozen-min(feedback,*stamps.values()))*1000,
        rgbd_skew_ms=float(raw["rgbd_skew_s"])*1000,
        z16_valid_fraction=float(np.count_nonzero(raw["aligned_z16"])/raw["aligned_z16"].size),
        history_count=len(rows), history_start_s=rows[0].received_at_s,
        history_before_wrist=sum(r.received_at_s <= hand for r in rows),
        joints_deg=state[:7].tolist(), opening=float(state[7]), raw_force=state[13:19].tolist(),
        zero_force=state[26:32].tolist(), joint_speed=state[19:26].tolist(),
        opening_speed=float(state[32]), gripper_current=float(state[44]),
        arm_mode=rows[-1].arm_mode, plus_status=asdict(rows[-1].plus_status),
        request_id=proof["request_id"], request_s=proof["request_s"], response_s=proof["response_s"],
        request_to_receive_ms=1000*(proof["response_s"]-proof["request_s"]),
        input_sha256=proof["raw_sha256"], reference_6x13=raw["reference"].tolist(),
        reference_clock="nominal 30 Hz, first 6 of 50", bc_status=advice["status"],
        bc_reasons=advice["reasons"])


def near_evidence(report, review=None):
    """Link an optional post-hoc observation. Never satisfy a live target check."""
    s = report["observation"]
    key = dict(episode_id=report["episode_id"], seq=s["feedback_seq"], target=field.TASK,
               raw_sha256=s["input_sha256"])
    gaps = ["no_validated_online_target", "no_validated_action_set", "no_execution_or_release_check",
            "no_closure_or_handoff_check", "external_recorder_cleanup_not_checked"]
    if not any(a["mode"] == "refine" for a in report["options"]):
        gaps.append("no_comparison_offsets")
    if s["bc_status"] != "compared":
        gaps.append("bc_comparison_unavailable")
    if s["opening"] <= 20:
        gaps.append("outside_open_gripper_demo_inputs")
    if review is None:
        gaps.append("no_target_review")
        return dict(key=key, review_status="missing", missing=gaps, online_proof=False)
    require(all(review[k] == v for k,v in key.items()) and type(review["visible"]) is bool,
            "target review not bound to this observation")
    return dict(key=key, review_status="posthoc_only", visible=review["visible"],
                ref=name(review["ref"],"review reference"), missing=gaps, online_proof=False)


def _save_views(root, packet):
    views = dict(packet["frames"], aligned_z16=packet["aligned_z16"])
    for k, array in views.items():
        with (root/(k+".png")).open("xb") as output:
            Image.fromarray(array).save(output, format="PNG")


def _files(root):
    return {f.relative_to(root).as_posix():session._ref(f) for f in sorted(root.rglob("*"))
            if f.is_file() and f != root/"report.json"}


def preview_once(folder, *, episode_id, rig, state_buffer, client, profile, synthetic,
                 candidate_deltas=(), advisor=None, clock=None):
    """Read once from a warmed, externally authorized rig and motion-free host.

    Pass the existing robot.state_buffer, not the robot/controller. The owner
    retains all lifecycle duties. Diagnostics must have a fresh separate folder.
    """
    from shared import clock as host
    root = Path(folder)
    cfg, options = diagnostic_config(profile, synthetic=synthetic, candidate_deltas=candidate_deltas)
    if synthetic:
        require("bench" not in root.resolve().parts and
                all(getattr(x, "synthetic", False) is True for x in (rig, state_buffer, client)),
                "simulated input must stay separate")
    else:
        require(clock is None and "sim" not in root.resolve().parts, "live input or clock mismatch")
        _live_inputs(rig, state_buffer, client)
    now = host.monotonic if clock is None else clock
    info = dict(schema=SCHEMA, episode_id=name(episode_id,"episode"), synthetic=synthetic, **READ_ONLY)
    root.mkdir(parents=True, exist_ok=False)
    phase, captured = "source", None
    started = number(now(), "start")
    try:
        session.save(root/"diagnostic.json", dict(**info, config=cfg, options=options))
        source = field.FieldInput(cfg, episode_id=episode_id, evidence_dir=root/"inputs",
                                  client=client, clock=clock)
        phase = "camera"
        timeout = load_json(field.DEPLOY/"configs/deployment.json")["observation"]["startup_timeout_s"]
        frames = rig.read_frames(timeout_s=timeout)
        phase = "feedback"
        snap, rows = _capture(state_buffer, frames[field._image_key("hand")].captured_at_s, source)
        captured = dict(seq=snap.sequence, feedback_s=snap.received_at_s,
                        frame_s={k:frames[field._image_key(k)].captured_at_s for k in visual.VIEWS})
        phase = "synchronization_or_prediction"
        deadline = started+cfg["horizon_s"]
        packet = source.build(frames, snap, wrist=rig.wrist_tap, options=deepcopy(options),
                              deadline_s=deadline)
        built = number(now(), "input saved", packet["time_s"])
        phase = "archive"
        session.save(root/"feedback.json", [_feedback(r) for r in rows])
        state = session.observation(root, 0, packet, deadline, config=cfg)
        _save_views(root, packet)
        saved = number(now(), "raw saved", built)
        phase = "verification"
        observed = field.verify_input(source.last_evidence, root/"0000-input.npz",cfg,episode_id=episode_id)
        require(digest(observed) == digest(state), "retained input differs")
        verified = number(now(), "verified", saved)
        phase = "advice"
        advice = _advice(advisor, cfg, packet, rows, episode_id)
        session.save(root/"advice.json", advice)
        advised = number(now(), "advice saved", verified)
        proof = load_json(source.last_evidence)
        summary = _summary(proof, packet, rows, advice)
        times = dict(start_s=started, input_saved_s=built, raw_saved_s=saved, verified_s=verified,
                     advice_saved_s=advised, raw_write_ms=(saved-built)*1000,
                     receive_to_saved_ms=(saved-proof["response_s"])*1000,
                     advice_including_write_ms=(advised-verified)*1000)
        report = dict(**info, status="diagnostic_only", observation=summary, options=options,
                      timing=times, files=_files(root))
        report["near"] = near_evidence(report)
        session.save(root/"report.json",report)
        return report
    except BaseException as exc:
        session.save(root/"interrupted.json", dict(**info, phase=phase, start_s=started, end_s=now(),
                     captured=captured,
                     error=type(exc).__name__, detail=str(exc), retained=_files(root)))
        raise


def verify_preview(folder, *, advisor=None, review=None):
    """Read-only archival check. Recompute the BC comparison when available."""
    from client.robot_io import RobotSnapshot, PlusStatus
    root = Path(folder)
    require(not (root/"interrupted.json").exists(), "interrupted preview")
    report, spec = load_json(root/"report.json"), load_json(root/"diagnostic.json")
    cfg, eid = spec["config"], report["episode_id"]
    require(report["files"] == _files(root) and report["schema"] == spec["schema"] == SCHEMA and
            report["status"] == "diagnostic_only" and report["synthetic"] is spec["synthetic"]
            is cfg["synthetic"] and eid == spec["episode_id"] and all(
                report[k] is spec[k] is False for k in READ_ONLY), "different preview files or scope")
    path = root/"0000-input.npz"
    side = root/"inputs/0000.json"
    state = field.verify_input(side, path, cfg, episode_id=eid)
    raw = session._read(path,state["ref"])
    proof = load_json(side)
    rows = []
    for values in load_json(root/"feedback.json"):
        status = PlusStatus(**values.pop("plus_status"))
        rows.append(RobotSnapshot(plus_status=status, **values))
    require(rows and rows[-1].sequence == state["seq"] and rows[-1].received_at_s == state["feedback_s"]
            and np.array_equal(rows[-1].raw_state,raw["state56"]) and
            all(a.sequence<b.sequence and a.received_at_s<b.received_at_s for a,b in zip(rows,rows[1:])),
            "different feedback history")
    for role in (*visual.VIEWS, "aligned_z16"):
        with Image.open(root/(role+".png")) as img:
            require(np.array_equal(np.asarray(img),raw[role]), "different review image")
    advice = load_json(root/"advice.json")
    require(spec["options"] == state["options"] == report["options"] and
            digest(report["observation"]) == digest(_summary(proof,raw,rows,advice)) and
            near_evidence(report) == report["near"], "changed preview summary")
    timing = report["timing"]
    times = [timing["start_s"], proof["sensor_cutoff_s"], proof["time_s"],
             *(timing[k+"_s"] for k in ("input_saved","raw_saved","verified","advice_saved"))]
    require(times == sorted(times) and timing["start_s"]+cfg["horizon_s"] == proof["deadline_s"] and
            timing["raw_write_ms"] == (times[4]-times[3])*1000 and
            timing["receive_to_saved_ms"] == (times[4]-proof["response_s"])*1000 and
            timing["advice_including_write_ms"] == (times[6]-times[5])*1000, "changed save timing")
    replayed = False
    if "metadata" in advice:
        packet = {k:raw[k] for k in ("reference", "state56", *rgbd.FIELDS)}
        packet.update(target=field.TASK, time_s=state["time_s"], feedback_s=state["feedback_s"],
                      seq=state["seq"], frame_s=proof["frame_s"], frames={k:raw[k] for k in visual.VIEWS},
                      options=state["options"], profile=str(raw["profile"]))
        repeated = _advice(advisor,cfg,packet,rows,eid)
        require(digest(advice) == digest(repeated), "different BC advice or model")
        replayed = True
    return dict(**READ_ONLY, episode_id=eid, synthetic=cfg["synthetic"], report=session._ref(root/"report.json"),
                advice_recomputed=replayed, near=near_evidence(report, review))
