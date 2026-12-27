"""One visual RGB-D packet for a v3 Session. No device or transport startup.

Put the pinned pi05_deploy on PYTHONPATH. The execution owner supplies live
inputs and an already authorized, connected PolicyClient. It alone confirms the
target, options, latches, dispatch deadlines and receipts. This module never
selects an action. Test clocks and test clients require a synthetic protocol.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Lock

import numpy as np

from ..design import digest, load_json, name, number, require
from . import front, rgbd, session, visual

TASK = "pull_out_lu"
DEPLOY = Path(__file__).resolve().parents[3] / "pi05_deploy"
SCHEMA = "rm75-visual-input-evidence-v1"


def _image_key(role):
    return f"observation.images.{role}_camera"


def _read_only(a):
    value = np.array(a, copy=True, order="C")
    value.setflags(write=False)
    return value


def _fingerprint(values):
    """Bind array names, shapes, dtypes and exact bytes, independent of ZIP metadata."""
    def fingerprint(a):
        x = np.asarray(a)
        require(not x.dtype.hasobject, "object array")
        return [x.dtype.str, list(x.shape), sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()]
    return digest({k: fingerprint(v) for k, v in values.items()})


class WristTap:
    """Intercept original frameset metadata, without reading a camera twice.

    WristCapture submits the same immutable RGB and aligned Z16 objects that
    latest_pair publishes. Retain a bounded set of references only. A frame
    dropped by the recorder cannot become a decision input.
    """
    def __init__(self, recorder):
        self.recorder = recorder
        self._lock = Lock()
        self._pairs = deque(maxlen=4)
        self._profile = None
        self._seq = 0
        self._closed = False

    def start(self, profile):
        with self._lock:
            require(not self._closed and self._profile is None, "wrist already started or closed")
            require(profile.get("temporal_filter") is False and profile.get("hole_filling") is False,
                    "unverified depth filtering")
            self.recorder.start(profile)
            self._profile = deepcopy(profile)

    def submit(self, rgb, native, aligned, stamp):
        accepted = self.recorder.submit(rgb, native, aligned, stamp)
        with self._lock:
            self._seq += 1
            if accepted and not self._closed:
                self._pairs.append((self._seq, rgb, aligned, deepcopy(stamp)))
        return accepted

    def match(self, frame, depth, scale):
        with self._lock:
            require(not self._closed and self._profile is not None, "inactive wrist")
            require(self._profile["depth_scale_m"] == scale, "depth scale mismatch")
            for seq, rgb, aligned, stamp in reversed(self._pairs):
                if (seq == frame.sequence and rgb is frame.rgb and aligned is depth and
                        stamp["host_received_s"] == frame.captured_at_s):
                    require(not rgb.flags.writeable and not aligned.flags.writeable,
                            "mutable frameset buffers")
                    return deepcopy(self._profile), deepcopy(stamp)
        raise ValueError("no recorded matching wrist pair")

    def close(self):
        with self._lock:
            self._closed = True
            self._pairs.clear()
        return self.recorder.close()


class WristTapMixin:
    """Use before rgbd_capture.capture.RGBDRig in the class bases."""
    def _open_wrist(self, cfg, recorder):
        self.wrist_tap = WristTap(recorder)
        return super()._open_wrist(cfg, self.wrist_tap)


def _request(state, frames):
    from client.observation import preprocess_observation
    from shared.contract import TASK_PROMPTS
    return preprocess_observation({
        "observation.state": state, "prompt": TASK_PROMPTS[TASK],
        **{_image_key(k): frames[k] for k in visual.VIEWS}
    })


def _raw_values(packet):
    return dict(state56=packet["state56"], aligned_z16=packet["aligned_z16"], **packet["frames"])


def _limits():
    deploy = load_json(DEPLOY / "configs/deployment.json")
    limits = {k: deploy["observation"][k] for k in
              ("max_frame_age_s", "max_image_skew_s", "max_state_image_skew_s")}
    limits["max_state_age_s"] = deploy["execution"]["max_state_age_s"]
    return limits


def _expiry(c, limits, times, feedback_s, earliest, frozen, deadline):
    number(earliest, "earliest input")
    number(deadline, "episode deadline", earliest)
    number(frozen, "sensor cutoff", earliest, deadline)
    number(feedback_s, "feedback time", earliest, frozen)
    for role in visual.VIEWS:
        number(times[role], role + " time", earliest, frozen)
    require(frozen - feedback_s <= limits["max_state_age_s"], "stale feedback")
    require(frozen - min(times.values()) <= limits["max_frame_age_s"] and
            max(times.values()) - min(times.values()) <= limits["max_image_skew_s"] and
            max(abs(t-feedback_s) for t in times.values()) <= limits["max_state_image_skew_s"],
            "image/feedback timing mismatch")
    expires = min(deadline, min(feedback_s, *times.values()) + c["age_s"])
    require(frozen <= expires, "input too old")
    return expires


def _depth(meta, stamp, aligned, profile, view, cutoff, *, terminal):
    for channel in ("color", "depth"):
        name(stamp[channel + "_domain"], "device clock domain")
        number(stamp[channel + "_ms"], "device timestamp")
        require(type(stamp[channel]) is int and stamp[channel] >= 0, "device frame number")
    # Device stamps only measure intra-frameset skew. Host receipt determines availability.
    fields = rgbd.from_archive(dict(meta, stamps=[stamp]), dict(aligned_z16=[aligned]), 0, profile)
    cells = rgbd.extract(profile, view, fields, cutoff=cutoff, hand_s=stamp["host_received_s"])
    # Session deliberately allows an occluded grasp at the terminal observation.
    if not terminal:
        rgbd.features(profile, cells)
    return fields


class FieldInput:
    """Build sequential packets and write-once sidecars in a new, separate directory.

    One instance per episode. The synthetic client must explicitly declare
    synthetic=True. Its response has the same format as PolicyClient.infer.
    """
    def __init__(self, config, *, episode_id, evidence_dir, client, clock=None):
        from shared import clock as host
        from client.policy_client import PolicyClient

        self.config = deepcopy(front.config(config))
        require(config["schema"] == visual.SCHEMA and "depth" in config["visual"],
                "expected v3 visual and wrist depth")
        self.episode = name(episode_id, "episode")
        self.client = client
        self.directory = Path(evidence_dir)
        self.synthetic = config["synthetic"]
        if self.synthetic:
            require(getattr(client, "synthetic", None) is True and not isinstance(client, PolicyClient),
                    "test reference requires a synthetic client")
            require("bench" not in self.directory.resolve().parts, "test inputs cannot enter bench")
        else:
            require(clock is None and type(client) is PolicyClient, "live policy client and host clock required")
            self._check_model()
        self.clock = host.monotonic if clock is None else clock
        self.limits = _limits()
        self._previous = None
        self._lock = Lock()
        self._seen = set()
        self._index = 0
        self._finished = False
        self.last_response_s = self.last_evidence = None
        self.directory.mkdir(parents=True, exist_ok=False)

    def _check_model(self):
        from shared.contract import validate_metadata, MODEL_SHA256
        require(self.client.checkpoint_step == 135000 and
                self.config["versions"]["base"] == MODEL_SHA256, "wrong VLA base")
        validate_metadata(self.client.metadata, 135000)

    def build(self, frames, snapshot, *, wrist, options, deadline_s, terminal=False, not_before_s=0.):
        """Freeze the observation before inference. Do not reuse references across packets."""
        require(self._lock.acquire(blocking=False), "concurrent packet request")
        try:
            require(not self._finished, "episode already terminal or interrupted")
            return self._build(frames, snapshot, wrist, deepcopy(options), deadline_s, terminal, not_before_s)
        except BaseException:
            self._finished = True
            raise
        finally:
            self._lock.release()

    def _build(self, frames, snapshot, wrist, options, deadline, terminal, earliest):
        from shared.contract import validate_actions, validate_state
        from client.robot_io import RobotSnapshot
        from client.cameras import CameraFrame

        self.last_response_s = self.last_evidence = None
        c = self.config
        p = c["visual"]
        limits = self.limits
        frozen = self.clock()
        require(type(terminal) is bool and type(options) is list and (not options) == terminal,
                "options/terminal mismatch")
        require(len(set(tuple(front.vector(c, opt)) for opt in options)) == len(options), "duplicate options")
        if not self.synthetic:
            self._check_model()
            require(type(wrist) is WristTap and type(snapshot) is RobotSnapshot and all(
                type(frames[_image_key(k)]) is CameraFrame for k in visual.VIEWS), "live snapshots required")
        require(type(snapshot.sequence) is int and snapshot.sequence > 0, "feedback sequence")
        feedback_s = snapshot.received_at_s
        state = _read_only(validate_state(snapshot.raw_state))
        number(float(state[7]), "opening", 0, 1000)
        views = {k: frames[_image_key(k)] for k in visual.VIEWS}
        times = {k: v.captured_at_s for k, v in views.items()}
        ids = {k: v.sequence for k, v in views.items()}
        require(all(type(i) is int and i > 0 for i in ids.values()), "camera sequence")
        expires = _expiry(c, limits, times, feedback_s, earliest, frozen, deadline)
        z, scale = frames["depth"]
        meta, stamp = wrist.match(views["hand"], z, scale)
        native = {}
        for k,v in views.items():
            require(v.rgb.shape == (*reversed(p["views"][k]["size_wh"]), 3) and
                    v.rgb.dtype == np.uint8, "unexpected native image")
            native[k] = _read_only(v.rgb)
        pair = _depth(meta, stamp, _read_only(z), p["depth"], p["views"]["hand"], frozen,
                      terminal=terminal)
        if self._previous is not None:
            old = self._previous
            rgbd.new_pair(old["pair"], pair)
            require(old["deadline_s"] == deadline and old["seq"] < snapshot.sequence and
                    old["feedback_s"] < feedback_s and all(
                        old["frame_s"][k] < times[k] and old["ids"][k] < ids[k] for k in visual.VIEWS),
                    "deadline changed or repeated stream")
        packet = dict(feedback_s=feedback_s, frame_s=times, frames=native, state56=state,
                      seq=snapshot.sequence, target=TASK, timing_score=None, timing_version=None,
                      options=options, profile=c["versions"]["perception"], **pair)
        proof = dict(schema=SCHEMA, episode_id=self.episode, index=self._index, synthetic=self.synthetic,
                     config_sha256=digest(c), options=options, terminal=terminal, target=TASK,
                     clock="fixture" if self.synthetic else "time.perf_counter", deadline_s=deadline,
                     sensor_cutoff_s=frozen, not_before_s=earliest, seq=snapshot.sequence, feedback_s=feedback_s,
                     frame_s=times, ids=ids, stamp=stamp, limits=limits,
                     raw_sha256=_fingerprint(_raw_values(packet)), eligible_for_rl=False)
        prefix = self.directory / f"{self._index:04d}"
        if terminal:
            packet.update(time_s=frozen, reference=_read_only(np.empty((0,13), np.float32)))
        else:
            require(deadline > frozen, "expired request")
            request = _request(state, native)
            proof["request_sha256"] = _fingerprint(request)
            proof["request_ref"] = session._store(prefix.with_suffix(".request.npz"), request)
            issued = number(self.clock(), "request time", frozen, expires)
            reply = self.client.infer(request)
            decision = number(self.clock(), "decision time", issued, expires)
            require(_fingerprint(request) == proof["request_sha256"], "changed VLA request")
            rid = name(reply["request_id"], "request id")
            require(rid not in self._seen, "reused VLA response")
            self._seen.add(rid)
            timing = reply["client_timing"]
            received = number(timing["response_received_at_s"], "VLA response time", issued, decision)
            if not self.synthetic:
                self._check_model()
                require(timing["uploaded_image_shapes"] == {
                    _image_key(k): [224,224,3] for k in visual.VIEWS}, "wrong uploaded shape")
                proof["model_metadata"] = deepcopy(self.client.metadata)
            actions = validate_actions(reply["actions"])
            require(np.array_equal(actions, reply["actions"]), "lossy VLA reference")
            proof.update(request_id=rid, request_s=issued, response_s=received,
                         client_timing=deepcopy(timing),
                         response_ref=session._store(prefix.with_suffix(".response.npz"), {"actions":actions}))
            packet.update(time_s=decision, reference=_read_only(actions[:p["segment_length"]]))
            self.last_response_s = received
        require((terminal or deadline > packet["time_s"]) and
                deadline - packet["time_s"] <= c["horizon_s"], "deadline outside protocol")
        proof.update(time_s=packet["time_s"], reference_sha256=_fingerprint({"reference":packet["reference"]}))
        path = prefix.with_suffix(".json")
        session.save(path, proof)
        number(self.clock(), "evidence time", packet["time_s"], expires)
        self._previous = dict(pair={k:pair[k] for k in ("color_id","depth_id","depth_received_s")},
                              seq=snapshot.sequence, feedback_s=feedback_s, frame_s=times.copy(), ids=ids,
                              deadline_s=deadline)
        self._index += 1
        self.last_evidence = path
        self._finished = terminal
        return packet


def verify_input(evidence_path, session_input_path, config, *, episode_id):
    """Offline consistency check. The owner must seal these files with the trial.

    This does not prove the source of a file or admit any record for training.
    Returns the reconstructed Session state, including the input file digest,
    for comparison with the retained episode.
    """
    from shared.contract import MODEL_SHA256, validate_actions, validate_metadata, validate_state
    c = front.config(config)
    path, source = Path(evidence_path), Path(session_input_path)
    proof = load_json(path)
    idx = proof["index"]
    require(type(idx) is int and idx >= 0 and path.name == f"{idx:04d}.json" and
            source.name == f"{idx:04d}-input.npz", "wrong input number")
    terminal = proof["terminal"]
    require(proof["schema"] == SCHEMA and proof["episode_id"] == episode_id and
            proof["synthetic"] is c["synthetic"] and proof["config_sha256"] == digest(c) and
            proof["eligible_for_rl"] is False and proof["target"] == TASK and
            proof["clock"] == ("fixture" if c["synthetic"] else "time.perf_counter") and
            type(terminal) is bool and proof["limits"] == _limits(), "wrong input provenance")
    ref = session._ref(source)
    raw = session._read(source, ref)
    decision, frozen = proof["time_s"], proof["sensor_cutoff_s"]
    deadline = proof["deadline_s"]
    frames = {k: raw[k] for k in visual.VIEWS}
    times = {k: float(raw[k + "_s"]) for k in visual.VIEWS}
    require(times == proof["frame_s"] and raw["feedback_s"] == proof["feedback_s"] and
            raw["seq"] == proof["seq"] and raw["time_s"] == decision and
            raw["timing_version"] == "" and raw["timing_score"] == -1 and
            set(proof["ids"]) == set(visual.VIEWS) and all(
                type(i) is int and i > 0 for i in proof["ids"].values()), "different frame or state")
    expires = _expiry(c, proof["limits"], times, proof["feedback_s"],
                      proof["not_before_s"], frozen, deadline)
    number(decision, "decision", frozen, expires)
    p = c["visual"]
    state = validate_state(raw["state56"])
    z = raw["aligned_z16"]
    pair = _depth(p["depth"], proof["stamp"], z, p["depth"], p["views"]["hand"], frozen,
                  terminal=terminal)
    require(all(np.array_equal(raw[k], v) for k,v in pair.items()) and
            raw["state56"].dtype == state.dtype and
            _fingerprint(dict(state56=state, aligned_z16=z, **frames)) == proof["raw_sha256"],
            "different sensor content")
    if terminal:
        require(decision == frozen and all(k not in proof for k in (
                    "request_ref", "response_ref", "request_id", "request_s", "response_s")) and
                not any(path.with_suffix(s).exists() for s in (".request.npz", ".response.npz")),
                "unexpected terminal inference")
        reference = np.empty((0,13), np.float32)
    else:
        name(proof["request_id"], "request id")
        issued = number(proof["request_s"], "request", frozen, decision)
        received = number(proof["response_s"], "response", issued, decision)
        timing = proof["client_timing"]
        require(received == timing["response_received_at_s"], "wrong response time")
        if not c["synthetic"]:
            require(c["versions"]["base"] == MODEL_SHA256 and timing["uploaded_image_shapes"] == {
                _image_key(k): [224,224,3] for k in visual.VIEWS}, "wrong model or image shape")
            validate_metadata(proof["model_metadata"], 135000)
        actual = session._read(path.with_suffix(".request.npz"), proof["request_ref"])
        require(_fingerprint(_request(state,frames)) == proof["request_sha256"] == _fingerprint(actual),
                "different VLA request")
        response = session._read(path.with_suffix(".response.npz"), proof["response_ref"])
        actions = validate_actions(response["actions"])
        require(_fingerprint(response) == _fingerprint(dict(actions=actions)), "different VLA response")
        reference = actions[:p["segment_length"]]
    require(_fingerprint(dict(reference=raw["reference"])) == proof["reference_sha256"] ==
            _fingerprint(dict(reference=reference)), "different short reference")
    result = session._decode(raw, ref, deadline, proof["options"], terminal, c)
    front.state(c, result, terminal=terminal)
    return result
