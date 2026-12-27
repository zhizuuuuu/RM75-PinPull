"""Causal full-task policy adapter. Suggestions only; no device drivers.

The adapter exposes the fixed pi0.5 controller as a named option.  It does
not synthesize its actions. Only information available to the robot is used.
"""
import json
import math

from .design import keys, load_json, name, number, require
from .policy import decide, forecast, resolve, model_id

FULL_ARMS = {"frozen", "align", "retry", "threshold", "v2"}


def perception_packet(network, frames, at_s, max_age_s, max_skew_s):
    """Vision boundary. Reject a stale *view* even when another view is current."""
    from .vision import predict
    number(at_s, "at_s")
    number(max_age_s, "max_age_s")
    number(max_skew_s, "max_skew_s")
    require(len(frames) == network.length, "Wrong history length")
    last = {}
    for frame in frames:
        stamp = number(frame["observed_at_s"], "frame time", 0, at_s)
        times = frame["view_at_s"]
        for cam in network.cameras:
            t = number(times[cam], cam, 0, stamp)
            require(cam not in last or last[cam] < t, "Repeated or reversed view")
            last[cam] = t
        require(max(last.values()) - min(last.values()) <= max_skew_s, "Unsynchronized views")
    age = at_s - min(last.values())
    require(age <= max_age_s, "Stale camera view")
    return dict(belief=predict(network, frames, at_s=at_s)["belief"], age_s=age)


def select_full(config, model, arm, target, observation):
    """One snapshot at a real decision boundary, never an outcome or a witness label."""
    require(arm in FULL_ARMS, "Not a full-task arm")
    require(target in config["targets"], "Unknown target")
    keys(observation, ("at_s", "age_s", "quality", "belief", "visible_target",
                       "phase", "failure", "retries", "continuous_s", "attempted",
                       "protected_stop"))
    o = observation
    when = number(o["at_s"], "at_s")
    age = number(o["age_s"], "age_s")
    quality = number(o["quality"], "quality", 0, 1)
    hold = number(o["continuous_s"], "continuous_s", 0, when)
    remaining = config["deadline_s"] - when
    for k in ("attempted", "protected_stop"):
        require(type(o[k]) is bool, k)
    require(o["phase"] in ("approach", "contact", "extract", "hold"), "Invalid phase")
    require(o["failure"] in ("none", "misaligned", "empty", "slip", "stall", "drop"),
            "Invalid online failure signal")
    require(type(o["retries"]) is int and o["retries"] >= 0, "Invalid retries")
    belief = o["belief"]
    require(isinstance(belief, list) and len(belief) == 4 and
            abs(math.fsum(number(p, "probability", 0, 1) for p in belief)-1) < 1e-7,
            "Need four normalized probabilities")
    if o["visible_target"] is not None:
        name(o["visible_target"], "visible_target")
    skills = config["validated_skills"]

    def advice(action, reason, **extra):
        if action not in ("help", "reacquire", "success_candidate") and action not in skills:
            action, reason = "help", "unavailable_skill"
        return dict(action=action, reason=reason, at_s=when, arm=arm, target=target,
                    remaining_s=max(0, remaining), robot_commands_sent=0, **extra)

    if o["protected_stop"] or remaining <= 0:
        return advice("help", "protected_stop" if o["protected_stop"] else "deadline")
    if age > config["max_age_s"]:
        return advice("reacquire", "stale_observation")
    if o["visible_target"] is not None and o["visible_target"] != target:
        return advice("help", "wrong_target")
    if o["failure"] == "drop":
        return advice("help", "drop")
    if o["visible_target"] is None or quality < config["min_quality"]:
        return advice("reacquire", "insufficient_evidence")
    if o["phase"] == "hold":
        if (o["attempted"] and o["failure"] == "none" and
                belief[2] >= config["success_probability"]):
            return advice("success_candidate" if hold >= config["hold_s"] else "reacquire",
                          "online_only" if hold >= config["hold_s"] else "continue_observing")
        if o["failure"] == "none":
            return advice("reacquire", "hold_unverified")
    budget = o["retries"] < config["retry_limit"]
    problem = o["failure"] != "none"
    if problem and not budget:
        return advice("help", "retry_limit")
    if arm == "frozen":
        return advice("pi05", "frozen_controller")
    if o["failure"] == "misaligned":
        return advice("realign", "alignment_trigger")
    if arm == "align" or o["phase"] == "approach":
        return advice("pi05", "frozen_controller")
    if arm == "retry":
        return advice("regrasp" if problem else "pi05", "failure_trigger")
    require(model is not None, "Model required to select a contact action")
    allowed = [a for a in ("advance", "regrasp", "check") if a in skills and
               (budget or a != "regrasp")]
    plan = forecast(model, belief, remaining, "natural", allowed=allowed)
    selection = decide(plan, arm)
    return advice(selection["action"], "contact_policy", selection=selection)


def replay(config, model, arm, target, stream):
    """Replay one observed path. Never infer missing counterfactual feedback."""
    events = []
    pending = None
    previous = -1
    terminal = False
    for packet in stream:
        require(not terminal, "Input after stop or success declaration")
        t = number(packet["at_s"], "at_s")
        require(t > previous, "Observation times must increase")
        if pending:
            keys(packet, ("at_s", "stopped"), ("evidence",))
            result = resolve(pending, evidence=packet.get("evidence"), elapsed_s=t-previous,
                             stopped=packet["stopped"], model=model)
            item = dict(action=result["branch"], at_s=t, reason=result["reason"], update=result)
            pending = None
        else:
            item = select_full(config, model, arm, target, packet)
            if item["action"] == "check":
                pending = item["selection"]
        events.append(item)
        terminal = item["action"] in ("success_candidate", "help")
        previous = t
    require(events, "Empty input stream")
    return dict(arm=arm, target=target, decisions=events,
                model_id=model_id(model) if model else None, pending_feedback=pending is not None,
                robot_commands_sent=0, observed_success=None)


def _run(args):
    from .ledger import study
    with study(args.study) as book:
        s = book.lookup(args.trial)["start"]
        require(s["family"] == "full", "Use feedback for contact-only trials")
        packets = load_json(args.packets)
        require(isinstance(packets, list), "Expected a JSON array")
        out = replay(book.config, book.model, s["arm"], s["target"], packets)
        out.update(trial_id=args.trial, synthetic=book.config["synthetic"])
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


def add_commands(subparsers):
    p = subparsers.add_parser("shadow", help="完整任务观测序列的离线决策，不下发动作")
    p.add_argument("--study", required=True)
    p.add_argument("--trial", required=True)
    p.add_argument("--packets", required=True)
    p.set_defaults(func=_run)
