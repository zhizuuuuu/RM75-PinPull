"""One focal decision per experiment. Never send a robot command.

A transaction commits the start before exposing the assignment to the caller.
Witnesses cannot edit proposals, assignments, operator logs or the denominator.
"""
from .design import FAMILIES, CONDITIONS, deadline, keys, name, number, require
from .policy import decide, forecast, resolve

PROBES = ("check", "wait")
FAILURES = ("none", "reach", "target", "grasp", "slip", "detach", "hold",
            "drop", "timeout", "stop", "other", "unknown")


def _decision(book, trial_id, plan, arm, at_s):
    result = decide(plan, arm)
    book.append(trial_id, "decision", dict(at_s=at_s, plan=plan, selection=result))
    return {k: result[k] for k in ("decision_id", "arm", "action", "pre_branch", "gain")}


def start(book, request):
    c = book.config
    keys(request, ("batch", "target", "site", "episode_id", "experiment"),
         ("state", "setup_ref", "family", "condition", "belief", "age_s"))
    exp = request["experiment"]
    require(exp in c["experiments"], "Experiment not registered")
    episode = name(request["episode_id"], "episode_id")
    family = request.get("family", FAMILIES.get(exp))
    condition = request.get("condition", "natural")
    if exp == "E7":
        require((family == "full" and condition == "natural") or
                (family in ("forecast", "choice") and condition in CONDITIONS),
                "E7 requires a valid test family and condition")
    else:
        require(family == FAMILIES[exp] and condition == "natural", "Wrong family or condition")
    fields = {k: request[k] for k in ("batch", "target", "site", "experiment")}
    fields.update(family=family, condition=condition, state="", stratum="")
    budget = deadline(c, condition)
    plan = None
    if exp == "E2":
        require(request.get("state") in ("held", "unheld"), "Verified E2 state required")
        name(request.get("setup_ref"), "independent setup record")
        fields["state"] = request["state"]
    else:
        require(not {"state", "setup_ref"}.intersection(request), "No hidden state in policy inputs")
    if exp == "E7" and family != "full":
        next_block = next((b for b in book.progress()
                           if b["experiment"] == "E7" and b["batch"] == fields["batch"]
                           and b["family"] == family and b["started"] < b["planned"]), None)
        require(next_block and next_block["condition"] == condition,
                "Use the next registered E7 condition in progress for this batch and family")
    if family != "full" and exp != "E2":
        number(request.get("age_s"), "input age_s", 0, c["max_age_s"])
        allowed = [a for a in ("advance", "regrasp", "check", "wait") if a in c["validated_skills"]]
        plan = forecast(book.model, request.get("belief"), budget, condition, allowed=allowed)
        require(plan["gain"] is not None, "Insufficient support to forecast both A and C")
        if exp == "E4":
            require(plan["values"]["passive"] and plan["values"]["B"],
                    "Need a supported fixed branch and matched wait for E4")
        if exp == "E5":
            fields["stratum"] = "positive" if plan["gain"] > c["gain_threshold"] else "negative"
    else:
        require(not {"belief", "age_s"}.intersection(request), "No decision at this start")
    # No allocation is looked up until the arm-independent prediction is complete.
    s = book.allocate(episode, fields, dict(
        deadline_s=budget, setup_ref=request.get("setup_ref"), age_s=request.get("age_s"),
        forecast_id=plan["forecast_id"] if plan else None, gain=plan["gain"] if plan else None))
    out = {k: s[k] for k in ("trial_id", "blind_id", "arm", "deadline_s", "stratum")}
    out.update(synthetic=c["synthetic"], robot_commands_sent=0)
    if plan:
        out["decision"] = _decision(book, s["trial_id"], plan, s["arm"], 0)
    elif exp == "E2":
        out["assigned_action"] = s["arm"]
    else:
        out["controller"] = "external_full_task"
    return out


def contact(book, trial_id, request):
    """Optional focal high-level proposal after reaching in a full-task trial."""
    keys(request, ("belief", "at_s", "age_s"))
    rec = book.lookup(trial_id)
    s = rec["start"]
    require("finish" not in rec and s["family"] == "full" and
            s["arm"] in ("v2", "threshold") and book.model is not None,
            "No active policy-controlled full task")
    t = number(request["at_s"], "at_s", 0, s["deadline_s"])
    number(request["age_s"], "age_s", 0, book.config["max_age_s"])
    plan = forecast(book.model, request["belief"], s["deadline_s"] - t, s["condition"],
                    allowed=("advance", "regrasp", "check"))
    return _decision(book, trial_id, plan, s["arm"], t)


def feedback(book, trial_id, request):
    rec = book.lookup(trial_id)
    require("decision" in rec and "finish" not in rec, "No active decision")
    decision = rec["decision"]["selection"]
    require(decision["action"] in PROBES, "Direct arm cannot use a new check")
    # B must not take a perception token, even if the operator has one.
    keys(request, ("elapsed_s", "stopped"), () if decision["arm"] == "B" else ("evidence",))
    number(request["elapsed_s"], "elapsed_s", 1e-9)
    if "evidence" in request:
        require(type(request["evidence"]) is int and request["evidence"] in range(5),
                "Expected a visible evidence token from 0 to 4")
    result = resolve(decision, model=book.model, **request)
    book.append(trial_id, "feedback", dict(request=request, result=result))
    return result


def finish(book, trial_id, data):
    rec = book.lookup(trial_id)
    keys(data, ("duration", "trace_complete", "assisted", "stopped", "observed_action",
                "branch", "checked", "retries", "trace_ref", "first_failure"),
         ("inference_s", "visibility", "fixture_ref", "reset_s", "deviation_note"))
    for key in ("assisted", "trace_complete", "stopped", "checked"):
        require(type(data[key]) is bool, f"{key} must be boolean")
    require(type(data["retries"]) is int and data["retries"] >= 0, "Invalid retries")
    name(data["trace_ref"], "trace_ref")
    require(data["first_failure"] in FAILURES, "Unknown failure stage")
    actions = ("advance", "regrasp", "help", "none", "other")
    require(data["observed_action"] in actions + PROBES and data["branch"] in actions,
            "Invalid actual action or branch")
    require(data["observed_action"] != "check" or data["checked"], "Missing check flag")
    elapsed = rec.get("feedback", {}).get("request", {}).get("elapsed_s", 0)
    number(data["duration"], "duration", rec.get("decision", {}).get("at_s", 0) + elapsed)
    if "inference_s" in data:
        number(data["inference_s"], "inference_s", 0, data["duration"])
    if "reset_s" in data:
        number(data["reset_s"], "reset_s")
    if "visibility" in data:
        require(data["visibility"] in ("clear","partial","blocked","unknown"), "Invalid visibility")
    for field in ("fixture_ref", "deviation_note"):
        if field in data:
            name(data[field], field)
    # Keep actual deviations, never replace a trial by reassigning its arm.
    deviations = []
    action = data["observed_action"]
    if data["retries"] > book.config["retry_limit"]:
        deviations.append("retry_limit")
    if rec["start"]["experiment"] == "E2" and action != rec["start"]["arm"]:
        deviations.append("assigned_action")
    if rec["start"]["family"] == "full" and action in PROBES and "decision" not in rec:
        deviations.append("unlogged_probe")
    if "decision" in rec:
        choice = rec["decision"]["selection"]
        if choice["action"] != action:
            deviations.append("action")
        if action in PROBES:
            if "feedback" not in rec and not data["stopped"]:
                deviations.append("missing_feedback")
            elif "feedback" in rec:
                result = rec["feedback"]["result"]
                if result["branch"] != data["branch"]:
                    deviations.append("branch")
                if rec["feedback"]["request"]["stopped"] and not data["stopped"]:
                    deviations.append("stop_flag")
        elif data["branch"] != "none":
            deviations.append("unexpected_branch")
    book.append(trial_id, "finish", dict(data, deviations=deviations))
    return dict(trial_id=trial_id, deviations=deviations)


def witness(book, blind_id, data):
    rec = book.lookup(blind_id, blind=True)
    require("finish" in rec, "Record end of collection before independent review")
    keys(data, ("reviewer", "witness_ref", "verdict", "actual_target", "dropped", "wrong_target",
                "detached_held_since_s", "held_until_s", "note"),
         ("relation_before", "relation_after"))
    for label in ("relation_before", "relation_after"):
        value = data.get(label)
        require(value is None or (type(value) is int and value in range(4)),
                f"Expected a physical relation (0..3) or null for {label}")
    for key in ("reviewer", "witness_ref"):
        name(data[key], key)
    require(isinstance(data["note"], str), "Expected reviewer note")
    verdict = data["verdict"]
    require(verdict in ("held", "failed", "unknown"), "Invalid verdict")
    for flag in ("dropped", "wrong_target"):
        require(data[flag] is None or type(data[flag]) is bool, f"Invalid {flag}")
    target = data["actual_target"]
    if target is not None:
        name(target, "actual_target")
        require(data["wrong_target"] is (target != rec["start"]["target"]),
                "Physical target and wrong_target disagree")
    since, until = data["detached_held_since_s"], data["held_until_s"]
    if verdict == "held":
        require(target is not None and data["dropped"] is not None,
                "A held verdict needs target and drop verification")
        number(since, "detached_held_since_s", 0, rec["finish"]["duration"])
        number(until, "held_until_s", since, rec["finish"]["duration"])
    else:
        require(since is None and until is None, "No artificial hold times")
        name(data["note"], "reason for failure/unknown")
    book.append(rec["start"]["trial_id"], "witness", data)
    return dict(blind_id=blind_id, recorded=True)


def score(c, rec):
    """Strict intention-to-treat endpoint. Only genuinely unresolved starts widen bounds."""
    from decimal import Decimal
    s = rec["start"]
    f, w = rec.get("finish", {}), rec.get("witness", {})
    known_loss = (f.get("duration", c["hold_s"]) < c["hold_s"] or
                  f.get("first_failure") == "timeout" or f.get("assisted") or f.get("trace_complete") is False or
                  f.get("retries", 0) > c["retry_limit"] or w.get("wrong_target")
                  or w.get("dropped") or w.get("verdict") == "failed")
    achieved = None
    verified = False
    if w.get("verdict") == "held":
        # Compare decimal seconds exactly at the registered deadline.
        start = Decimal(str(w["detached_held_since_s"]))
        met = start + Decimal(str(c["hold_s"]))
        if met <= Decimal(str(w["held_until_s"])):
            achieved = float(met)
            verified = met <= Decimal(str(s["deadline_s"]))
    success = int(verified and not known_loss)
    unknown = int(not known_loss and w.get("verdict", "unknown") == "unknown")
    decision = rec.get("decision", {}).get("selection", {})
    changed = None
    if ("feedback" in rec and decision.get("action") == f.get("observed_action")
            and f.get("branch") in ("advance", "regrasp")):
        changed = f["branch"] != decision["pre_branch"]
    first = None if not f or unknown or f["first_failure"] == "unknown" else bool(
        success and f["retries"] == 0 and f["first_failure"] == "none")
    update = rec.get("feedback", {})
    row = dict(s, success=success, unknown=unknown, achieved_at_s=achieved,
               fixed_arm=c["fixed_arm"], first_success=first, changed=changed,
               forecast=decision.get("gain"), pre_branch=decision.get("pre_branch"),
               feedback_reason=update.get("result", {}).get("reason"),
               probe_elapsed_s=update.get("request", {}).get("elapsed_s"),
               visible_evidence=update.get("result", {}).get("evidence"),
               planned_action=decision.get("action"), deviations="|".join(f.get("deviations", [])),
               status="reviewed" if w else ("unreviewed" if f else "open"),
               synthetic=c["synthetic"])
    if s["family"] == "forecast" and s["experiment"] == "E7":
        row["stratum"] = "positive" if s["gain"] > c["gain_threshold"] else "negative"
    for key in ("duration", "trace_complete", "first_failure", "assisted", "stopped", "retries",
                "observed_action", "branch", "checked", "trace_ref", "inference_s",
                "visibility", "fixture_ref", "reset_s", "deviation_note"):
        row[key] = f.get(key)
    for key in ("dropped", "wrong_target", "actual_target", "verdict", "witness_ref",
                "detached_held_since_s", "held_until_s", "relation_before", "relation_after"):
        row[key] = w.get(key)
    return row
