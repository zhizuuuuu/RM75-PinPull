"""First-close transaction for the separate candidate. No SDK, threads or device startup.

The skill owner supplies a latched interlock and one-shot, non-retrying submit
under its own dispatch lock. It must enforce request expiry, equipment limits
and protection throughout execution. A journal is evidence, not an interlock.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import os
import secrets
import time

from ..design import canonical, digest, keys, name, names, number, require
from ..mbrl import replay, rounds
from . import belief, closure

SCHEMA = "pinexp-closure-transaction-1"
# Never inherit approvals from SFT or from an arbitrary run JSON.
FIELD_RELEASES = frozenset()


def _guard(g, at, age, action=None):
    keys(g, ("ready", "pending", "protected", "assisted", "allowed", "at_s", "ref"))
    name(g["ref"], "controller feedback")
    number(g["at_s"], "guard time", low=max(0, at-age), high=at)
    require(g["ready"] is True and g["pending"] is False, "not ready or pending command")
    require(g["protected"] is False and g["assisted"] is False, "protection or takeover")
    names(g["allowed"], "allowed", allow_empty=True)
    require(set(g["allowed"]) <= set(rounds.SKILLS), "unknown skill")
    if action is not None:
        require(action in g["allowed"], "skill no longer allowed")


def _decision(row):
    t = row["trace"]
    cfg, cal, opening = t["config"], t["calibration"], t["input"]
    rounds.validate_config(cfg)
    require(isinstance(cal, dict) and "max_age_s" in cal, "missing calibration")
    keys(opening, ("signals", "observation", "proof", "cutoff_s", "guard"))
    point = closure.verify_handoff(opening["proof"])
    require(opening["proof"].get("origin") == dict(episode_id=row["episode_id"],
                                                    synthetic=cfg["synthetic"]),
            "wrong handoff episode or source")
    cutoff = number(opening["cutoff_s"], "cutoff", low=point["ready_s"])
    age = number(t["max_age_s"], "maximum age", low=1e-6, high=cal["max_age_s"])
    require(point["ready_s"] >= cutoff-age, "stale handoff")
    require(opening["proof"]["gate"]["visual_s"] >= cutoff-age, "stale visual confirmation")
    g = opening["guard"]
    _guard(g, cutoff, age)
    require(g["at_s"] >= point["ready_s"], "guard predates handoff")
    require(row["synthetic"] is cfg["synthetic"], "source mismatch")
    split = row["split"]
    require(split in ("train", "eval") and row["batch"] in
            cfg["training_batches" if split == "train" else "held_out_batches"], "batch split")
    require(not set(cal["batches"]).intersection(cfg["training_batches"]+cfg["held_out_batches"]),
            "calibration and experiment batches overlap")
    release = t["release"]
    keys(release, ("synthetic", "versions", "calibrated_by", "accepted", "max_age_s", "closure"))
    require(release["versions"] == cfg["versions"] and release["synthetic"] is cfg["synthetic"]
            and release["calibrated_by"] == cal["version"] and release["max_age_s"] == age
            and release["closure"] == opening["proof"]["config"], "candidate version mismatch")
    if not cfg["synthetic"]:
        require(digest(release) in FIELD_RELEASES, "no accepted field release")
    accepted = release["accepted"]
    require(isinstance(accepted, dict) and set(accepted) <= set(rounds.SKILLS), "skill registry")
    for ref in accepted.values():
        name(ref, "acceptance record")
    allowed = [a for a in rounds.SKILLS if a in accepted and a in g["allowed"]]
    require(set(rounds.SKILLS[:2]) <= set(allowed), "unaccepted or unavailable direct skills")
    remaining = number(t["deadline_s"], "deadline") - cutoff
    number(remaining, "decision budget", low=cfg["min_action_s"], high=cfg["horizon_s"])
    if remaining < cfg["probe_s"] + cfg["min_action_s"] and "check" in allowed:
        allowed.remove("check")
    estimate = belief.resolve(opening["observation"], cal, synthetic=cfg["synthetic"],
                              perception=cfg["versions"]["perception"], episode_id=row["episode_id"],
                              batch=row["batch"], closure_s=point["closure_s"],
                              cutoff_s=cutoff, max_age_s=age)
    decision = dict(cutoff_s=cutoff, remaining_s=remaining, versions=cfg["versions"],
                    allowed=allowed, first_close_confirmed=True, signals=opening["signals"],
                    **estimate, **{k: point[k] for k in
                                   ("closure_s", "closure_ref", "controller_ready_ref")})
    replay.validate_decision(decision)
    for channel, signal in decision["signals"].items():
        require(signal["last_s"] >= cutoff-age, "stale " + channel)
    return decision


def _expires(row, i):
    t = row["trace"]
    if i:
        return min(t["deadline_s"], t["legs"][0]["result"]["end_s"] + t["max_age_s"])
    d = row["decision"]
    obs = t["input"]["observation"]
    earliest = min(t["input"]["proof"]["gate"]["visual_s"], obs["grip"]["at_s"], obs["constraint"]["at_s"],
                   *(s["last_s"] for s in d["signals"].values()))
    return min(t["deadline_s"], earliest + t["max_age_s"])


def _request(row, i, action):
    t = row["trace"]
    cfg = t["config"]
    budget = cfg["min_action_s"] + (cfg["probe_s"] if action == "check" else 0)
    return dict(request_id=f'{row["episode_id"]}/{i}', action=action,
                skill_version=t["config"]["versions"]["skills"],
                expires_s=min(_expires(row, i), t["deadline_s"]-budget), deadline_s=t["deadline_s"])


def _receipt(leg):
    r, req = leg["receipt"], leg["request"]
    keys(r, ("request_id", "actual", "dispatch_s", "ack_s", "dispatch_ref", "accepted"))
    require(r["request_id"] == req["request_id"] and r["accepted"] is True, "unverified dispatch")
    name(r["dispatch_ref"], "command receipt")
    number(r["dispatch_s"], "dispatch", low=leg["checked_s"], high=req["expires_s"])
    number(r["ack_s"], "ack", low=r["dispatch_s"], high=leg["received_s"])
    require(r["actual"] == req["action"], "selection_dispatch_mismatch")


def _result(leg):
    req, r, out = leg["request"], leg["receipt"], leg["result"]
    keys(out, ("request_id", "actual", "start_s", "end_s", "start_ref", "end_ref",
               "terminal", "evidence", "protected", "assisted"))
    require(out["request_id"] == req["request_id"] and out["actual"] == r["actual"],
            "feedback identity mismatch")
    start = number(out["start_s"], "actual start", low=r["dispatch_s"])
    end = number(out["end_s"], "actual end", low=max(start, r["ack_s"]),
                 high=min(leg["observed_s"], req["deadline_s"]))
    require(end > start, "no skill duration")
    require(name(out["start_ref"], "start feedback") != name(out["end_ref"], "end feedback"),
            "missing distinct endpoint")
    require(out["protected"] is False and out["assisted"] is False, "protection or takeover")
    if out["terminal"] is True:
        require(out["evidence"] is None, "terminal with live evidence")
    else:
        require(out["terminal"] is False and r["actual"] == "check"
                and type(out["evidence"]) is int and out["evidence"] in (0, 1, 4),
                "invalid check feedback")
    return end-start


def _execution(leg):
    r = leg["receipt"]
    return dict(selected=leg["request"]["action"], source=leg["source"],
                propensity=leg["propensity"], dispatched=r["accepted"],
                actual=r["actual"], dispatch_s=r["dispatch_s"],
                dispatch_ref=r["dispatch_ref"], elapsed_s=_result(leg))


def _follow(row):
    first = row["trace"]["legs"][0]
    out = first["result"]
    if out["terminal"] or first["request"]["action"] != "check" or not row["advice"]:
        return None
    return rounds.after_check(row["advice"], out["evidence"], _result(first),
                              allowed=row["decision"]["allowed"], terminal=False)


def _seal(row):
    return digest({k: v for k, v in row.items() if k not in ("trace", "review")} |
                  {"trace": {k: v for k, v in row["trace"].items() if k != "seal"}})


def validate_trace(row):
    """Rebuild the online decision and command chronology separately from review."""
    t = row["trace"]
    require(t["schema"] == SCHEMA and t["status"] == "completed", "incomplete transaction")
    require(t["seal"] == _seal(row), "online record changed")
    require(digest(_decision(row)) == digest(row["decision"]), "decision changed")
    d = row["decision"]
    legs = t["legs"]
    follow = _follow(row)
    require(follow != "help" and len(legs) == (2 if follow else 1), "unexpected continuation")
    previous = d["cutoff_s"]
    for i, leg in enumerate(legs):
        action = leg["request"]["action"]
        require(action in d["allowed"] and leg["request"] == _request(row, i, action),
                "unknown or changed command")
        if i:
            require(action == follow and leg["source"] == "after_check" and leg["propensity"] == 1,
                    "check branch mismatch")
        elif row["advice"] is None:
            j = t["draw"]
            require(row["split"] == "train" and type(j) is int and 0 <= j < len(d["allowed"])
                    and action == d["allowed"][j] and leg["source"] == "uniform"
                    and leg["propensity"] == 1/len(d["allowed"]), "wrong draw")
        else:
            require(action == row["advice"]["first"] and row["collector"] == row["advice"]["version"]
                    and leg["source"] == "planner" and leg["propensity"] == 1, "wrong advice")
        require(previous <= leg["selected_s"] <= leg["checked_s"] <= leg["received_s"]
                <= leg["observed_s"] and leg["checked_s"] > previous, "event order")
        _guard(leg["guard"], leg["checked_s"], t["max_age_s"], action)
        require(leg["guard"]["at_s"] >= previous, "old controller state")
        _receipt(leg)
        if "dispatch_guard" in leg or not row["synthetic"]:
            final_guard = leg["dispatch_guard"]
            _guard(final_guard, leg["receipt"]["dispatch_s"], t["max_age_s"], action)
            require(final_guard["at_s"] >= leg["guard"]["at_s"], "regressed dispatch guard")
        _result(leg)
        previous = leg["observed_s"]
    require(_execution(legs[0]) == row["execution"], "execution fields changed")
    review, out = row["review"], legs[0]["result"]
    if review["done"] is not None:
        require(review["done"] is out["terminal"] and review["evidence"] == out["evidence"],
                "review conflicts with execution")


def run(path, *, episode_id, batch, split, source_ref, config, release, calibration,
        deadline_s, port, snapshot=None, clock=time.perf_counter, draw=secrets.randbelow):
    """One attempt per exclusive journal. No restart after an ambiguous call.

    port.capture() freezes only causal inputs. port.guard() reads live interlocks.
    port.submit(request) returns the actual controller receipt. port.observe(receipt)
    returns measured boundaries, never retrospective labels. No hardware port is
    bundled. Journal writes belong on the caller thread, never a control tick.
    """
    cfg = deepcopy(config)
    row = replay.template()
    row.update(episode_id=name(episode_id, "episode"), batch=name(batch, "batch"),
               split=split, source="autonomous", synthetic=cfg["synthetic"],
               condition="natural", source_ref=name(source_ref, "archive"),
               collector=rounds.START if snapshot is None else snapshot["version"],
               round=0 if snapshot is None else snapshot["round"]+1)
    t = row["trace"] = dict(schema=SCHEMA, config=cfg, release=deepcopy(release),
                            calibration=deepcopy(calibration), deadline_s=deadline_s,
                            max_age_s=release["max_age_s"], status="pending", legs=[])
    with Path(path).open("x", encoding="utf-8") as f:
        def log(event, data):
            f.write(canonical(dict(event=event, at_s=clock(), payload=data))+"\n")
            f.flush()
            os.fsync(f.fileno())

        def dispatch(action, source, probability):
            i = len(t["legs"])
            req = _request(row, i, action)
            leg = dict(request=req, selected_s=clock(), source=source, propensity=probability)
            t["legs"].append(leg)
            if not i:
                row["execution"].update(selected=action, source=source, propensity=probability)
            log("intent", leg)
            leg["guard"] = deepcopy(port.guard())
            now = leg["checked_s"] = clock()
            previous = t["legs"][0]["observed_s"] if i else row["decision"]["cutoff_s"]
            _guard(leg["guard"], now, t["max_age_s"], action)
            require(previous <= leg["selected_s"] <= now and previous < now
                    and leg["guard"]["at_s"] >= previous, "controller or clock regressed")
            require(now <= req["expires_s"], "expired before dispatch")
            try:
                leg["receipt"] = receipt = deepcopy(port.submit(dict(req)))
            finally:
                if hasattr(port, "last_guard"):
                    leg["dispatch_guard"] = deepcopy(port.last_guard)
            leg["received_s"] = clock()
            log("receipt", receipt)
            if not i:
                row["execution"].update(dispatched=receipt.get("accepted"),
                                        **{k: receipt.get(k) for k in
                                           ("actual", "dispatch_ref", "dispatch_s")})
            _receipt(leg)
            leg["result"] = deepcopy(port.observe(dict(receipt)))
            leg["observed_s"] = clock()
            log("feedback", leg["result"])
            _result(leg)
            if hasattr(port, "check_latch"):
                port.check_latch()
            if not i:
                row["execution"] = _execution(leg)

        log("start", row)
        try:
            require(port.synthetic is cfg["synthetic"] and port.version == cfg["versions"]["skills"],
                    "wrong executor or source")
            if not cfg["synthetic"]:
                from .port import SkillPort
                require(type(port) is SkillPort and port.release == t["release"]
                        and digest(t["release"]) in FIELD_RELEASES, "no accepted field release")
            if snapshot is None:
                require(split == "train", "no frozen planner for evaluation")
            else:
                rounds.verify(snapshot)
                require(snapshot.get("bridge_release") == digest(t["release"]),
                        "snapshot and candidate differ")
                require(cfg == snapshot["config"] and episode_id not in
                        snapshot["model"]["development_episodes"], "policy or episode mismatch")
            t["input"] = deepcopy(port.capture())
            log("capture", t["input"])
            require(t["input"]["cutoff_s"] <= clock(), "future cutoff")
            decision = row["decision"] = _decision(row)
            row["closure_status"] = "first_close_confirmed"
            log("frozen", decision)
            if snapshot is None:
                allowed = decision["allowed"]
                j = t["draw"] = draw(len(allowed))
                require(type(j) is int and 0 <= j < len(allowed), "bad uniform draw")
                dispatch(allowed[j], "uniform", 1/len(allowed))
            else:
                row["advice"] = advice = replay.replay(snapshot, decision, synthetic=cfg["synthetic"])
                log("advice", advice)
                require(advice["first"] in decision["allowed"], "abstain: "+advice["reason"])
                dispatch(advice["first"], "planner", 1.)
                follow = _follow(row)
                if follow:
                    require(follow in rounds.SKILLS[:2], "unsupported check feedback or duration")
                    dispatch(follow, "after_check", 1.)
            if hasattr(port, "finish"):
                port.finish()
            t["status"] = "completed"
            t["seal"] = _seal(row)
            validate_trace(row)
        except BaseException as exc:
            t.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            if hasattr(port, "abort"):
                try:
                    port.abort()
                except BaseException as stop_error:
                    t["abort_error"] = str(stop_error)
                    log("interrupted", row)
                    raise
            log("interrupted", row)
            raise
        log("completed", row)
    return row
