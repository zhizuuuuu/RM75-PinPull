"""Read-only replay of the FIRST post-closure choice, never a dispatch or fit.

A frozen decision is distinct from later dispatch and adjudication. References
are identifiers in a local archive. A populated reference is not proof of its
contents. A clean audit still needs the separate experiment and fit checks.
"""
from __future__ import annotations

import argparse
import json
import math

from ..design import keys, load_json, name, names, number, require
from .rounds import SKILLS, recommend, verify

CHANNELS = ("hand", "left", "right", "joint", "gripper", "wrench")
SCHEMA = "first-closure-replay-v1"


def template():
    """Empty fields mean unobserved. They never imply no intervention or failure."""
    sample = dict(first_s=None, last_s=None, first_index=None, last_index=None,
                  ref=None, valid=None)
    return dict(
        schema=SCHEMA, episode_id=None, source=None, synthetic=None, batch=None,
        split=None, condition=None, closure_status=None, source_ref=None,
        collector=None, round=None,
        decision=dict(
            cutoff_s=None, closure_s=None, closure_ref=None, remaining_s=None,
            first_close_confirmed=None, controller_ready_ref=None,
            versions=dict(base=None, perception=None, skills=None, protocol=None),
            calibrated_by=None, belief=None, allowed=None,
            signals={c: sample.copy() for c in CHANNELS}),
        advice=None,
        execution=dict(selected=None, source=None, propensity=None, dispatched=None,
                       actual=None, dispatch_s=None, dispatch_ref=None, elapsed_s=None),
        review=dict(before=None, after=None, evidence=None, done=None, success=None,
                    complete=None, assisted=None, independent=None, witness_ref=None),
    )


def validate_decision(decision):
    """Reject unknown fields, including any outcome attached to a policy input."""
    shape = template()["decision"]
    keys(decision, shape)
    cutoff = number(decision["cutoff_s"], "cutoff_s")
    number(decision["closure_s"], "closure_s", high=cutoff)
    name(decision["closure_ref"], "closure_ref")
    require(decision["first_close_confirmed"] is True, "not a confirmed first closure")
    name(decision["controller_ready_ref"], "controller_ready_ref")
    number(decision["remaining_s"], "remaining_s")
    name(decision["calibrated_by"], "calibrated_by")
    belief = decision["belief"]
    require(isinstance(belief, list) and len(belief) == 4, "need four probabilities")
    total = math.fsum(number(x, "belief", high=1) for x in belief)
    require(abs(total - 1) <= 1e-7, "invalid belief")
    keys(decision["versions"], shape["versions"])
    for k, v in decision["versions"].items():
        name(v, k)
    names(decision["allowed"], "allowed", allow_empty=True)
    require(set(decision["allowed"]) <= set(SKILLS), "unknown skill")
    keys(decision["signals"], CHANNELS)
    for channel, signal in decision["signals"].items():
        keys(signal, shape["signals"][channel])
        name(signal["ref"], "signal ref")
        require(signal["valid"] is True, "invalid " + channel)
        start = number(signal["first_s"], "first_s", high=cutoff)
        number(signal["last_s"], "last_s", low=start, high=cutoff)
        i, j = signal["first_index"], signal["last_index"]
        require(type(i) is type(j) is int and 0 <= i <= j, "bad sample indices")
    require(decision["signals"]["gripper"]["last_s"] >= decision["closure_s"],
            "gripper feedback predates closure")


def replay(snapshot, decision, *, synthetic):
    """Accept only the sealed input. No labels, dispatch, fit or hardware I/O."""
    verify(snapshot)
    validate_decision(decision)
    cfg = snapshot["config"]
    require(synthetic is cfg["synthetic"], "synthetic source mismatch")
    require(decision["versions"] == cfg["versions"], "version mismatch")
    return recommend(snapshot, decision["belief"], decision["remaining_s"],
                     allowed=decision["allowed"])


def audit(row, *, duplicate=False):
    """Partial evidence audit only. Neither a trainer nor an eligibility grant."""
    shape = template()
    keys(row, shape)
    require(row["schema"] == SCHEMA, "unknown schema")
    name(row["episode_id"], "episode_id")
    name(row["source_ref"], "source_ref")
    execution, review = row["execution"], row["review"]
    keys(execution, shape["execution"])
    keys(review, shape["review"])
    reasons = []
    if duplicate:
        reasons.append("duplicate_episode")
    if row["source"] != "autonomous" or row["condition"] != "natural":
        reasons.append("outside_natural_autonomy")
    if row["split"] != "train" or not row["batch"]:
        reasons.append("no_train_batch")
    if not row["collector"] or type(row["round"]) is not int or row["round"] < 0:
        reasons.append("missing_collection_round")
    if row["closure_status"] != "first_close_confirmed":
        reasons.append("no_confirmed_decision_boundary")
    decision = row["decision"]
    if decision is None:
        reasons.append("no_frozen_input")
    else:
        validate_decision(decision)
        if any(decision["belief"][2:]):
            reasons.append("outside_constrained_support")
        if execution["dispatch_s"] is not None:
            if number(execution["dispatch_s"], "dispatch_s") <= decision["cutoff_s"]:
                reasons.append("not_before_dispatch")
        if execution["selected"] not in decision["allowed"]:
            reasons.append("selection_not_allowed")
    if not execution["source"] or execution["selected"] not in SKILLS:
        reasons.append("no_high_level_selection")
    if (execution["dispatched"] is not True or not execution["dispatch_ref"]
            or execution["dispatch_s"] is None or execution["actual"] not in SKILLS):
        reasons.append("no_verified_dispatch")
    elif execution["actual"] != execution["selected"]:
        reasons.append("selection_dispatch_mismatch")
    p = execution["propensity"]
    if type(p) not in (float, int) or not 0 < p <= 1:
        reasons.append("missing_propensity")
    elapsed = execution["elapsed_s"]
    if type(elapsed) not in (float, int) or not 0 < elapsed < float("inf"):
        reasons.append("no_skill_duration")
    elif decision and elapsed > decision["remaining_s"]:
        reasons.append("outside_time_budget")
    if review["assisted"] is not False:
        reasons.append("assisted" if review["assisted"] is True else "unknown_assistance")
    if review["independent"] is not True or not review["witness_ref"]:
        reasons.append("no_independent_witness")
    before = review["before"]
    after, evidence = review["after"], review["evidence"]
    terminal = (review["done"] is True and type(review["success"]) is bool
                and after is None and evidence is None)
    live = (review["done"] is False and execution["actual"] == "check"
            and type(after) is int and after in (0, 1) and type(evidence) is int
            and evidence in (0, 1, 4) and review["success"] is None)
    if (review["complete"] is not True or type(before) is not int
            or before not in (0, 1) or not (terminal or live)):
        reasons.append("missing_or_invalid_outcome")
    return reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, help="local frozen policy JSON")
    parser.add_argument("--input", required=True, help="JSON containing only synthetic and decision")
    args = parser.parse_args()
    sealed = load_json(args.input)
    keys(sealed, ("synthetic", "decision"))
    result = replay(load_json(args.snapshot), sealed["decision"], synthetic=sealed["synthetic"])
    print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
