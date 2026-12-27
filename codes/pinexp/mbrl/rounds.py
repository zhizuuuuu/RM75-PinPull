"""Fit observed transitions, then improve a finite-horizon conditional policy.

No devices, raw hardware logs or live updates. Input rows must have been
adjudicated independently. A round can append batches but cannot rewrite one.
"""
from __future__ import annotations

import math
from copy import deepcopy

from .. import policy
from ..design import digest, keys, name, names, number, require


SCHEMA = "pinexp-contact-round-1"
START = "initial-collection"
SKILLS = (*policy.ACTIONS, "check")


def validate_config(config):
    keys(config, ("synthetic", "versions", "probe_s", "min_action_s", "min_count",
                  "horizon_s", "training_batches", "held_out_batches"))
    require(type(config["synthetic"]) is bool, "synthetic must be explicit")
    keys(config["versions"], ("base", "perception", "skills", "protocol"))
    for key, version in config["versions"].items():
        name(version, key)
    for k in ("probe_s", "min_action_s", "horizon_s"):
        require(number(config[k], k) > 0, "durations must be positive")
    require(config["horizon_s"] >= config["probe_s"] + config["min_action_s"],
            "horizon cannot fit a check and one action")
    require(type(config["min_count"]) is int and config["min_count"] >= 1, "bad minimum count")
    train, other = config["training_batches"], config["held_out_batches"]
    names(train, "training_batches")
    names(other, "held_out_batches")
    require(set(train).isdisjoint(other), "a batch cannot be shared with evaluation")


def verify(snapshot):
    require(snapshot["schema"] == SCHEMA, "unknown round format")
    require(snapshot["version"] == digest({k: v for k, v in snapshot.items() if k != "version"}),
            "round checksum mismatch")
    validate_config(snapshot["config"])
    require(snapshot["model"]["synthetic"] is snapshot["config"]["synthetic"],
            "inconsistent source")


def _eligible(row, config):
    """These are fit records, not the all-started trial ledger."""
    keys(row, ("episode_id", "batch", "split", "synthetic", "condition", "action",
               "before", "done", "elapsed_s", "independent", "dispatched",
               "round", "collector", "propensity", "complete", "assisted", "versions"),
         ("after", "evidence", "success"))
    require(row["synthetic"] is config["synthetic"] and row["condition"] == "natural",
            "source or condition outside this experiment")
    require(row["batch"] in config["training_batches"] and row["split"] == "train",
            "unregistered or held-out batch")
    require(row["versions"] == config["versions"], "base, skill, perception or protocol changed")
    require(row["complete"] is True and row["assisted"] is False,
            "do not fit incomplete, censored or assisted records")
    require(number(row["propensity"], "propensity", high=1) > 0, "unknown allocation probability")
    require(type(row["round"]) is int and row["round"] >= 0, "invalid round")
    require(type(row["done"]) is bool, "explicit terminal status required")
    require(row["before"] in (0, 1) and row["action"] in SKILLS, "outside contact scope")
    require(number(row["elapsed_s"], "elapsed_s") <= config["horizon_s"], "outside fit horizon")
    if row["done"] is False:
        require(row["action"] == "check" and row.get("after") in (0, 1)
                and row.get("evidence") in (0, 1, 4), "unsupported live check outcome")
    else:
        require("after" not in row and "evidence" not in row, "terminal event with live fields")
        if row["action"] in policy.ACTIONS and row.get("success") is True:
            require(row["elapsed_s"] >= config["min_action_s"], "inconsistent success time")


def fit_round(config, rows, previous=None):
    """Cumulative maximum-likelihood update. Input is the ordered training prefix."""
    validate_config(config)
    require(isinstance(rows, list), "ordered list of verified records required")
    number_fit, start, parent = 0, 0, START
    if previous is not None:
        verify(previous)
        require(previous["config"] == config, "experiment config changed")
        number_fit, start, parent = previous["round"] + 1, previous["n"], previous["version"]
        require(digest(rows[:start]) == previous["prefix_sha256"], "changed training history")
    require(len(rows) > start, "empty new round")
    old = {r["batch"] for r in rows[:start]}
    for row in rows[start:]:
        _eligible(row, config)
        require(row["round"] == number_fit and row["collector"] == parent,
                "unexpected collection round or source version")
        require(row["batch"] not in old, "a reset batch cannot span rounds")
    # fit_model checks unique episodes, dispatch, independent labels, time
    # support and event types. The old 'threshold' arm is not used here.
    model = policy.fit_model(rows, probe_s=config["probe_s"], min_action_s=config["min_action_s"],
                             min_count=config["min_count"], threshold=.5, discount=1., check_cost=0.)
    snapshot = dict(schema=SCHEMA, config=deepcopy(config), round=number_fit, n=len(rows),
                    parent=parent, prefix_sha256=digest(rows), model=model)
    return {**snapshot, "version": digest(snapshot)}


def recommend(snapshot, belief, remaining_s, *, allowed):
    """Use information available before the action. Never accept a witness label.

    The notebook-sized controlled subtask requires known constraint and an
    independently calibrated two-state belief. Out-of-scope decisions abstain.
    """
    verify(snapshot)
    cfg, model = snapshot["config"], snapshot["model"]
    number(remaining_s, "remaining_s", high=cfg["horizon_s"])
    require(isinstance(allowed, (tuple, list, set, frozenset))
            and set(allowed) <= set(SKILLS), "unknown skill")
    require(isinstance(belief, (list, tuple)) and len(belief) == 4, "need four probabilities")
    total = math.fsum(number(x, "belief", high=1) for x in belief)
    require(abs(total - 1) <= 1e-7, "belief must sum to one")
    available = set(allowed)
    if belief[2] or belief[3]:
        return dict(first="help", reason="outside_constrained_support", branches={},
                    direct=None, check=None, version=snapshot["version"])
    if not set(policy.ACTIONS) <= available or remaining_s - cfg["probe_s"] < cfg["min_action_s"]:
        available.discard("check")
    plan = policy.forecast(model, belief, remaining_s, allowed=available)
    direct, check = plan["values"]["A"], plan["values"]["C"]
    probe = plan["probes"]["check"]
    branches = probe["branches"] if probe else {}
    # Zero observations of one feedback type do not establish impossibility.
    supported = all(str(i) in branches for i in (0, 1))
    if direct is None:
        first, reason = "help", "insufficient_time_or_support"
    elif check and supported and policy.decide(plan, "D")["action"] == "check":
        first, reason = "check", "positive_expected_gain"
    else:
        first = plan["direct"]
        reason = "direct_preferred" if check and supported else "check_unavailable_or_unsupported"
    return dict(first=first, reason=reason, version=snapshot["version"], probe_s=cfg["probe_s"],
                direct=direct and direct["probability"],
                check=check["probability"] if check and supported else None,
                scores={k: v["probability"] for k, v in plan["scores"].items()},
                branches={e: r["branch"] for e, r in branches.items()},
                branch_detail=branches, forecast_id=plan["forecast_id"])


def after_check(advice, evidence, elapsed_s, *, allowed, terminal):
    """Offline replay only. Stop on a terminal event, timing deviation or unseen signal."""
    require(advice["first"] == "check", "there was no check")
    require(type(terminal) is bool, "terminal status required")
    if terminal:
        return "stop"
    if number(elapsed_s, "elapsed_s") != advice["probe_s"]:
        return "help"
    if type(evidence) is not int or evidence not in (0, 1, 4):
        return "help"
    follow = advice["branches"].get(str(evidence))
    return follow if follow in policy.ACTIONS and follow in allowed else "help"
