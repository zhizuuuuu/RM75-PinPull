"""Offline fit from a new round of reviewed bridge records, with an exclusion ledger.

Pass the entire previous successful report to update, never a list of old rows.
Only report["snapshot"] is a planner snapshot. A round with no eligible records
produces an audit and no new policy. Evidence quality and independence still
require review under the registered protocol.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

from ..design import digest, load_json, name, require
from ..mbrl import replay, rounds

SCHEMA = "pinexp-bridge-fit-1"


def _validate_trace(record, config):
    from .runtime import validate_trace
    validate_trace(record)
    require(record["trace"]["config"] == config, "experiment_config_changed")


def _fit_row(config, record, parent):
    """Called only after replay.audit. Use executed first skill and reviewed outcome."""
    _validate_trace(record, config)
    decision, run, review = (record[k] for k in ("decision", "execution", "review"))
    name(run["dispatch_ref"], "dispatch_ref")
    name(review["witness_ref"], "witness_ref")
    require(decision["versions"] == config["versions"], "version_mismatch")
    require(decision["remaining_s"] <= config["horizon_s"], "outside_horizon")
    if parent is None:
        require(record["round"] == 0 and record["collector"] == rounds.START,
                "wrong_initial_collector")
        require(record["advice"] is None and run["source"] == "uniform"
                and run["propensity"] == 1 / len(decision["allowed"]), "invalid_uniform_draw")
    else:
        require(record["round"] == parent["round"] + 1 and record["collector"] == parent["version"],
                "wrong_round_or_collector")
        advice = replay.replay(parent, decision, synthetic=record["synthetic"])
        require(digest(record["advice"]) == digest(advice), "advice_replay_mismatch")
        require(run["source"] == "planner" and run["propensity"] == 1
                and run["actual"] == advice["first"], "planner_action_mismatch")

    elapsed = run["elapsed_s"]
    if run["actual"] == "check":
        slot = config["probe_s"]
        require(elapsed <= slot if review["done"] else elapsed == slot, "invalid_check_duration")
    elif review["success"]:
        require(elapsed >= config["min_action_s"], "success_before_min_action")

    row = {k: record[k] for k in ("episode_id", "batch", "split", "synthetic", "condition",
                                   "round", "collector")}
    row.update(action=run["actual"], elapsed_s=elapsed, propensity=run["propensity"],
               dispatched=run["dispatched"], versions=decision["versions"].copy())
    labels = ("success",) if review["done"] else ("after", "evidence")
    row.update({k: review[k] for k in ("before", "done", "independent", "complete",
                                       "assisted", *labels)})
    return row


def _previous(config, report):
    require(report.get("schema") == SCHEMA and report.get("version") ==
            digest({k: v for k, v in report.items() if k != "version"}), "report_checksum_mismatch")
    parent = report["snapshot"]
    require(parent is not None, "previous_report_has_no_fit")
    rounds.verify(parent)
    require(config == parent["config"], "experiment_config_changed")
    require(len(report["rows"]) == parent["n"] and digest(report["rows"]) == parent["prefix_sha256"],
            "training_history_changed")
    return parent, deepcopy(report["rows"]), set(report["episodes"]), set(report["batches"])


def _id(record, key):
    value = record.get(key) if isinstance(record, dict) else None
    return value if isinstance(value, str) else None


def update(config, records, *, previous=None):
    """Audit all starts in the submitted JSON array. Fit at most once per episode.

    A batch may contain several independent episodes within one round. A split
    conflict disqualifies the entire batch. A saved round reserves even its
    rejected starts, so later rounds cannot silently relabel or reuse them.
    """
    rounds.validate_config(config)
    require(isinstance(records, list), "expected a list of new starts")
    parent, rows, old_ids, old_batches = (None, [], set(), set())
    if previous is not None:
        parent, rows, old_ids, old_batches = _previous(config, previous)
    ids = Counter(_id(r, "episode_id") for r in records)
    batches = {_id(r, "batch") for r in records}
    nontrain = {_id(r, "batch") for r in records if _id(r, "split") != "train"}
    audit, candidates = [], []
    start = len(rows)
    for i, record in enumerate(records):
        episode, batch = _id(record, "episode_id"), _id(record, "batch")
        reasons = []
        entry = dict(index=i, episode_id=episode, batch=batch, source_ref=_id(record, "source_ref"),
                     reasons=reasons)
        audit.append(entry)
        try:
            entry["record_sha256"] = digest(record)
            require(isinstance(record, dict), "invalid_record")
            if record.get("synthetic") is not config["synthetic"]:
                reasons.append("source_mismatch")
            if batch not in config["training_batches"]:
                reasons.append("unregistered_or_held_out_batch")
            if batch in old_batches:
                reasons.append("reused_batch")
            if batch in nontrain:
                reasons.append("non_training_batch")
            original = {k: v for k, v in record.items() if k != "trace"}
            reasons.extend(replay.audit(original, duplicate=ids[episode] > 1 or episode in old_ids))
            if not isinstance(record.get("trace"), dict):
                reasons.append("missing_trace")
            if not reasons:
                row = _fit_row(config, record, parent)
                candidates.append((entry, row, record["decision"]["calibrated_by"],
                                   digest(record["trace"]["release"])))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            reasons.append(str(exc) or type(exc).__name__)

    # The four version strings in rounds.py do not include the calibration digest.
    # Do not let input order choose which of two incompatible calibrations wins.
    calibrations = {version for _, _, version, _ in candidates}
    calibration = previous["calibrated_by"] if previous else (
        next(iter(calibrations)) if len(calibrations) == 1 else None)
    releases = {v for _, _, _, v in candidates}
    release = parent["bridge_release"] if parent else (
        next(iter(releases)) if len(releases) == 1 else None)
    for entry, row, version, candidate in candidates:
        if version != calibration:
            entry["reasons"].append("calibration_changed")
        elif candidate != release:
            entry["reasons"].append("candidate_changed")
        else:
            rows.append(row)
    snapshot = rounds.fit_round(config, rows, previous=parent) if len(rows) > start else None
    if snapshot:
        # Bind the verified candidate (including calibration and acceptance
        # references) to the policy used in the next round or held-out run.
        snapshot.pop("version")
        snapshot["bridge_release"] = release
        snapshot["version"] = digest(snapshot)
        rounds.verify(snapshot)
    report = dict(schema=SCHEMA, config=deepcopy(config), parent_report=previous and previous["version"],
                  calibrated_by=calibration,
                  episodes=sorted(old_ids | (set(ids) - {None})),
                  batches=sorted(old_batches | (batches - {None})),
                  audit=audit, accepted=len(rows) - start, rows=rows, snapshot=snapshot)
    return {**report, "version": digest(report)}


def save(report, path):
    """Create a new report. Never append to or replace an earlier round."""
    data = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--records", required=True, help="JSON array of newly reviewed starts")
    parser.add_argument("--previous", help="complete previous fit report")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report = update(load_json(args.config), load_json(args.records),
                    previous=load_json(args.previous) if args.previous else None)
    save(report, args.out)
    snapshot = report["snapshot"]
    print(json.dumps(dict(synthetic=report["config"]["synthetic"], submitted=len(report["audit"]),
                          accepted=report["accepted"], policy=snapshot and snapshot["version"])))


if __name__ == "__main__":
    main()
