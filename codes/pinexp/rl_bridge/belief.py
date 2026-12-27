"""Offline calibration and input guard for the in-socket contact planner.

The grip score must come from a dedicated binary estimator. Socket status
must be established separately. The four-state output from fusion may be
logged as a diagnostic, never clipped, projected or used as a grip score.
References, independence, and the estimator's field acceptance require
external verification. Passing these checks does not establish any of them.
"""
from __future__ import annotations

import math

from ..design import digest, keys, name, names, number, require


SCHEMA = "pinexp-in-socket-calibration-1"


def _score(obs, *, synthetic, perception, closure_s, cutoff_s, max_age_s):
    keys(obs, ("episode_id", "synthetic", "perception", "constraint", "grip", "four_state"))
    name(obs["episode_id"], "episode_id")
    require(type(synthetic) is bool and obs["synthetic"] is synthetic, "wrong observation source")
    require(obs["perception"] == name(perception, "perception"), "wrong perception version")
    number(closure_s, "closure_s", high=number(cutoff_s, "cutoff_s"))
    require(number(max_age_s, "max_age_s") > 0, "need positive age limit")

    diagnostic = obs["four_state"]
    if diagnostic is not None:
        require(isinstance(diagnostic, list) and len(diagnostic) == 4, "invalid four_state")
        total = math.fsum(number(x, "four_state", high=1) for x in diagnostic)
        require(abs(total - 1) <= 1e-7, "invalid four_state total")
        require(not any(diagnostic[2:]), "outside_constrained_support")

    constraint, grip = obs["constraint"], obs["grip"]
    require(isinstance(constraint, dict), "unknown socket constraint")
    keys(constraint, ("confirmed", "independent", "ref", "at_s"))
    require(constraint["confirmed"] is True and constraint["independent"] is True,
            "socket constraint not independently confirmed")
    require(isinstance(grip, dict), "missing binary grip estimate")
    keys(grip, ("score", "ref", "at_s"))
    for channel, evidence in (("constraint", constraint), ("grip", grip)):
        name(evidence["ref"], channel + " reference")
        number(evidence["at_s"], channel + ".at_s",
               low=max(closure_s, cutoff_s - max_age_s), high=cutoff_s)
    require(grip["ref"] != constraint["ref"], "constraint and grip need distinct evidence")
    return number(grip["score"], "binary grip score", high=1)


def _bin(score, bins):
    return min(int(score * bins), bins - 1)


def fit_calibration(rows, *, synthetic, perception, model_batches,
                    max_age_s, bins, min_count, max_brier, max_gap):
    """Fit equal-width bins with add-one smoothing, then validate by batch.

    Each row contains one observation at first closure and a separate
    independently verified relation (0 or 1). Split values are 'calibration'
    and 'validation'. Declare all batches used to develop the frozen score
    and constraint estimators in model_batches. Thresholds should be fixed
    before reading validation outcomes. Failed checks remain in the report.
    """
    require(isinstance(rows, list) and rows, "no calibration rows")
    names(model_batches, "model_batches", allow_empty=True)
    require(type(bins) is int and 2 <= bins <= len(rows), "invalid bin count")
    require(type(min_count) is int and min_count >= 1, "invalid minimum support")
    number(max_brier, "max_brier", high=1)
    number(max_gap, "max_gap", high=1)
    groups = {"calibration": [[] for _ in range(bins)],
              "validation": [[] for _ in range(bins)]}
    episodes, witnesses = set(), set()
    batches = {b: "model" for b in model_batches}
    for row in rows:
        keys(row, ("observation", "closure_s", "cutoff_s", "batch", "split",
                   "independent", "witness_ref", "relation"))
        obs = row["observation"]
        score = _score(obs, synthetic=synthetic, perception=perception,
                       closure_s=row["closure_s"], cutoff_s=row["cutoff_s"], max_age_s=max_age_s)
        episode = obs["episode_id"]
        require(episode not in episodes, "duplicate calibration episode")
        episodes.add(episode)
        batch, split = name(row["batch"], "batch"), name(row["split"], "split")
        require(split in groups, "use dedicated calibration and validation data")
        require(batches.setdefault(batch, split) == split, "batch crosses calibration splits")
        witness = name(row["witness_ref"], "witness_ref")
        require(row["independent"] is True and witness not in witnesses
                and witness not in (obs["grip"]["ref"], obs["constraint"]["ref"]),
                "missing or reused independent witness")
        witnesses.add(witness)
        truth = row["relation"]
        require(type(truth) is int and truth in (0, 1), "unknown or released relation")
        groups[split][_bin(score, bins)].append(truth)

    failures = []
    for split, cells in groups.items():
        if {y for cell in cells for y in cell} != {0, 1}:
            failures.append(split + "_missing_class")
        if any(len(cell) < min_count for cell in cells):
            failures.append(split + "_low_support")

    table, losses, gaps = [], [], []
    for fit, validation in zip(groups["calibration"], groups["validation"]):
        p = (1 + sum(fit)) / (2 + len(fit)) if fit else None
        observed = sum(validation) / len(validation) if validation else None
        table.append(dict(n=len(fit), positives=sum(fit), probability=p,
                          validation_n=len(validation), validation_rate=observed))
        if p is not None and validation:
            losses.extend((y - p) ** 2 for y in validation)
            gaps.append(abs(observed - p))
    # No favorable metric from silently dropping an unsupported bin.
    brier = math.fsum(losses) / len(losses) if len(gaps) == bins else None
    gap = max(gaps) if len(gaps) == bins else None
    if brier is None or brier > max_brier:
        failures.append("validation_brier")
    if gap is None or gap > max_gap:
        failures.append("validation_gap")
    report = dict(schema=SCHEMA, perception=perception, synthetic=synthetic,
                  rows_sha256=digest(rows), batches=batches, episodes=sorted(episodes),
                  max_age_s=max_age_s, min_count=min_count, max_brier=max_brier,
                  max_gap=max_gap, brier=brier, gap=gap, table=table, failures=failures)
    return dict(report, version=digest(report))


def resolve(observation, calibration, *, synthetic, perception, episode_id, batch,
            closure_s, cutoff_s, max_age_s):
    """Return replay decision fields. ValueError means abstain and retain inputs.

    at_s is the time evidence became available, on the same receive clock as
    closure_s and cutoff_s. Pin the calibration version in the run manifest.
    """
    require(isinstance(calibration, dict) and calibration.get("schema") == SCHEMA,
            "missing or unknown calibration")
    keys(calibration, ("schema", "perception", "synthetic", "rows_sha256", "batches",
                       "episodes", "max_age_s", "min_count", "max_brier", "max_gap",
                       "brier", "gap", "table", "failures", "version"))
    require(digest({k: v for k, v in calibration.items() if k != "version"})
            == calibration["version"], "calibration checksum mismatch")
    require(calibration["synthetic"] is synthetic and calibration["perception"] == perception,
            "calibration source or perception mismatch")
    require(calibration["failures"] == [], "calibration failed validation")
    require(name(batch, "batch") not in calibration["batches"]
            and name(episode_id, "episode_id") not in calibration["episodes"],
            "development data reused for decision")
    score = _score(observation, synthetic=synthetic, perception=perception,
                   closure_s=closure_s, cutoff_s=cutoff_s,
                   max_age_s=min(number(max_age_s, "max_age_s"),
                                 number(calibration["max_age_s"], "calibration max_age_s")))
    require(observation["episode_id"] == episode_id, "wrong observation episode")
    table = calibration["table"]
    p = number(table[_bin(score, len(table))]["probability"], "calibrated probability", high=1)
    # This is the binary planner's embedding under independently confirmed
    # constraint. It has no numerical dependence on the four-state output.
    return dict(belief=[1 - p, p, 0., 0.], calibrated_by=calibration["version"])
