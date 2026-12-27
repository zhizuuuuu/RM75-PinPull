"""Analysis of registered starts. Physical eligibility and witness scoring live upstream."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import fmean

# A guard against quoting intervals from a handful of resets. This is NOT a
# power criterion. Even above this guard the intervals are approximations.
MIN_BATCHES = 8
EVENTS = ("assisted", "dropped", "wrong_target", "checked", "changed",
          "first_success", "stopped")


def _group(rows, *keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return sorted(groups.items())


def _counts(rows):
    n = len(rows)
    yes = sum(r["success"] for r in rows)
    unknown = sum(r["unknown"] for r in rows)
    return {
        "starts": n, "successes": yes, "unknown": unknown,
        "batches": len({r["batch"] for r in rows}),
        "verified_in_budget_per_start": yes / n,
        "missing_bounds": [yes / n, (yes + unknown) / n],
    }


def _arm(rows):
    result = _counts(rows)
    result["first_failure"] = dict(sorted(Counter(
        r.get("first_failure") or "(unrecorded)" for r in rows).items()))
    result["status_counts"] = dict(sorted(Counter(
        r.get("status") or "(unrecorded)" for r in rows).items()))
    result["deviations"] = dict(sorted(Counter(
        tag for r in rows for tag in (r.get("deviations") or "").split("|") if tag
    ).items()))
    result["events"] = {}
    for field in EVENTS:
        recorded = [r[field] for r in rows if r.get(field) is not None]
        result["events"][field] = {
            "yes": sum(recorded), "observed": len(recorded),
            "rate_observed": fmean(recorded) if recorded else None,
        }
    observed = [(r["relation_before"], r["relation_after"]) for r in rows
                if r.get("relation_before") is not None and r.get("relation_after") is not None]
    result["physical_pairs"] = {
        "observed": len(observed),
        "counts": [[observed.count((i, j)) for j in range(4)] for i in range(4)],
        "initially_held": sum(i in (1, 2) for i, j in observed),
        "lost_grip": sum(i in (1, 2) and j in (0, 3) for i, j in observed),
    }
    for field in ("duration", "forecast", "probe_elapsed_s", "inference_s", "reset_s"):
        recorded = [r[field] for r in rows if r.get(field) is not None]
        result[field] = {"observed": len(recorded),
                         "mean": fmean(recorded) if recorded else None}
    return result


def _summary(rows):
    return {arm: _arm(part) for (arm,), part in _group(rows, "arm")}


def _quantile(ordered, p):
    point = (len(ordered) - 1) * p
    lo = math.floor(point)
    hi = math.ceil(point)
    return ordered[lo] + (point - lo) * (ordered[hi] - ordered[lo])


def _randomization_e3(rows):
    """Exact, two-sided sharp-null test conditional on the two positions in each block."""
    wins = losses = 0
    selected = [r for r in rows if r["arm"] in ("v2", "retry")]
    for _, block in _group(selected, "batch", "target", "site", "block"):
        if len(block) != 2 or {r["arm"] for r in block} != {"v2", "retry"}:
            return None
        x = {r["arm"]: r["success"] for r in block}
        wins += x["v2"] > x["retry"]
        losses += x["v2"] < x["retry"]
    n = wins + losses
    # Condition on the discordant pairs. Under the sharp null and independent
    # assignment within blocks, each discordant pair has a fair sign.
    term = tail = 1
    for j in range(1, min(wins, losses) + 1):
        term = term * (n + 1 - j) // j
        tail += term
    return {
        "v2_only": wins, "retry_only": losses,
        "two_sided_sharp_null_p": min(1.0, 2 * tail / (1 << n)),
    }


def _bootstrap(pairs, seed, draws):
    """Bootstrap whole batches within patterns of observed, matched strata.

    Each term has one table batch -> (signed success gap, paired start count).
    If a batch contributes to two terms it always has the same multiplicity.
    """
    batches = sorted(set().union(*(p.keys() for p in pairs)))
    pools = defaultdict(list)
    for batch in batches:
        pools[tuple(batch in p for p in pairs)].append(batch)
    rng = random.Random(seed)
    values = []
    for _ in range(draws):
        sample = [b for pool in pools.values() for b in rng.choices(pool, k=len(pool))]
        value = 0.0
        for table in pairs:
            gap = total = 0
            for b in sample:
                if b in table:
                    d, n = table[b]
                    gap += d
                    total += n
            value += gap / total
        values.append(value)
    values.sort()
    return [_quantile(values, .025), _quantile(values, .975)]


def _contrast(terms, seed, draws):
    """One difference or a signed sum of within-stratum differences."""
    # Preserve exact cancellation when two strata have identical effects
    # but different base rates, including at the endpoints of the bounds.
    raw = lower = upper = Fraction()
    pairs = []
    totals = []
    incomplete = 0
    no_arm = False
    for part, left, right in terms:
        a = [r for r in part if r["arm"] == left]
        b = [r for r in part if r["arm"] == right]
        totals.append({left: len(a), right: len(b)})
        if not a or not b:
            no_arm = True
        else:
            diff = (Fraction(sum(r["success"] for r in a), len(a))
                    - Fraction(sum(r["success"] for r in b), len(b)))
            raw += diff
            lower += diff - Fraction(sum(r["unknown"] for r in b), len(b))
            upper += diff + Fraction(sum(r["unknown"] for r in a), len(a))
        grouped = {}
        keys = ["batch", "target", "site", "block"]
        if part and part[0]["experiment"] == "E5":
            keys.append("stratum")
        for (batch, *_), rows in _group(a + b, *keys):
            n = sum(r["arm"] == left for r in rows)
            if n * 2 != len(rows):
                incomplete += 1
                continue
            gap = sum(r["success"] if r["arm"] == left else -r["success"] for r in rows)
            prev_gap, prev_n = grouped.get(batch, (0, 0))
            grouped[batch] = prev_gap + gap, prev_n + n
        pairs.append(grouped)

    result = {
        "arm_starts_per_term": totals, "unbalanced_blocks": incomplete,
        "matched_batches_per_term": [len(t) for t in pairs],
        "raw_difference": None if no_arm else float(raw),
        "missing_bounds": None if no_arm else [float(lower), float(upper)],
        "estimate": None, "ci95": None, "status": None,
    }
    if no_arm:
        result["status"] = "arm_or_stratum_absent"
    elif incomplete:
        result["status"] = "unbalanced_blocks"
    else:
        # Under exact block balance the pooled difference gives each pair
        # equal weight, including pairs with unverified outcomes.
        result["estimate"] = float(raw)
        if min(map(len, pairs)) < MIN_BATCHES:
            result["status"] = "few_batches"
        else:
            interval = _bootstrap(pairs, seed, draws)
            if interval[0] == interval[1]:
                result["status"] = "degenerate_bootstrap"
            else:
                result["ci95"] = interval
                result["status"] = "ok"
    return result


def _panel(experiment, family, rows, seed, draws):
    out = {"arms": _summary(rows), "contrasts": {}}
    out["by_target_site"] = [
        {"target": target, "site": site,
         "arms": {arm: _counts(part) for (arm,), part in _group(group, "arm")}}
        for (target, site), group in _group(rows, "target", "site")
    ]
    contrasts = out["contrasts"]

    def contrast(left, right):
        contrasts[f"{left}-{right}"] = _contrast([(rows, left, right)], seed, draws)

    if family == "full":
        out["primary"] = "v2-retry" if experiment == "E3" else None
        contrast("v2", "retry")
        primary = contrasts["v2-retry"]
        if experiment == "E3" and primary["status"] in ("ok", "degenerate_bootstrap"):
            primary["randomization_test"] = _randomization_e3(rows)
        for other in ("frozen", "threshold", "align"):
            if other in out["arms"]:
                contrast("v2", other)
    elif experiment == "E2" or family == "forecast":
        if experiment == "E2":
            field, levels, left, right = "state", ("held", "unheld"), "advance", "regrasp"
        else:
            field, levels, left, right = "stratum", ("positive", "negative"), "C", "A"
        if any(r[field] not in levels for r in rows):
            raise ValueError(f"{experiment} requires {field} in {levels}")
        if family == "forecast":
            available = [r["forecast"] for r in rows if r.get("forecast") is not None]
            out["forecast"] = {"observed": len(available),
                               "mean": fmean(available) if available else None}
            contrast("C", "A")
        out["strata"] = {}
        interaction = []
        for i, level in enumerate(levels):
            part = [r for r in rows if r[field] == level]
            out["strata"][level] = _summary(part)
            # E7 is randomized within conditions, not by forecast sign.
            # Within-sign breakdowns are descriptive, even if both exist.
            if experiment == "E7":
                continue
            contrasts[f"{level}:{left}-{right}"] = _contrast([(part, left, right)], seed, draws)
            interaction.append((part, left, right) if not i else (part, right, left))
        if interaction:
            contrasts["interaction"] = _contrast(interaction, seed, draws)
            out["interaction_order"] = list(levels)
    elif family == "choice":
        fixed = {r["fixed_arm"] for r in rows}
        if len(fixed) != 1 or not fixed <= {"A", "C"}:
            raise ValueError("inconsistent fixed_arm")
        out["fixed_comparison"] = "D-" + next(iter(fixed))
        for other in (next(iter(fixed)), "threshold", "score"):
            contrast("D", other)
    elif experiment == "E4":
        for other in ("B", "A", "passive"):
            contrast("C", other)
    else:
        raise ValueError(f"unrecognized experiment/family {experiment}/{family}")
    return out


def analyze(rows, *, seed=1215, draws=2000):
    """Summarize all scored starts without pooling phases or physical conditions."""
    if type(draws) is not int or draws < 1 or type(seed) is not int:
        raise ValueError("draws must be positive integer and seed an integer")
    rows = list(rows)
    seen = set()
    for r in rows:
        if r["trial_id"] in seen:
            raise ValueError(f"duplicate trial_id {r['trial_id']}")
        seen.add(r["trial_id"])
        if not r["batch"] or not r["block"]:
            raise ValueError("missing batch/block")
        if (r["success"] not in (0, 1) or r["unknown"] not in (0, 1)
                or r["success"] + r["unknown"] > 1):
            raise ValueError("success and unknown must be disjoint binary indicators")
        for field in EVENTS:
            if r.get(field) not in (None, 0, 1):
                raise ValueError(f"invalid binary event {field}")
        for field in ("duration", "forecast"):
            value = r.get(field)
            if value is not None and (not math.isfinite(value)
                                      or (value < 0 if field == "duration" else abs(value) > 1)):
                raise ValueError(f"invalid {field}")
    panels = {}
    for (exp, family, condition), part in _group(rows, "experiment", "family", "condition"):
        panels.setdefault(exp, {}).setdefault(family, {})[condition] = _panel(
            exp, family, part, seed, draws)
    return {
        "method": {
            "unit": "all_eligible_starts_as_assigned",
            "contrast": "left_minus_right_risk_difference",
            "ci95": "pointwise_percentile_cluster_bootstrap_by_batch_within_support_pattern",
            "minimum_batches_per_term": MIN_BATCHES,
            "seed": seed, "draws": draws,
            "missing_bounds": "raw_difference_with_only_truly_unknown_outcomes_varied",
            "small_draw_warning": draws < 1000,
        },
        "experiments": panels,
    }


def _power_scenario(np, rng, rates, weights, batches, per_cell, batch_sd, cell_sd,
                    missing, simulations, draws):
    """Matched-binomial batch simulation with nested whole-batch bootstrap."""
    rejected = correct = degenerate = 0
    direction = np.sign(rates @ weights)
    widths = []
    for offset in range(0, simulations, 32):
        n = min(32, simulations - offset)
        common = rng.choice([-batch_sd, batch_sd], size=(n, batches, 1))
        local = rng.choice([-cell_sd, cell_sd], size=(n, batches, len(rates)))
        probabilities = np.clip(rates + common + local, 0, 1) * (1 - missing)
        successes = rng.binomial(per_cell, probabilities)
        # All cells have equal denominators. A contrast's estimate equals
        # the mean of the within-batch risk differences (or interactions).
        effects = (successes @ weights) / per_cell
        # Draw independent bootstrap multiplicities for each experiment.
        # Chunk over draws to keep workspace small on large batch grids.
        resamples = np.empty((n, draws))
        step = max(1, 1_000_000 // (n * batches))
        for i in range(0, draws, step):
            size = min(draws - i, step)
            counts = rng.multinomial(batches, np.full(batches, 1 / batches), size=(n, size))
            resamples[:, i:i+size] = np.einsum("ijk,ik->ij", counts, effects) / batches
        low, high = np.quantile(resamples, [.025, .975], axis=1)
        valid = high > low
        degenerate += int((~valid).sum())
        rejected += int((valid & ((low > 0) | (high < 0))).sum())
        correct += int((valid & ((low > 0) if direction > 0 else (high < 0))).sum())
        widths.extend((high - low)[valid].tolist())
    rate = rejected / simulations
    return {
        "exclude_zero_rate": rate,
        "monte_carlo_se": math.sqrt(rate * (1 - rate) / simulations),
        "exclude_zero_expected_direction": correct / simulations if direction else None,
        "degenerate_fraction": degenerate / simulations,
        "median_ci_width_if_available": float(np.median(widths)) if widths else None,
    }


def power(experiment, rates, *, per_cell, batches, batch_sd=0.0, cell_sd=0.0,
          missing=0.0, simulations=500, draws=499, target=.9, seed=1215):
    """Scenario analysis only. Rates are supplied by the caller, never estimated on test data."""
    import numpy as np

    if experiment not in ("E3", "E5"):
        raise ValueError("experiment must be E3 or E5")
    if experiment == "E3":
        names, weights = ["retry", "v2"], [-1, 1]
    else:
        names, weights = ["positive:A", "positive:C", "negative:A", "negative:C"], [-1, 1, 1, -1]
    if len(rates) != len(names):
        raise ValueError("provide rates in this order: " + ", ".join(names))
    if not 0 <= missing < 1 or not 0 < target < 1:
        raise ValueError("missing must be in [0,1) and target in (0,1)")
    if (not 0 <= batch_sd <= .5 or not 0 <= cell_sd <= .5 or
            any(not (0 <= p <= 1 and p - batch_sd - cell_sd >= -1e-12
                     and p + batch_sd + cell_sd <= 1 + 1e-12) for p in rates)):
        raise ValueError("all rates plus or minus the two shift sizes must be in [0,1]")
    if (type(seed) is not int or seed < 0 or
            any(type(n) is not int or n < 1 for n in (per_cell, simulations, draws))):
        raise ValueError("positive integer counts and nonnegative seed required")
    if not batches or any(type(n) is not int or n < MIN_BATCHES for n in batches):
        raise ValueError(f"provide candidate batch counts >= {MIN_BATCHES}")
    p = np.asarray(rates, dtype=float)
    weights = np.asarray(weights)
    null = np.repeat(p.reshape(-1, 2).mean(axis=1), 2)
    delta = float((p @ weights) * (1 - missing))
    if abs(delta) < 1e-12:
        raise ValueError("specify a nonzero effect. A matched null is simulated separately")
    scenarios = []
    for b in sorted(set(batches)):
        def scenario(probabilities, stream):
            rng = np.random.default_rng([seed, b, stream])
            return _power_scenario(np, rng, probabilities, weights, b, per_cell,
                                   batch_sd, cell_sd, missing, simulations, draws)
        effect = scenario(p, 0)
        scenarios.append({
            "batches": b, "starts_in_contrast_only": b * per_cell * len(names),
            "under_effect": effect, "under_equal_arm_null": scenario(null, 1),
            "estimated_directional_power_at_target":
                effect["exclude_zero_expected_direction"] >= target,
        })
    return {
        "planning_only": True, "experiment": experiment,
        "rates_before_independent_missing": dict(zip(names, rates)),
        "expected_verified_difference": delta,
        "null_rates": dict(zip(names, null.tolist())),
        "target": target, "per_cell_per_batch": per_cell,
        "batch_sd": batch_sd, "cell_sd": cell_sd, "missing": missing,
        "simulations": simulations, "draws": draws, "seed": seed,
        "ci": "two_sided_unadjusted_percentile_cluster_bootstrap_95",
        "warning": "Inspect null exclusion and Monte Carlo uncertainty. No automatic sample-size recommendation.",
        "scenarios": scenarios,
    }


def _run_power(args):
    report = power(args.experiment, args.rates, per_cell=args.per_cell, batches=args.batches,
                   batch_sd=args.batch_sd, cell_sd=args.cell_sd, missing=args.missing,
                   simulations=args.simulations, draws=args.draws, target=args.target, seed=args.seed)
    print(json.dumps(report, allow_nan=False, ensure_ascii=False, indent=2))


def add_commands(subparsers):
    parser = subparsers.add_parser("power", help="按假定概率模拟 E3 或 E5 的独立批次数")
    parser.add_argument("--experiment", choices=["E3", "E5"], required=True)
    parser.add_argument("--rates", nargs="+", type=float, required=True,
                        help="核验缺失前的成功率，E3 依次为 retry、v2，E5 为正层 A、C 及负层 A、C")
    parser.add_argument("--per-cell", type=int, required=True, help="每批每组每层启动数")
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 16, 32, 64])
    parser.add_argument("--batch-sd", type=float, default=0, help="同批共同成功率偏移幅度")
    parser.add_argument("--cell-sd", type=float, default=0, help="批内每个格子的独立偏移幅度")
    parser.add_argument("--missing", type=float, default=0, help="独立缺失比例")
    parser.add_argument("--simulations", type=int, default=500)
    parser.add_argument("--draws", type=int, default=499)
    parser.add_argument("--target", type=float, default=.9)
    parser.add_argument("--seed", type=int, default=1215)
    parser.set_defaults(func=_run_power)
