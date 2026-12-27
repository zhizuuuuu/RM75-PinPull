"""Split-specific simulation, threshold selection, paired evaluation and summaries."""
from __future__ import annotations

from collections import defaultdict
from statistics import fmean

from .environment import LONG, SCENARIOS, cells, evaluate, rng, sample, truth
from .learning import candidates, train

LABELS = {
    "advance": "固定继续", "reactive": "按持有概率重试", "A": "A 直接择优",
    "B": "B 检查前锁定", "C": "C 检查后重选", "passive": "等时等待",
    "fixed": "开发集优选 A / C", "threshold": "置信度阈值",
    "context": "分工况置信度阈值", "info": "信息增益阈值", "score": "开环评分", "q": "表格 Q 学习", "D": "D 条件计划",
}
GRID = {
    "fixed": ("A", "C"),
    "threshold": (.50, .55, .65, .75, .85, .95),
    "info": (-.01, 0., .01, .03, .06, .10, .15, .20, .25, .30, .40, .50, .70, 1.),
}
TRAIN_FIELDS = ("synthetic", "seed", "profile", "episode_id", "prior", "budget", "before",
                "first", "after_probe", "evidence", "final_action", "action_seconds",
                "uncensored_win", "timed_win")


def score_worlds(s, seed, phase, key, plans, count):
    """Evaluate all frozen plans on each common random draw. Pairing is by design."""
    prior, budget = key
    if key not in cells(s, phase) or phase == "train":
        raise ValueError("incorrect evaluation cell")
    stream = rng(seed, s.key, phase, *key)
    totals = dict.fromkeys(plans, 0)
    times = totals.copy()
    for _ in range(count):
        world = sample(s, prior, stream)
        for plan in totals:
            win, time = evaluate(s, world, plan, budget)
            totals[plan] += win
            times[plan] += time
    return {plan: dict(successes=wins, success=wins/count, elapsed=times[plan]/count,
                       utility=wins/count - s.cost * (plan.first == 2))
            for plan, wins in totals.items()}


def choose_arm(prior, mi, method, value):
    if method == "fixed":
        return value
    if method == "threshold":
        check = max(prior, 1-prior) < value
    elif method == "info":
        check = mi > value
    else:
        raise ValueError("unknown rule")
    return "C" if check else "A"


def tune(dev):
    # All three rules have a single global setting. Utility is primary.
    if not dev or any(row["split"] != "dev" for row in dev):
        raise ValueError("only development rows allowed")
    selected = {}
    for rule, grid in GRID.items():
        def score(v):
            arms = [choose_arm(r["prior"], r["mi"], rule, v) for r in dev]
            return fmean(r[a] for r, a in zip(dev, arms)), -arms.count("C")
        selected[rule] = max(grid, key=score)
    return selected


def replicate(seed, n_train, n_dev, n_test, writer=None):
    candidates_by_key, dev, models, learning = {}, [], {}, defaultdict(list)
    fitted = {}
    # Freeze models and tune thresholds before generating any test worlds.
    for s in SCENARIOS:
        model, q, history = train(s, seed, n_train, writer)
        models[s.key] = dict(q=q.export(), event=model)
        fitted[s.key] = (model, q)
        for key in cells(s, "dev"):
            estimates = candidates_by_key[s.key, key] = candidates(model, q, key)
            a, c = (estimates["plans"][arm] for arm in ("A", "C"))
            scores = score_worlds(s, seed, "dev", key, [a, c, *(h[key] for _, h in history)], n_dev)
            dev.append(dict(split="dev", profile=s.key, prior=key[0], budget=key[1],
                            mi=estimates["mi"], A=scores[a]["utility"], C=scores[c]["utility"]))
            for count, snapshot in history:
                learning[count // (4 * len(snapshot))].append(scores[snapshot[key]]["utility"])
    selected = tune(dev)
    local = {f"{profile}-{budget}": tune(group)["threshold"]
             for (profile, budget), group in group_by(dev, lambda r: (r["profile"], r["budget"])).items()}
    rows = []
    for split in ("test", "transfer"):
        for s in SCENARIOS:
            for key in cells(s, split):
                prior, budget = key
                if split == "transfer":
                    model, q = fitted[s.key]
                    estimates = candidates(model, q, key)
                else:
                    estimates = candidates_by_key[s.key, key]
                plans = estimates["plans"].copy()
                for method, value in selected.items():
                    plans[method] = plans[choose_arm(prior, estimates["mi"], method, value)]
                cutoff = local[f"{s.key}-{LONG if split == 'transfer' else budget}"]
                plans["context"] = plans[choose_arm(prior, estimates["mi"], "threshold", cutoff)]
                scores = score_worlds(s, seed, split, key, plans.values(), n_test)
                for method in LABELS:
                    plan = plans[method]
                    expected = truth(s, prior, plan, budget)
                    rows.append(dict(
                        synthetic=True, seed=seed, split=split, profile=s.key, prior=prior,
                        budget=budget, method=method, first=plan.first,
                        if_unheld=plan.branches[0] if plan.branches else None,
                        if_held=plan.branches[1] if plan.branches else None,
                        n=n_test, check=int(plan.first == 2), wait=int(plan.first == 3),
                        exact_success=expected, **scores[plan],
                        # Forecast is the same pre-commitment C-A contrast for all.
                        predicted_gain=estimates["gain"], predicted_utility_gain=estimates["utility_gain"],
                        information_bits=estimates["mi"]))
    return rows, dict(synthetic=True, seed=seed, selected=selected, local=local, development=dev, models=models,
                      learning=[dict(n_per_action=k, dev_utility=fmean(v)) for k, v in learning.items()])


def mean_metrics(rows):
    return dict(n=sum(r["n"] for r in rows), successes=sum(r["successes"] for r in rows),
                **{k: fmean(r[k] for r in rows) for k in
                   ("success", "utility", "check", "elapsed", "exact_success")})


def group_by(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    return groups


def summarize(rows):
    """Equal cells and sample sizes. Aggregate only within each split."""
    out = {}
    for split, items in group_by(rows, lambda r: r["split"]).items():
        by_method = group_by(items, lambda r: r["method"])
        overall = {k: mean_metrics(v) for k, v in by_method.items()}
        by_seed = group_by(items, lambda r: r["seed"])
        contrasts = {}
        for left, right in (("D", "A"), ("D", "threshold"), ("D", "q"), ("D", "context"), ("D", "fixed"),
                            ("D", "info"), ("D", "score"), ("C", "A"), ("C", "B"), ("C", "passive")):
            contrasts[left + "-" + right] = {}
            for metric in ("utility", "success"):
                diffs = [fmean(r[metric] for r in block if r["method"] == left)
                         - fmean(r[metric] for r in block if r["method"] == right)
                         for block in by_seed.values()]
                contrasts[left + "-" + right][metric] = dict(mean=fmean(diffs), lo=min(diffs), hi=max(diffs))
        by_cell = group_by(items, lambda r: (r["profile"], r["budget"], r["prior"]))
        surfaces = []
        for (profile, budget, prior), block in by_cell.items():
            arms = {k: mean_metrics(v) for k, v in group_by(block, lambda r: r["method"]).items()}
            surfaces.append(dict(profile=profile, budget=budget, prior=prior, arms=arms,
                                 predicted_gain=fmean(r["predicted_gain"] for r in block),
                                 predicted_utility_gain=fmean(r["predicted_utility_gain"] for r in block)))
        strata = {}
        for name, condition in (("positive", True), ("nonpositive", False)):
            eligible = [r for r in items if (r["predicted_gain"] > 0) == condition]
            a = [r for r in eligible if r["method"] == "A"]
            c = [r for r in eligible if r["method"] == "C"]
            if not a:
                strata[name] = None
                continue
            strata[name] = dict(n=sum(r["n"] for r in c),
                                predicted=fmean(r["predicted_gain"] for r in c),
                                observed=fmean(r["success"] for r in c) - fmean(r["success"] for r in a))
        delta = (strata["positive"]["observed"] - strata["nonpositive"]["observed"]
                 if all(strata.values()) else None)
        out[split] = dict(overall=overall, contrasts=contrasts, surface=surfaces,
                          strata=strata, stratum_difference=delta)
    return out
