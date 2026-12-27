"""Synthetic closed loop. No VLA inference, hardware inputs or motor outputs."""
from __future__ import annotations

from dataclasses import replace
from statistics import fmean
from math import isfinite

from ..simrl import environment as env
from .rounds import SKILLS, START, fit_round, recommend
from .rules import fixed_rule

# No extra check penalty in the primary experiment. The former "costly"
# scenario would exactly duplicate normal. Preserve the sealed noisy/short cell.
PROFILES = tuple(replace(s, cost=0.) for s in env.SCENARIOS if s.key != "costly")
METHODS = ("rule", "frozen", "learned", "uniform")
TRACKS = ("learned", "uniform")


def configuration(seed, scenario, updates):
    prefix = f"s{seed}-{scenario.key}"
    return dict(synthetic=True, versions=dict(base="sim-only", skills="simrl-1",
                perception="sim-prior-and-binary-feedback", protocol="contact-v1-" + scenario.key),
                training_batches=[prefix + "-0"] + [
                    f"{prefix}-{track}-{k}" for k in range(1, updates + 1) for track in TRACKS],
                held_out_batches=[prefix + "-dev", prefix + "-test"],
                probe_s=env.PROBE_TIME, min_action_s=env.FAST, horizon_s=env.LONG, min_count=3)


def greedy(snapshot, grid):
    return {(p, t): recommend(snapshot, [1 - p, p, 0, 0], t, allowed=SKILLS)
            for p, t in grid}


def allocation(suggestion, epsilon, selector):
    """Mixture propensity for the first action, before any latent-state draw."""
    if suggestion not in (*SKILLS, "help"):
        raise ValueError("unknown suggestion")
    if suggestion == "help":
        epsilon = 1.
    if not 0 <= epsilon <= 1 or not 0 <= selector < 1:
        raise ValueError("invalid allocation probability")
    base = epsilon / len(SKILLS)
    edge = 0.
    for action in SKILLS:
        chance = base + (1. - epsilon if action == suggestion else 0.)
        edge += chance
        if chance > 0 and selector < edge:
            return action, chance
    raise ValueError("unknown action or invalid mixture")


def _data(s, seed, k, track, snapshot, plans, config, count, epsilon, write):
    """Exactly one fit row per reset. Follow-up is audited, never a second reset."""
    root = f"s{seed}-{s.key}"
    batch = f"{root}-{track}-{k}" if k else root + "-0"
    label = snapshot["version"] if snapshot else START
    explore = epsilon if k and track == "learned" else 1.
    rows = []
    for p, t in env.cells(s, "train"):
        # Common random numbers across the two simulated collection schemes.
        selectors = env.rng(seed, s.key, "allocation", k, p, t)
        worlds = env.rng(seed, s.key, "acquisition", k, p, t)
        plan = plans.get((p, t))
        suggestion = plan["first"] if plan and track == "learned" else "help"
        for _ in range(count):
            first, probability = allocation(suggestion, explore, selectors.random())
            draw = env.sample(s, p, worlds)
            after, signal = env.step(draw, SKILLS.index(first))
            follow = first
            if first == "check":
                # New feedback patterns during exploration use a fixed
                # continuation, without consulting hidden state or future rewards.
                fallback = "advance" if signal else "regrasp"
                follow = plan["branches"].get(str(signal), fallback) if plan else fallback
            win, dt = env.terminal(s, draw, SKILLS.index(follow), after)
            spent = dt + (env.PROBE_TIME if first == "check" else 0)
            sample = dict(split="train", condition="natural", synthetic=True,
                          batch=batch, episode_id=f"{batch}-{len(rows)}", round=k,
                          dispatched=True, independent=True, assisted=False, complete=True,
                          versions=config["versions"], before=draw.held, action=first,
                          collector=label, propensity=probability, done=first != "check")
            if first == "check":
                sample.update(elapsed_s=env.PROBE_TIME, after=after, evidence=signal)
            else:
                # Direct simulated outcomes are complete even at the 4 s budget.
                sample.update(elapsed_s=dt, success=bool(win))
            rows.append(sample)
            if write:
                write(dict(seed=seed, profile=s.key, track=track, fit=sample, prior=p, budget=t,
                           proposal=None if (not k or track == "uniform") else suggestion,
                           follow=follow if first == "check" else None,
                           duration_s=min(t, spent), timeout=spent > t, reward=int(win and spent <= t)))
    return rows


def _plan_key(plan):
    if plan["first"] == "check":
        return (plan["first"], plan["branches"]["0"], plan["branches"]["1"])
    return (plan["first"],)


def evaluate(s, seed, split, k, cell, plans, count):
    """Paired worlds for estimation only. Trials used to evaluate never enter training."""
    p, t = cell
    stream = env.rng(seed, s.key, "evaluation", split, k, p, t)
    worlds = [env.sample(s, p, stream) for _ in range(count)]
    cache = {}
    for method, plan in plans.items():
        key = _plan_key(plan)
        if key not in cache:
            if key[0] == "help":
                stats = dict(wins=0, elapsed=0, checks=0, abstentions=count)
            else:
                branch = env.Plan(SKILLS.index(key[0]), tuple(SKILLS.index(a) for a in key[1:]))
                win, dt = zip(*(env.evaluate(s, draw, branch, t) for draw in worlds))
                stats = dict(wins=sum(win), elapsed=sum(dt), checks=count * int(key[0] == "check"),
                             abstentions=0)
            cache[key] = stats
        initial = _plan_key(plans["frozen"])
        yield dict(seed=seed, profile=s.key, prior=p, budget=t, split=split, round=k, method=method,
                   n=count, first=key[0], if_zero=key[1] if len(key) > 1 else "",
                   if_one=key[2] if len(key) > 1 else "", changed_first=int(key[0] != initial[0]),
                   changed_plan=int(key != initial), **cache[key])


def summarize(rows):
    result = {}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        n = sum(r["n"] for r in group)
        wins = sum(r["wins"] for r in group)
        result[method] = dict(n=n, wins=wins, success=wins / n,
            check=sum(r["checks"] for r in group) / n,
            elapsed_s=sum(r["elapsed"] for r in group) / n,
            abstentions=sum(r["abstentions"] for r in group),
            changed_first=fmean(r["changed_first"] for r in group),
            changed_plan=fmean(r["changed_plan"] for r in group))
    return result


def replicate(seed, s, *, updates, count, epsilon, dev, test, write_data=None, write_model=None,
              examples=None):
    cfg = configuration(seed, s, updates)
    grid = list(env.cells(s, "train"))
    rules = {(p, t): fixed_rule([1 - p, p, 0., 0.], t, allowed=SKILLS,
                               probe_s=env.PROBE_TIME, min_action_s=env.FAST) for p, t in grid}
    initial = _data(s, seed, 0, "shared", None, {}, cfg, count, epsilon, write_data)
    frozen = fit_round(cfg, initial)
    if write_model:
        write_model(dict(seed=seed, profile=s.key, track="shared", snapshot=frozen))
    data = {key: list(initial) for key in TRACKS}
    members = {key: frozen for key in TRACKS}
    start_plans = greedy(frozen, grid)
    plans = dict(rule=rules, frozen=start_plans, learned=start_plans, uniform=start_plans)
    for k in range(updates + 1):
        if k:
            for track in TRACKS:
                prev = members[track]
                data[track].extend(_data(s, seed, k, track, prev, plans[track],
                                         cfg, count, epsilon, write_data))
                current = members[track] = fit_round(cfg, data[track], prev)
                if write_model:
                    write_model(dict(seed=seed, profile=s.key, track=track, snapshot=current))
                plans[track] = greedy(current, grid)
        for p, t in grid:
            choices = {m: d[p, t] for m, d in plans.items()}
            if examples is not None:
                x = choices["learned"]
                examples.append(dict(round=k, profile=s.key, p=p, budget=t,
                    direct=x["direct"], check=x["check"], first=x["first"],
                    branches=[x["branches"].get(e, "help") for e in ("0", "1")],
                    rule=choices["rule"]["first"]))
            yield from evaluate(s, seed, "dev", k, (p, t), choices, dev)
            if k == updates:
                yield from evaluate(s, seed, "test", k, (p, t), choices, test)


def experiment(*, seed=121601, repeats=12, updates=4, count=12, epsilon=.30,
               dev=120, test=400, write_data=None, write_model=None):
    if (any(type(i) is not int or i < 1 for i in (seed, repeats, updates, count, dev, test))
            or type(epsilon) not in (int, float) or not isfinite(epsilon) or not 0 < epsilon <= 1):
        raise ValueError("expected positive integers and 0 < epsilon <= 1")
    seeds = list(range(seed, seed + repeats))
    rows, examples = [], []
    resources = {key: dict(episodes=0, checks=0, actions=0, seconds=0.) for key in TRACKS}

    def record(item):
        # Both schemes reuse the exact same initialization. Count it once per
        # trajectory, but write it only once for each seed and profile.
        for arm in TRACKS if item["track"] == "shared" else (item["track"],):
            totals = resources[arm]
            checked = int(item["fit"]["action"] == "check")
            totals["episodes"] += 1
            totals["checks"] += checked
            totals["actions"] += 1 + checked
            totals["seconds"] += item["duration_s"]
        if write_data:
            write_data(item)
    for n in seeds:
        for scenario in PROFILES:
            rows.extend(replicate(n, scenario, updates=updates, count=count, epsilon=epsilon,
                                  dev=dev, test=test, write_data=record, write_model=write_model,
                                  examples=examples if n == seed else None))
    test_rows = [r for r in rows if r["split"] == "test"]
    n_round = count * sum(len(list(env.cells(s, "train"))) for s in PROFILES)
    curves = [dict(round=k, n_train=(k + 1) * n_round,
                   metrics=summarize([r for r in rows if r["split"] == "dev" and r["round"] == k]))
              for k in range(updates + 1)]
    profiles = [dict(key=s.key, name=s.name,
                     metrics=summarize([r for r in test_rows if r["profile"] == s.key]))
                for s in PROFILES]
    paired = []
    for n in seeds:
        metrics = summarize([r for r in test_rows if r["seed"] == n])
        paired.append(dict(seed=n, **{m: metrics[m]["success"] for m in METHODS}))
    without_same = summarize([r for r in test_rows if r["profile"] != "same"])
    return dict(synthetic=True, seeds=seeds, train_per_seed=(updates + 1) * n_round,
                test=summarize(test_rows), curves=curves, profiles=profiles,
                sensitivity_without_same=without_same, training_resources=resources,
                paired_test=paired, examples=examples), rows
