"""Fit two policies from an identical, randomized synthetic exploration log."""
from __future__ import annotations

import math
from collections import defaultdict

from .. import policy
from .environment import (ACTIONS, FAST, LONG, PROBE_TIME, Plan, cells, rng,
                          sample, step, terminal)


def best(q):
    return max(range(len(q)), key=q.__getitem__)


class QTable:
    """Off-policy tabular Q-learning. Keys contain observable history only."""
    def __init__(self):
        self.values = defaultdict(lambda: [0., 0., 0.])
        self.n = defaultdict(lambda: [0, 0, 0])

    def update(self, key, action, target):
        self.n[key][action] += 1
        rate = self.n[key][action] ** -.8
        row = self.values[key]
        row[action] += rate * (target - row[action])

    def observe(self, key, first, signal, follow, timed_win, cost):
        if first < 2:
            self.update(key, first, timed_win)
        elif first == 2:
            child = (*key, signal)
            # One-step TD bootstrap, gamma=1, reward of the first step is -cost.
            self.update(key, first, max(self.values[child][:2]) - cost)
            self.update(child, follow, timed_win)
        # Wait is reserved for a separate passive comparator for all methods.

    def choose(self, key):
        # Explicit, untuned transfer rule. Never create a held-out table entry.
        if key not in self.values:
            key = key[0], LONG
        if key not in self.values:
            raise ValueError("missing training state")
        action = best(self.values[key])
        if action < 2:
            return Plan(action)
        branches = tuple(best(self.values.get((*key, e), (0., 0.))[:2]) for e in (0, 1))
        return Plan(action, branches)

    def export(self):
        return [dict(key=list(k), values=v[:2 if len(k) == 3 else 3],
                     visits=self.n[k][:2 if len(k) == 3 else 3])
                for k, v in sorted(self.values.items())]


def train(s, seed, per_arm, writer=None):
    """A replicate uses one independent world per trial and random branch."""
    stream = rng(seed, s.key, "train")
    q = QTable()
    snapshots, records = [], []
    checkpoints = {max(1, int(per_arm * f)) for f in (.05, .20, .50, 1.)}
    grid = list(cells(s, "train"))
    batch = f"sim-{seed}-{s.key}"
    for _round in range(1, per_arm + 1):
        allocation = [(p, b, a) for p, b in grid for a in range(len(ACTIONS))]
        stream.shuffle(allocation)
        for prior, budget, first in allocation:
            follow = stream.randrange(2) if first >= 2 else first
            draw = sample(s, prior, stream)
            state, signal = step(draw, first)
            win, elapsed = terminal(s, draw, follow, state)
            timed = win * int(elapsed + PROBE_TIME * (first >= 2) <= budget)
            q.observe((prior, budget), first, signal, follow, timed, s.cost)
            eid = f"{batch}-{len(records)}"
            if writer is not None:
                writer.writerow((1, seed, s.key, eid, prior, budget, draw.held, first,
                                 state, signal, follow, elapsed, win, timed))
            # The empirical model uses only the first, executed action per
            # episode. The simulator supplies state labels, not future video.
            row = dict(split="train", synthetic=True, dispatched=True, independent=True,
                       condition="natural", episode_id=eid, batch=batch, before=draw.held,
                       action=ACTIONS[first], done=first < 2)
            if first < 2:
                row.update(success=bool(win), elapsed_s=elapsed)
            else:
                row.update(after=state, evidence=signal, elapsed_s=PROBE_TIME)
            records.append(row)
        if _round in checkpoints:
            snapshots.append((len(records), {k: q.choose(k) for k in grid}))
    m = policy.fit_model(records, probe_s=PROBE_TIME, min_action_s=FAST,
                         min_count=1, threshold=.7, check_cost=s.cost)
    return m, q, snapshots


def information(probe):
    """Mutual information in bits about the post-check relation, given survival."""
    branches = list(probe["branches"].values())
    mass = [r["probability"] / probe["live_probability"] for r in branches]
    means = [sum(w * v for w, v in zip(mass, col))
             for col in zip(*(r["posterior"] for r in branches))]
    return sum(w * p * math.log2(p / avg)
               for w, row in zip(mass, branches)
               for p, avg in zip(row["posterior"], means) if p)


def candidates(model, q, key):
    prior, budget = key
    forecast = policy.forecast(model, [1 - prior, prior, 0., 0.], budget)
    plans = dict(advance=Plan(0), reactive=Plan(int(prior < .5)), q=q.choose(key))
    for arm in ("A", "B", "C", "passive", "score", "D"):
        decision = policy.decide(forecast, arm)
        first = ACTIONS.index(decision["action"])
        branches = ()
        if first >= 2:
            branches = tuple(ACTIONS.index(policy.resolve(
                decision, None if arm == "B" else e, PROBE_TIME)["branch"]) for e in (0, 1))
        plans[arm] = Plan(first, branches)
    return dict(plans=plans, mi=information(forecast["probes"]["check"]),
                gain=forecast["gain"], utility_gain=forecast["utility_gain"])
