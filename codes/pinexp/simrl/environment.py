"""A finite, partially observed decision model, only for synthetic experiments."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from itertools import product


@dataclass(frozen=True)
class Scenario:
    key: str
    name: str
    accuracy: float
    slip: float
    cost: float
    same_action: bool = False
    seal_short: bool = False


# All constants are invented for the simulator. The sealed combination has
# identical mechanics to normal. Its only change is symbolic feedback quality.
SCENARIOS = (
    Scenario("normal", "普通检查", .88, .05, .04),
    Scenario("noisy", "弱证据", .62, .05, .04, seal_short=True),
    Scenario("slippery", "易滑脱", .88, .45, .04),
    Scenario("costly", "高代价", .88, .05, .28),
    Scenario("blind", "随机反馈", .50, .05, .04),
    Scenario("same", "重抓总占优", .88, .05, .04, same_action=True),
)
PRIORS = (.1, .3, .5, .7, .9)
LONG, SHORT = 6, 4
BUDGETS = LONG, SHORT
PROBE_TIME = 1
WAIT_ACCURACY = .57
FAST, SLOW = 2, 4
# [action][unheld=0, held=1]
SUCCESS = ((.04, .94), (.81, .23))
SAME_SUCCESS = ((.04, .20), (.81, .81))
FAST_PROBABILITY = (.90, .63)
ACTIONS = ("advance", "regrasp", "check", "wait")


def settings():
    return dict(profiles=[asdict(s) for s in SCENARIOS], priors=PRIORS, budgets=BUDGETS,
                actions=ACTIONS, probe_time=PROBE_TIME, wait_accuracy=WAIT_ACCURACY,
                fast=FAST, slow=SLOW, success=SUCCESS, same_success=SAME_SUCCESS,
                fast_probability=FAST_PROBABILITY)


def rng(seed, *keys):
    # Use deterministic substreams independent of run order or sample counts.
    key = json.dumps([seed, *keys], separators=(",", ":")).encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def cells(scenario, split):
    if split not in {"train", "dev", "test", "transfer"}:
        raise ValueError("unknown split")
    for prior, budget in product(PRIORS, BUDGETS):
        if (scenario.seal_short and budget == SHORT) == (split == "transfer"):
            yield prior, budget


@dataclass(frozen=True)
class Plan:
    """Feedback-independent action, or probe followed by an evidence lookup."""
    first: int
    branches: tuple[int, int] = ()

    def __post_init__(self):
        if self.first not in range(4) or len(self.branches) != (2 if self.first >= 2 else 0):
            raise ValueError("invalid plan shape")
        if any(a not in (0, 1) for a in self.branches):
            raise ValueError("invalid follow-up")


@dataclass(frozen=True)
class Draw:
    held: int
    post: int
    signal: int
    passive_signal: int
    fast: float
    win: float


def sample(s, prior, stream):
    held = int(stream.random() < prior)
    post = int(stream.random() >= s.slip and held)
    signal = post if stream.random() < s.accuracy else 1-post
    passive = held if stream.random() < WAIT_ACCURACY else 1-held
    return Draw(held, post, signal, passive, stream.random(), stream.random())


def success(s, action, state):
    table = SAME_SUCCESS if s.same_action else SUCCESS
    return table[action][state]


def terminal(s, draw, action, state):
    """Return uncensored outcome and time. Apply deadline at scoring."""
    elapsed = FAST if draw.fast < FAST_PROBABILITY[action] else SLOW
    return int(draw.win < success(s, action, state)), elapsed


def step(draw, first):
    if first == 2:
        return draw.post, draw.signal
    if first == 3:
        return draw.held, draw.passive_signal
    return draw.held, None


def evaluate(s, draw, plan, budget):
    state, signal = step(draw, plan.first)
    follow = signal is not None
    action = plan.branches[signal] if follow else plan.first
    win, elapsed = terminal(s, draw, action, state)
    elapsed += PROBE_TIME * follow
    return win * int(elapsed <= budget), min(elapsed, budget)


def truth(s, prior, plan, budget):
    """Exact success probability for diagnostics. Never called during fitting."""
    prob = 0.
    check, observe = plan.first == 2, plan.first >= 2
    post = prior * (1. - s.slip * check)
    accuracy = s.accuracy if check else WAIT_ACCURACY
    remain = budget - PROBE_TIME * observe
    for state, p in enumerate((1 - post, post)):
        for signal in (0, 1):
            weight = accuracy if state == signal else 1 - accuracy
            action = plan.branches[signal] if observe else plan.first
            fast = FAST_PROBABILITY[action]
            timely = fast * (FAST <= remain) + (1 - fast) * (SLOW <= remain)
            prob += p * weight * timely * success(s, action, state)
    return prob
