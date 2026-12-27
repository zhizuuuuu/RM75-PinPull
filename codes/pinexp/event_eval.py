"""Held-out calibration for the frozen event tables and terminal time CDF.

Read-only. Each record is a decision from a different episode. A test outcome
is never used to construct a prediction, tune a table, or select an action.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from . import policy


class _Loss:
    """Proper scores. A zero-probability observation has infinite log loss."""

    def __init__(self):
        self.n = self.zeros = 0
        self.log_sum = self.brier_sum = 0.0
        self.confusion = defaultdict(Counter)

    def add(self, probabilities, truth):
        total = math.fsum(probabilities.values())
        if not math.isclose(total, 1.0, abs_tol=1e-10) or min(probabilities.values()) < 0:
            raise ValueError("invalid event distribution")
        # Deterministic tie-breaking follows the explicit order of outcome labels.
        predicted = max(probabilities, key=probabilities.get)
        self.confusion[truth][predicted] += 1
        p = min(1.0, probabilities[truth])
        self.n += 1
        if p == 0:
            self.zeros += 1
        else:
            self.log_sum -= math.log(p)
        if len(probabilities) == 2:
            self.brier_sum += (1 - p) ** 2
        else:
            self.brier_sum += math.fsum((q - int(k == truth)) ** 2
                                       for k, q in probabilities.items())
        return dict(truth=truth, predicted=predicted, truth_probability=p)

    def result(self):
        return {
            "n": self.n,
            "zero_probability": self.zeros,
            "nll": self.log_sum / self.n if self.n and not self.zeros else None,
            "nll_status": "no_labels" if not self.n else ("infinite" if self.zeros else "finite"),
            "brier": self.brier_sum / self.n if self.n else None,
            "confusion_actual_by_predicted": {k: dict(v) for k, v in self.confusion.items()},
        }


class _Report:
    def __init__(self):
        self.reasons = Counter()
        self.losses = {name: _Loss() for name in (
            "joint_event", "live_after", "live_evidence", "live_no_evidence", "in_budget")}
        self.counts = Counter(dict(rows=0, dispatched=0, independent=0, supported=0))
        self.unsupported = []

    def summary(self):
        dispatched = self.counts["dispatched"]
        scores = {k: v.result() for k, v in self.losses.items()}
        for result in scores.values():
            result["coverage_per_dispatched"] = result["n"] / dispatched if dispatched else None
        return {
            **self.counts, "reasons": dict(self.reasons),
            "mean_unsupported_input_mass": (
                math.fsum(self.unsupported) / len(self.unsupported) if self.unsupported else None
            ),
            "support_queries": len(self.unsupported),
            "scores": scores,
        }


def _optional_index(row, field, size):
    x = row.get(field)
    return None if x is None else policy._index(x, size, field)


def _prior(row, source):
    if source == "before":
        i = _optional_index(row, "before", 4)
        return None if i is None else [float(k == i) for k in range(4)]
    prior = row.get("belief")
    if prior is None:
        return None
    if not isinstance(prior, (list, tuple)) or len(prior) != 4:
        raise ValueError("belief must contain four probabilities")
    b = [policy._num(p, "belief", probability=True) for p in prior]
    total = math.fsum(b)
    if abs(total - 1) > 1e-7:
        raise ValueError("belief must sum to one")
    return [p / total for p in b]


def _joint(prior, cells):
    # Two terminal events and all 20 continuing physical/evidence pairs.
    joint = {"terminal_fail": 0.0, "terminal_win": 0.0}
    joint.update({f"{i}/{e}": 0.0 for i in range(4) for e in range(5)})
    for weight, cell in zip(prior, cells):
        if not weight:
            continue
        mass = weight / cell["n"]
        fail = cell["n"] - len(cell["wins"])
        joint["terminal_win"] += mass * len(cell["wins"])
        for i, e, count in cell["live"]:
            joint[f"{i}/{e}"] += mass * count
            fail -= count
        joint["terminal_fail"] += mass * fail
    return joint


def _score(row, model, source, default_budget, report, audit):
    report.counts["rows"] += 1

    def skip(reason):
        report.reasons[reason] += 1
        audit.setdefault("reasons", []).append(reason)

    def measure(name, probabilities, truth):
        audit[name] = report.losses[name].add(probabilities, truth)

    if row.get("dispatched") is not True:
        return skip("not_confirmed_dispatched")
    report.counts["dispatched"] += 1
    if row.get("independent") is not True:
        return skip("no_independent_labels")
    report.counts["independent"] += 1
    a = row["action"]
    prior = _prior(row, source)
    if prior is None:
        return skip("missing_input")
    masked = a in policy.PROBES and row["condition"] == "masked_long"
    if masked and model["mask_mode"] != "image":
        return skip("no_masked_image_table")
    cells = (model["masked_table"] if masked else model["table"])[a]
    audit["support_counts"] = [c["n"] for c in cells]
    missing_mass = math.fsum(w for w, c in zip(prior, cells) if c["n"] < model["min_count"])
    audit["unsupported_input_mass"] = missing_mass
    report.unsupported.append(missing_mass)
    if missing_mass > 0:
        return skip("insufficient_training_support")
    report.counts["supported"] += 1
    done, success = row.get("done"), row.get("success")
    elapsed = row.get("elapsed_s")
    if done is None:
        return skip("missing_done")
    if type(done) is not bool or (success is not None and type(success) is not bool):
        raise ValueError("done and success must be booleans or null")
    if not done and success is not None:
        raise ValueError("live event cannot have terminal success")
    if elapsed is None:
        return skip("missing_elapsed")
    t = policy._num(elapsed, "elapsed_s", positive=True)
    if a in policy.ACTIONS:
        if not done:
            return skip("incomplete_follow_up")
        if success is None:
            return skip("missing_success")
        budget = row.get("remaining_s", default_budget)
        if budget is None:
            return skip("missing_budget")
        budget = policy._num(budget, "remaining_s", positive=True)
        audit["remaining_s"] = budget
        if budget < model["min_action_s"]:
            return skip("insufficient_decision_budget")
        # Same empirical completion CDF as the planner. Keep it separate
        # from the slot's joint event and from discounted utility.
        probability = math.fsum(
            p * sum(time <= budget for time in c["wins"]) / c["n"]
            for p, c in zip(prior, cells) if p
        )
        probability = min(1.0, probability)
        measure("in_budget", {"fail": 1 - probability, "win": probability},
                "win" if success and t <= budget else "fail")
        return
    slot = model["probe_s"]
    if t > slot or (not done and t != slot):
        return skip("noncomparable_probe_slot")
    joint = _joint(prior, cells)
    if done:
        if success is None:
            return skip("missing_success")
        measure("joint_event", joint, "terminal_win" if success else "terminal_fail")
        return
    after = _optional_index(row, "after", 4)
    evidence = _optional_index(row, "evidence", 5)
    if after is None:
        skip("missing_after")
    if evidence is None:
        skip("missing_evidence")
    if after is not None and evidence is not None:
        measure("joint_event", joint, f"{after}/{evidence}")
    # Condition only the marginal diagnostics on observed continuation.
    live = math.fsum(q for k, q in joint.items() if "/" in k)
    if live == 0:
        return skip("live_conditional_undefined")
    if after is not None:
        states = {str(i): math.fsum(joint[f"{i}/{e}"] for e in range(5)) / live
                  for i in range(4)}
        measure("live_after", states, str(after))
    if evidence is not None:
        observations = {str(e): math.fsum(joint[f"{i}/{e}"] for i in range(4)) / live
                        for e in range(5)}
        measure("live_evidence", observations, str(evidence))
        hidden = min(1.0, observations["4"])
        measure("live_no_evidence", {"visible": 1-hidden, "none": hidden},
                "none" if evidence == 4 else "visible")


def evaluate(model, rows, *, source="before", remaining_s=None):
    """Validate isolation before evaluation. Never mix oracle and belief-conditioned metrics."""
    key = policy.model_id(model)
    if source not in ("before", "belief"):
        raise ValueError("source must be before or belief")
    if remaining_s is not None:
        policy._num(remaining_s, "remaining_s", positive=True)
    reports = defaultdict(_Report)
    episodes, batches, audits = set(), set(), []
    dev_batches = set(model["development_batches"])
    dev_episodes = set(model["development_episodes"])
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("split") != "test":
            raise ValueError(f"record {n} requires split=test")
        if row.get("synthetic", False) is not model["synthetic"]:
            raise ValueError("cannot mix synthetic and real data")
        if row.get("condition") not in policy.CONDITIONS[:-1]:
            raise ValueError("unknown or sealed condition")
        ep = policy._id(row.get("episode_id"), "episode_id")
        batch = policy._id(row.get("batch"), "batch")
        if ep in dev_episodes or batch in dev_batches:
            raise ValueError(f"development/test overlap at record {n}")
        if ep in episodes:
            raise ValueError("duplicate test episode")
        episodes.add(ep)
        batches.add(batch)
        action = row.get("action")
        if action not in policy.ACTIONS + policy.PROBES:
            raise ValueError("unknown test action")
        audit = dict(episode_id=ep, batch=batch, action=action, condition=row["condition"])
        _score(row, model, source, remaining_s, reports[(row["condition"], action)], audit)
        audits.append(audit)
    if not episodes:
        raise ValueError("empty test set")
    groups = {}
    for (condition, action), report in sorted(reports.items()):
        groups.setdefault(condition, {})[action] = report.summary()
    return dict(model_id=key, source=source, synthetic=model["synthetic"],
                rows=len(episodes), batches=len(batches), groups=groups, audit=audits)


def _run(args):
    model = policy._read(args.model)
    with Path(args.records).open(encoding="utf-8-sig") as f:
        report = evaluate(model, (policy._parse(line) for line in f if line.strip()),
                          source=args.input, remaining_s=args.remaining_s)
    policy._emit(report, args.out)


def add_commands(subparsers):
    parser = subparsers.add_parser("event-eval", help="按独立留出动作评估事件和限时价值")
    parser.add_argument("--model", required=True)
    parser.add_argument("--records", required=True, help="独立测试决定，每行一个 JSON 对象")
    parser.add_argument("--input", choices=("before", "belief"), default="before")
    parser.add_argument("--remaining-s", type=float, help="未逐条提供时采用的预先登记时限")
    parser.add_argument("--out", help="新建 JSON 文件，默认打印到终端")
    parser.set_defaults(func=_run)
