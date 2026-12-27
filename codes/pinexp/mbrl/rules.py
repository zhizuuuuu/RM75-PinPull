"""Frozen contact baseline. No fitted outcomes, reward estimates or hardware."""

import math


def _number(value, name):
    if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
        raise ValueError(f"{name} must be a nonnegative finite number")
    return value


def fixed_rule(belief, remaining_s, *, allowed, probe_s, min_action_s,
               low=0.35, high=0.65, min_check_budget_s=0.0):
    """Plan at most one check in the constrained-only contact subproblem.

    The supplied belief must already describe a constrained target. Never
    discard free-state mass to manufacture that assumption. The caller
    supplies only validated, currently available skills. Passive wait is
    reserved for a separate control and has no effect on this rule.

    A check needs both follow-ups, p strictly between the fixed thresholds,
    and enough time for the check and one action. min_check_budget_s sets an
    additional lower bound on the total time remaining before a check.
    Branches are a lookup table for visible evidence, never hidden labels.
    """
    if not isinstance(belief, (list, tuple)) or len(belief) != 4:
        raise ValueError("expected four belief probabilities")
    if (any(_number(p, "belief") > 1 for p in belief)
            or abs(math.fsum(belief) - 1) > 1e-7):
        raise ValueError("belief probabilities must sum to one")
    _number(remaining_s, "remaining_s")
    _number(min_check_budget_s, "min_check_budget_s")
    if not _number(probe_s, "probe_s") or not _number(min_action_s, "min_action_s"):
        raise ValueError("probe and action durations must be positive")
    if not _number(low, "low") <= 0.5 <= _number(high, "high") <= 1:
        raise ValueError("expected 0 <= low <= 0.5 <= high <= 1")
    if (not isinstance(allowed, (tuple, list, set, frozenset))
            or any(a not in ("advance", "regrasp", "check", "wait") for a in allowed)):
        raise ValueError("invalid allowed skills")

    def direct(action, reason):
        return dict(first=action, branches={}, reason=reason)

    if belief[2] or belief[3]:
        return direct("help", "outside_constrained_support")
    if remaining_s < min_action_s:
        return direct("help", "insufficient_time")
    actions = [a for a in ("advance", "regrasp") if a in allowed]
    if not actions:
        return direct("help", "no_direct_action")
    if len(actions) == 1:
        return direct(actions[0], "only_available_action")

    p = belief[1]
    fallback = "advance" if p >= 0.5 else "regrasp"
    if not low < p < high:
        return direct(fallback, "outside_check_interval")
    if "check" not in allowed:
        return direct(fallback, "check_unavailable")
    if remaining_s < min_check_budget_s or remaining_s - probe_s < min_action_s:
        return direct(fallback, "insufficient_check_budget")
    # A free-state signal exits this task for independent verification.
    # Observed absence of evidence (4) falls back to the pre-check choice.
    return dict(first="check", reason="uncertain_grasp",
                branches={"0": "regrasp", "1": "advance", "2": "help",
                          "3": "help", "4": fallback})
