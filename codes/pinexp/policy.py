"""Empirical, finite-horizon contact decisions. No hardware or verification inputs.

State indices: 0 unheld constrained, 1 held constrained, 2 held free,
3 unheld free. Evidence additionally allows 4 (observed absence of evidence).
An observation slot has fixed duration. Its live and terminal paths are distinct.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ACTIONS = ("advance", "regrasp")
PROBES = ("check", "wait")
ARMS = ("A", "B", "C", "passive", "D", "v2", "threshold", "score", *ACTIONS)
CONDITIONS = ("natural", "normal_long", "normal_short", "masked_long", "masked_short")
SCHEMA = "pinexp-policy-1"


def _box(box, size):
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(x) is not int for x in (*size, *box))):
        raise ValueError("supply integer frame size and box in source pixels")
    left, top, right, bottom = box
    w, h = size
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        raise ValueError("invalid or out-of-frame rectangle")
    if tuple(box) == (0, 0, w, h):
        raise ValueError("E7 requires a local image intervention")


def mask_frame(image, box, condition):
    """Return a high-level RGB copy. Do not touch the original or its clock."""
    if condition not in CONDITIONS or image.mode != "RGB":
        raise ValueError("expected registered condition and RGB image")
    _box(box, image.size)
    high_level = image.copy()
    if condition.startswith("masked_"):
        high_level.paste((0, 0, 0), tuple(box))
    return high_level


def _num(x, name, *, positive=False, probability=False):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError(f"{name} must be a nonnegative finite number")
    if (positive and not x) or (probability and x > 1):
        raise ValueError(f"invalid {name}")
    return float(x)


def _index(x, size, name):
    if type(x) is not int or not 0 <= x < size:
        raise ValueError(f"{name} must be an integer from 0 to {size-1}")
    return x


def _id(x, name):
    if not isinstance(x, str) or not x.strip() or x != x.strip():
        raise ValueError(f"invalid {name}")
    return x


def _hash(data):
    body = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(body.encode()).hexdigest()


def _validate(m):
    if not isinstance(m, dict) or m.get("schema") != SCHEMA or type(m.get("synthetic")) is not bool:
        raise ValueError("invalid policy format")
    for key in ("development_batches", "development_episodes"):
        ids = m.get(key)
        if not isinstance(ids, list) or not ids or ids != sorted(set(_id(x, key) for x in ids)):
            raise ValueError(f"invalid {key}")
    _num(m["probe_s"], "probe_s", positive=True)
    _num(m["min_action_s"], "min_action_s", positive=True)
    _num(m["discount"], "discount", positive=True, probability=True)
    _num(m["threshold"], "threshold", probability=True)
    for key in ("check_cost", "wait_cost"):
        _num(m[key], key)
    if type(m["min_count"]) is not int or m["min_count"] < 1:
        raise ValueError("min_count must be a positive integer")
    mask = m["mask"]
    if (not isinstance(mask, list) or len(mask) != 5 or
            any(_index(x, 5, "mask") not in (i, 4) for i, x in enumerate(mask))):
        raise ValueError("mask may keep an observation or suppress it to 4")
    mode = m["mask_mode"]
    if mode not in ("image", "token", "none"):
        raise ValueError("invalid mask mode")
    tables = [(a, m["table"][a]) for a in ACTIONS + PROBES]
    if mode == "image":
        _box(m["mask_box"], m["frame_size"])
        if mask != list(range(5)):
            raise ValueError("do not mask tokens after a visual intervention")
        tables.extend((a, m["masked_table"][a]) for a in PROBES)
    for action, table in tables:
        if not isinstance(table, list) or len(table) != 4:
            raise ValueError(f"invalid {action} table")
        for cell in table:
            n = cell["n"]
            if type(n) is not int or n < 0 or not isinstance(cell["wins"], list):
                raise ValueError("invalid support")
            for t in cell["wins"]:
                if _num(t, "win time", positive=True) < m["min_action_s"] and action in ACTIONS:
                    raise ValueError("success faster than minimum follow-up time")
                if action in PROBES and t > m["probe_s"]:
                    raise ValueError("terminal win outside observation slot")
            used = len(cell["wins"])
            for j, e, count in cell["live"]:
                _index(j, 4, "after")
                _index(e, 5, "evidence")
                if action not in PROBES or type(count) is not int or count < 1:
                    raise ValueError("invalid nonterminal count")
                used += count
            if used > n:
                raise ValueError("terminal wins and live outcomes exceed support")


def model_id(model):
    try:
        _validate(model)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"invalid policy field: {exc}") from exc
    return _hash(model)


def fit_model(rows, *, probe_s, min_action_s, min_count, threshold,
              check_cost=0.0, wait_cost=0.0, discount=1.0, mask=None,
              mask_box=None, frame_size=None):
    """Fit from independently labelled training decisions, one decision per episode."""
    def blank(actions):
        return {a: [dict(n=0, wins=[], live=[]) for _ in range(4)] for a in actions}

    image_mode = mask_box is not None or frame_size is not None
    if image_mode:
        _box(mask_box, frame_size)
        if mask is not None:
            raise ValueError("choose either image or token intervention")
    table, masked = blank(ACTIONS + PROBES), blank(PROBES)
    live = {}
    episodes, batches, sources = set(), set(), set()
    _num(probe_s, "probe_s", positive=True)
    for line, row in enumerate(rows, 1):
        if not isinstance(row, dict) or row.get("split") != "train":
            raise ValueError(f"record {line} must be training data")
        synthetic = row.get("synthetic", False)
        if type(synthetic) is not bool:
            raise ValueError("synthetic must be boolean")
        sources.add(synthetic)
        if len(sources) != 1:
            raise ValueError("do not mix synthetic and real records")
        if row.get("condition") not in CONDITIONS[:-1]:
            raise ValueError(f"record {line} has unknown or sealed condition")
        if row.get("dispatched") is not True or row.get("independent") is not True:
            raise ValueError("actual dispatch and independent labels required")
        episode = _id(row.get("episode_id"), "episode_id")
        if episode in episodes:
            raise ValueError(f"duplicate episode {episode}")
        episodes.add(episode)
        batches.add(_id(row.get("batch"), "batch"))
        a = row.get("action")
        if a not in ACTIONS + PROBES:
            raise ValueError("unknown training action")
        i = _index(row.get("before"), 4, "before")
        t = _num(row.get("elapsed_s"), "elapsed_s", positive=True)
        done, success = row.get("done"), row.get("success")
        if type(done) is not bool or (a in ACTIONS and not done):
            raise ValueError("explicit done required; follow-up records must be complete")
        if a in PROBES and (t > probe_s or (not done and t != probe_s)):
            raise ValueError("check and wait must use the prespecified slot")
        masked_probe = a in PROBES and row["condition"] == "masked_long"
        if masked_probe and not image_mode:
            raise ValueError("masked_long probe labels require mask_box and frame_size")
        cell = (masked if masked_probe else table)[a][i]
        if done:
            if type(success) is not bool:
                raise ValueError("unknown terminal success must not be used as a negative label")
            if success:
                cell["wins"].append(t)
        else:
            if success is not None:
                raise ValueError("nonterminal event must not carry a final outcome")
            j = _index(row.get("after"), 4, "after")
            e = _index(row.get("evidence"), 5, "visible evidence")
            live.setdefault((masked_probe, a, i), Counter())[j, e] += 1
        cell["n"] += 1
    if not episodes:
        raise ValueError("no training decisions")
    for (masked_probe, a, i), counts in live.items():
        (masked if masked_probe else table)[a][i]["live"] = [
            [j, e, n] for (j, e), n in sorted(counts.items())]
    for cells in (*table.values(), *masked.values()):
        for cell in cells:
            cell["wins"].sort()
    m = dict(schema=SCHEMA, synthetic=sources.pop(), development_batches=sorted(batches),
             development_episodes=sorted(episodes), min_count=min_count, probe_s=probe_s,
             min_action_s=min_action_s, check_cost=check_cost, wait_cost=wait_cost,
             discount=discount, threshold=threshold, mask=list(range(5)) if mask is None else mask,
             mask_mode="image" if image_mode else "none" if mask is None else "token", table=table)
    if image_mode:
        m.update(mask_box=list(mask_box), frame_size=list(frame_size), masked_table=masked)
    _validate(m)
    return m


def example_model():
    """The method page's two-state example, embedded in the four-state tables."""
    def terminal(win):
        return dict(n=1, wins=[1.0] if win else [], live=[])

    def probe(paths):
        return dict(n=sum(x[2] for x in paths), wins=[], live=paths)

    table = {
        "advance": [terminal(i in (1, 2)) for i in range(4)],
        "regrasp": [terminal(i == 0) for i in range(4)],
        "check": [probe([[0, 0, 85], [0, 1, 15]]),
                  probe([[0, 0, 17], [0, 1, 3], [1, 0, 57], [1, 1, 323]]),
                  probe([[2, 2, 1]]), probe([[3, 3, 1]])],
        "wait": [probe([[i, 4, 1]]) for i in range(4)],
    }
    return dict(schema=SCHEMA, synthetic=True, min_count=1, probe_s=1.0,
                min_action_s=1.0, check_cost=0.1, wait_cost=0.0, discount=1.0,
                threshold=0.7, mask=[4]*5, mask_mode="token", development_batches=["tutorial"],
                development_episodes=["tutorial"], table=table)


def _supported(m, action, b):
    return all(not p or m["table"][action][i]["n"] >= m["min_count"]
               for i, p in enumerate(b))


def _scores(m, b, seconds, allowed):
    """Completion CDF and discounted return over all labelled terminal outcomes."""
    scores = {}
    if seconds < m["min_action_s"]:
        return scores
    for action in ACTIONS:
        if action not in allowed or not _supported(m, action, b):
            continue
        prob = utility = 0.0
        for p, cell in zip(b, m["table"][action]):
            if p:
                mass = p / cell["n"]
                wins = [t for t in cell["wins"] if t <= seconds]
                prob += mass * len(wins)
                utility += mass * math.fsum(m["discount"] ** t for t in wins)
        scores[action] = dict(probability=min(prob, 1.0), utility=utility)
    return scores


def _best(scores):
    return max(scores, key=lambda a: scores[a]["utility"], default="help")


def _difference(left, right):
    # Keep floating-point aggregation noise from changing an exact tie's stratum.
    return 0.0 if math.isclose(left, right, rel_tol=0, abs_tol=1e-14) else left - right


def _probe(m, b, slot, action, mask, allowed):
    """Accumulate live mass by *visible evidence*, then optimize the branch."""
    if not _supported(m, action, b) or slot < m["probe_s"]:
        return None
    live = [[0.0] * 4 for _ in range(5)]
    terminal_win = terminal_u = 0.0
    for p, cell in zip(b, m["table"][action]):
        if p:
            w = p / cell["n"]
            terminal_win += w * len(cell["wins"])
            terminal_u += w * math.fsum(m["discount"] ** t for t in cell["wins"])
            for j, e, n in cell["live"]:
                live[mask[e]][j] += w * n
    budget = slot - m["probe_s"]
    branches = {}
    for e, mass in enumerate(live):
        weight = math.fsum(mass)
        if not weight:
            continue
        posterior = [p / weight for p in mass]
        scores = _scores(m, posterior, budget, allowed)
        if not scores:
            # Do not invent an outcome for an unsupported continuation.
            return None
        branches[str(e)] = dict(probability=weight, posterior=posterior,
                                scores=scores, branch=_best(scores))
    live_total = math.fsum(row["probability"] for row in branches.values())
    if live_total:
        prior = [math.fsum(col) / live_total for col in zip(*live)]
        fixed = _scores(m, prior, budget, allowed)
        pre = _best(fixed)
    else:
        pre, fixed = "help", {}
    discount = m["discount"] ** m["probe_s"]

    def summarize(prob, utility):
        return dict(probability=min(1.0, terminal_win + prob),
                    utility=terminal_u - m[action+"_cost"] + discount * utility)

    if fixed:
        fixed_score = summarize(live_total * fixed[pre]["probability"],
                                live_total * fixed[pre]["utility"])
    else:
        fixed_score = None if live_total else summarize(0, 0)
    values = [0.0, 0.0]
    for row in branches.values():
        best = row["scores"][row["branch"]]
        values[0] += row["probability"] * best["probability"]
        values[1] += row["probability"] * best["utility"]
    return dict(pre_branch=pre, fixed=fixed_score, adaptive=summarize(*values),
                live_probability=live_total, branches=branches)


def forecast(model, belief, remaining_s, condition="natural", *, allowed=ACTIONS + PROBES):
    """Freeze an arm-independent prediction before allocation. No episode labels."""
    key = model_id(model)
    if condition not in CONDITIONS:
        raise ValueError("unknown condition")
    if not isinstance(belief, (list, tuple)) or len(belief) != 4:
        raise ValueError("expected four probabilities")
    b = [_num(x, "belief", probability=True) for x in belief]
    total = math.fsum(b)
    if abs(total - 1) > 1e-7:
        raise ValueError("belief must sum to one")
    b = [x / total for x in b]
    slot = _num(remaining_s, "remaining_s")
    if (not isinstance(allowed, (list, tuple, set, frozenset))
            or any(a not in ACTIONS + PROBES for a in allowed)):
        raise ValueError("allowed must contain only validated skill names")
    allowed = sorted(set(allowed))
    masked = condition.startswith("masked_")
    if masked and model["mask_mode"] == "none":
        raise ValueError("no registered masked observation model")
    active = model
    if masked and model["mask_mode"] == "image":
        active = dict(model, table={**model["table"], **model["masked_table"]})
    mask = model["mask"] if masked else list(range(5))
    direct = _scores(model, b, slot, allowed)
    a = _best(direct)
    probes = {k: _probe(active, b, slot, k, mask, allowed) if k in allowed else None
              for k in PROBES}
    check, wait = probes["check"], probes["wait"]
    values = dict(A=direct.get(a), B=check and check["fixed"], C=check and check["adaptive"],
                  passive=wait and wait["adaptive"])
    gain = utility_gain = None
    if values["A"] and values["C"]:
        gain = _difference(values["C"]["probability"], values["A"]["probability"])
        utility_gain = _difference(values["C"]["utility"], values["A"]["utility"])
    pre = check["pre_branch"] if check else "help"
    plan = dict(model_id=key, synthetic=model["synthetic"], belief=b, condition=condition,
                gain=gain, utility_gain=utility_gain, direct=a, pre_branch=pre,
                remaining_s=slot, probe_s=model["probe_s"], min_action_s=model["min_action_s"],
                allowed=allowed, mask=mask, mask_mode=model["mask_mode"],
                threshold=model["threshold"], probes=probes,
                scores=direct, values=values)
    return {**plan, "forecast_id": _hash(plan)}


def _verify(record, field):
    if record.get(field) != _hash({k: v for k, v in record.items() if k != field}):
        raise ValueError(f"{field} checksum mismatch")


def decide(plan, arm):
    """Assign a policy after saving the forecast. Ties favour direct action."""
    _verify(plan, "forecast_id")
    if arm not in ARMS:
        raise ValueError(f"unsupported policy arm {arm!r}")
    values = plan["values"]
    direct = plan["direct"]
    if arm in ACTIONS:
        action = arm if arm in plan["scores"] else "help"
    elif arm == "A":
        action = direct
    elif arm in ("B", "C"):
        action = "check" if values[arm] else "help"
    elif arm == "passive":
        action = "wait" if values["passive"] else "help"
    elif arm == "threshold":
        check = max(plan["belief"]) < plan["threshold"]
        action = "check" if check and values["C"] else direct
    else:
        # Score uses learned open-loop action values, ignoring information gain.
        candidate = values["B" if arm == "score" else "C"]
        if candidate and (not values["A"] or _difference(
                candidate["utility"], values["A"]["utility"]) > 0):
            action = "check"
        else:
            action = direct
    probe = plan["probes"].get(action)
    pre = probe["pre_branch"] if probe else action
    choice = dict(arm=arm, action=action, pre_branch=pre, gain=plan["gain"],
                  forecast_id=plan["forecast_id"], model_id=plan["model_id"],
                  synthetic=plan["synthetic"], condition=plan["condition"],
                  mask=plan["mask"], mask_mode=plan["mask_mode"], remaining_s=plan["remaining_s"],
                  probe_s=plan["probe_s"], min_action_s=plan["min_action_s"],
                  allowed=plan["allowed"], probe=probe)
    return {**choice, "decision_id": _hash(choice)}


def resolve(decision, evidence=None, elapsed_s=None, *, stopped=False, model=None):
    """Evaluate a single nonterminal decision after the observed check or wait.

    Passing a model allows repricing the adaptive branch after a timing overrun.
    Protection overrides every policy, including B. Terminal events never replan.
    """
    _verify(decision, "decision_id")
    if type(stopped) is not bool:
        raise ValueError("stopped must be boolean")
    action, pre = decision["action"], decision["pre_branch"]

    def result(branch, reason, posterior=None, observed=None):
        return dict(branch=branch, reason=reason, changed=branch != pre and branch in ACTIONS,
                    pre_branch=pre, posterior=posterior, evidence=observed,
                    synthetic=decision["synthetic"], decision_id=decision["decision_id"])

    if stopped:
        return result("help", "protective_stop")
    if action not in PROBES:
        return result(action, "unavailable" if action == "help" else "direct")
    t = _num(elapsed_s, "elapsed_s", positive=True)
    remaining = decision["remaining_s"] - t
    if remaining < decision["min_action_s"]:
        return result("help", "insufficient_time")
    if t < decision["probe_s"]:
        return result("help", "incomplete_slot")
    probe = decision["probe"]
    if not probe["live_probability"]:
        return result("help", "no_supported_live_outcome")
    if decision["arm"] == "B":
        # Do not even inspect the feedback. A protection stop is handled above.
        return result(pre, "precommitted")
    e = decision["mask"][_index(evidence, 5, "evidence")]
    row = probe["branches"].get(str(e))
    if row is None:
        return result("help", "unseen_evidence", observed=e)
    branch = row["branch"]
    if t != decision["probe_s"]:
        if model is None:
            return result("help", "overrun_requires_frozen_model", observed=e)
        if model_id(model) != decision["model_id"]:
            raise ValueError("model changed after allocation")
        branch = _best(_scores(model, row["posterior"], remaining, decision["allowed"]))
    reason = "feedback_changed" if branch != pre else "feedback_confirmed"
    return result(branch, reason, posterior=row["posterior"], observed=e)


def _parse(raw):
    def unique(items):
        entry = dict(items)
        if len(entry) != len(items):
            raise ValueError("duplicate JSON key")
        return entry

    data = json.loads(raw, object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def _read(path):
    return _parse(Path(path).read_text(encoding="utf-8-sig"))


def _emit(data, out):
    raw = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if out is None:
        print(raw, end="")
    else:
        with Path(out).open("x", encoding="utf-8") as f:
            f.write(raw)
        print(json.dumps({"output": str(out), "synthetic": data["synthetic"]}))


def _run(args):
    op = args.policy_op
    if op == "mask":
        from PIL import Image

        model = _read(args.model)
        key = model_id(model)
        if model["mask_mode"] != "image":
            raise ValueError("image intervention requires a registered pixel mask")
        with Image.open(args.image) as image:
            if list(image.size) != model["frame_size"]:
                raise ValueError("resolution differs from registered frame size")
            high = mask_frame(image, model["mask_box"], args.condition)
        with Path(args.png).open("xb") as output:
            high.save(output, "PNG")
        print(json.dumps(dict(model_id=key, condition=args.condition, output=str(args.png))))
        return
    if op == "example":
        record = example_model()
    elif op == "fit":
        with Path(args.records).open(encoding="utf-8-sig") as f:
            record = fit_model((_parse(row) for row in f if row.strip()),
                               probe_s=args.probe_s, min_action_s=args.min_action_s,
                               min_count=args.min_count, threshold=args.threshold,
                               check_cost=args.check_cost, wait_cost=args.wait_cost,
                               discount=args.discount, mask=args.mask,
                               mask_box=args.mask_box, frame_size=args.frame_size)
    elif op == "forecast":
        model = _read(args.model)
        record = forecast(model, args.belief, args.remaining_s, args.condition,
                          allowed=args.allowed)
    elif op == "decide":
        record = decide(_read(args.forecast), args.arm)
    else:
        record = resolve(_read(args.decision), args.evidence, args.elapsed_s,
                         stopped=args.stopped, model=_read(args.model) if args.model else None)
    _emit(record, args.out)


def add_commands(subparsers):
    def parser(name, help_text):
        p = subparsers.add_parser("policy-" + name, help=help_text)
        p.add_argument("--out", help="新建 JSON 文件，默认打印到终端")
        p.set_defaults(func=_run, policy_op=name)
        return p

    parser("example", "生成教学用决策模型")
    p = subparsers.add_parser("policy-mask", help="按冻结矩形生成高层反馈的 RGB 副本")
    p.set_defaults(func=_run, policy_op="mask")
    p.add_argument("--image", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--condition", required=True, choices=CONDITIONS)
    p.add_argument("--png", required=True)
    p = parser("fit", "从独立标注的训练记录拟合事件与价值")
    p.add_argument("--records", required=True)
    p.add_argument("--probe-s", type=float, required=True)
    p.add_argument("--min-action-s", type=float, required=True)
    p.add_argument("--min-count", type=int, required=True)
    p.add_argument("--threshold", type=float, required=True)
    p.add_argument("--check-cost", type=float, default=0.0)
    p.add_argument("--wait-cost", type=float, default=0.0)
    p.add_argument("--discount", type=float, default=1.0)
    p.add_argument("--mask", nargs=5, type=int)
    p.add_argument("--mask-box", nargs=4, type=int)
    p.add_argument("--frame-size", nargs=2, type=int)
    p = parser("forecast", "保存分组前的收益预报")
    p.add_argument("--model", required=True)
    p.add_argument("--belief", type=float, nargs=4, required=True)
    p.add_argument("--condition", choices=CONDITIONS, default="natural")
    p.add_argument("--remaining-s", type=float, required=True)
    p.add_argument("--allowed", nargs="*", choices=ACTIONS + PROBES, default=ACTIONS + PROBES)
    p = parser("decide", "分配后按策略保存拟选分支")
    p.add_argument("--forecast", required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p = parser("resolve", "检查完成后评估下一高层分支")
    p.add_argument("--decision", required=True)
    p.add_argument("--evidence", type=int, choices=range(5))
    p.add_argument("--elapsed-s", type=float)
    p.add_argument("--stopped", action="store_true")
    p.add_argument("--model")

