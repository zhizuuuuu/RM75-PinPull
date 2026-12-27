"""Frozen protocol, independent of sensor labels, controller and outcomes."""
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

CONDITIONS = ("normal_long", "normal_short", "masked_long", "masked_short")
SEALED = "masked_short"
FAMILIES = {"E1": "full", "E2": "contact", "E3": "full", "E4": "contact",
            "E5": "forecast", "E6": "choice"}
VERSION = "pinexp-design-1"


def require(test, message):
    if not test:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


def load_json(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate JSON key in {path}")
        return obj
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    canonical(data)  # disallow NaN and infinity
    return data


def keys(d, required, optional=()):
    require(isinstance(d, dict), "Expected JSON object")
    missing, extra = set(required)-d.keys(), d.keys()-set(required)-set(optional)
    require(not (missing or extra), f"Missing fields {sorted(missing)}, unexpected {sorted(extra)}")


def name(value, field):
    require(isinstance(value, str) and value.strip() == value and value and
            value.isprintable(), f"Invalid {field}")
    return value


def number(v, label, low=0, high=math.inf):
    require(type(v) in (int, float) and math.isfinite(v) and low <= v <= high,
            f"Invalid {label} ({low} .. {high})")
    return v


def names(values, field, allow_empty=False):
    require(isinstance(values, list) and (values or allow_empty), f"{field} must be a list")
    for item in values:
        name(item, field)
    require(len(values) == len(set(values)), f"Duplicate {field}")


def validate(c, model):
    keys(c, ("schema", "study_id", "synthetic", "seed", "batches", "experiments",
             "targets", "sites", "repeats", "fixed_arm", "include_align",
             "deadline_s", "short_s", "long_s", "hold_s", "max_age_s", "retry_limit",
             "gain_threshold", "versions", "development_batches", "development_episodes", "replication_batches",
             "validated_skills", "success_probability", "min_quality",
             "test_conditions", "review_plan", "contact_target", "contact_site"))
    require(c["schema"] == VERSION, "Unknown protocol")
    for k in ("study_id", "review_plan"):
        name(c[k], k)
    for k in ("synthetic", "include_align"):
        require(type(c[k]) is bool, f"Invalid {k}")
    for k in ("batches", "experiments", "targets", "sites", "test_conditions"):
        names(c[k], k)
    require(c["contact_target"] in c["targets"] and c["contact_site"] in c["sites"],
            "Contact subset must be available")
    for k in ("development_batches", "development_episodes"):
        names(c[k], k, True)
    for k in ("seed", "retry_limit", "repeats"):
        require(type(c[k]) is int and c[k] >= int(k == "repeats"), f"Invalid {k}")
    for k in ("deadline_s", "short_s", "long_s", "hold_s", "max_age_s"):
        number(c[k], k, 1e-6)
    require(c["hold_s"] < min(c["deadline_s"], c["short_s"]) and c["short_s"] < c["long_s"],
            "Check hold duration and deadlines")
    names(c["validated_skills"], "validated_skills", allow_empty=True)
    skills = set(c["validated_skills"])
    require(skills <= {"pi05", "advance", "regrasp", "check", "wait", "realign"},
            "Invalid skill set")
    number(c["min_quality"], "min_quality", 0, 1)
    number(c["success_probability"], "success_probability", 0, 1)
    number(c["gain_threshold"], "gain_threshold", -1, 1)
    require(c["fixed_arm"] in ("A", "C"), "Choose the fixed comparator on development data")
    keys(c["versions"], ("controller", "skills", "perception", "check", "witness"))
    for k, v in c["versions"].items():
        name(v, k)
    exp = set(c["experiments"])
    require(exp <= set(FAMILIES) | {"E7"}, "Experiments must be E1..E7")
    require(not (exp & {"E1", "E2"} and exp - {"E1", "E2"}),
            "Pilot and confirmation must use separate studies")
    require(set(c["test_conditions"]) <= set(CONDITIONS), "Invalid E7 conditions")
    names(c["replication_batches"], "replication_batches", allow_empty="E7" not in exp)
    require(not set(c["replication_batches"]) & (set(c["batches"]) | set(c["development_batches"])),
            "Replication needs new independent batches")
    if "E7" in exp:
        require(set(c["test_conditions"]) == set(CONDITIONS), "E7 needs all four cells")
    if not c["synthetic"]:
        for v in [*c["versions"].values(), c["review_plan"], c["study_id"], *c["batches"], *c["replication_batches"]]:
            require(not v.startswith("TODO"), "Replace TODO entries before registering real trials")
    if exp & {"E1","E3","E7"}:
        require("pi05" in skills, "No validated base controller")
    if exp & {"E1","E3","E4","E5","E6","E7"}:
        require("check" in skills, "Validate the check skill first")
    require({"advance", "regrasp"} <= skills, "Need advance/regrasp skills")
    require("E4" not in exp or "wait" in skills, "E4 needs a validated passive wait")
    require(not c["include_align"] or "realign" in skills, "No alignment skill")
    if model is not None:
        from .policy import model_id
        model_id(model)
        if "E7" in exp:
            if not c["synthetic"]:
                require(model["mask_mode"] == "image" and any(
                    cell["n"] >= model["min_count"] for cell in model["masked_table"]["check"]),
                    "Need calibrated masked_long data and frozen image mask for E7")
            require(c["short_s"] >= model["probe_s"] + model["min_action_s"],
                    "E7 tight budget must allow both routes")
        if exp & {"E4", "E5", "E6"}:
            require(c["deadline_s"] >= model["probe_s"] + model["min_action_s"],
                    "Contact budget cannot fit both routes")
        require(model["synthetic"] is c["synthetic"], "Cannot mix example and real data")
        require(set(model["development_batches"]) <= set(c["development_batches"]) and
                set(model["development_episodes"]) <= set(c["development_episodes"]),
                "Declare all model development batches and episodes")
    require(not set(c["development_batches"]) & set(c["batches"]), "Development/test batch leak")
    require(model is not None or exp <= {"E1", "E2", "E3"},
            "E4–E7 require a frozen fitted policy")


def groups(c):
    """Yield independent randomisation *blocks*, not independently sampled episodes."""
    full = ["v2", "retry", "frozen", "threshold"] + (["align"] if c["include_align"] else [])
    choice = ["D", "threshold", "score", c["fixed_arm"]]
    arms = {"E1": ["v2", "retry"], "E2": ["advance", "regrasp"], "E3": full,
            "E4": ["A", "B", "C", "passive"], "E5": ["A", "C"], "E6": choice}
    pairs = list(itertools.product(c["targets"], c["sites"]))
    single = [(c["contact_target"], c["contact_site"])]
    for exp in c["experiments"]:
        if exp == "E7":
            cells = [("full", "natural", full)]
            for cond in c["test_conditions"]:
                cells.extend([("forecast", cond, arms["E5"]), ("choice", cond, choice)])
        else:
            cells = [(FAMILIES[exp], "natural", arms[exp])]
        for family, condition, options in cells:
            states = ["held", "unheld"] if exp == "E2" else [""]
            strata = ["negative", "positive"] if exp == "E5" else [""]
            for (target, site), state, stratum in itertools.product(
                    pairs if family == "full" else single, states, strata):
                yield dict(experiment=exp, family=family, condition=condition,
                           target=target, site=site, state=state, stratum=stratum), options


def schedule(c):
    """Arm lists stay inside the coordinator database until a trial is registered."""
    rng = random.Random(c["seed"])
    blocks = []
    for batch in c["batches"] + c["replication_batches"]:
        for repeat in range(c["repeats"]):
            for fields, options in groups(c):
                if (fields["experiment"] == "E7") != (batch in c["replication_batches"]):
                    continue
                arms = list(options)
                rng.shuffle(arms)
                blocks.append(dict(fields, batch=batch, repeat=repeat+1, arms=arms))
    rng.shuffle(blocks)
    for index, block in enumerate(blocks, 1):
        block["block"] = f"b{index:06d}"
    return blocks


def deadline(c, condition):
    if condition == "natural":
        return c["deadline_s"]
    return c[condition.split("_")[1] + "_s"]
