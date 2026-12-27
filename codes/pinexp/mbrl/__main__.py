"""Local file commands only. No device, cloud service or policy deployment."""
import argparse
from contextlib import contextmanager
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

from ..design import canonical, load_json
from ..simrl import environment as env
from .rounds import SKILLS, fit_round, recommend
from .rules import fixed_rule


def save(file, obj):
    with file.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


@contextmanager
def compressed_lines(file):
    with gzip.GzipFile(filename=str(file), mode="xb", compresslevel=5, mtime=0) as output:
        yield lambda item: output.write((canonical(item) + "\n").encode("utf-8"))


def simulate(out, **options):
    from .report import render
    from .simulate import experiment, PROFILES

    if out.exists():
        raise FileExistsError("choose a fresh output directory")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp) / "run"
        root.mkdir()
        src = Path(__file__).resolve().parent
        sources = list(sorted(src.glob("*.py"))) + [src.parent / x for x in
                                                     ("policy.py", "design.py", "simrl/environment.py")]
        settings = env.settings()
        settings["profiles"] = [vars(s) for s in PROFILES]
        save(root / "config.json", dict(schema="contact-sim-v1", synthetic=True,
             python=sys.version.split()[0], options=options, simulator=settings,
             enabled_actions=SKILLS, extra_check_cost=0, discount=1, min_count=3,
             rule_thresholds=[.35, .65], sealed="noisy/4",
             source_sha256={str(f.relative_to(src.parent)): sha256(f.read_bytes()).hexdigest()
                            for f in sources}))
        with compressed_lines(root / "experience.jsonl.gz") as rows, \
                compressed_lines(root / "snapshots.jsonl.gz") as models:
            summary, cells = experiment(**options, write_data=rows, write_model=models)
        save(root / "summary.json", summary)
        with (root / "cells.csv").open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(cells[0]))
            writer.writeheader()
            writer.writerows(cells)
        (root / "report.html").write_text(render(summary), encoding="utf-8")
        save(root / "sha256.json", {f.name: sha256(f.read_bytes()).hexdigest()
                                    for f in sorted(root.iterdir())})
        root.rename(out)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pinexp.mbrl", description=__doc__)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    sim = cmd.add_parser("simulate", help="synthetic closed loop with paired test draws")
    for arg, default in (("seed", 121601), ("repeats", 12), ("updates", 4),
                         ("count", 12), ("dev", 120), ("test", 400)):
        sim.add_argument("--" + arg, type=int, default=default)
    sim.add_argument("--epsilon", type=float, default=.30)
    fit = cmd.add_parser("fit", help="one offline refit from a verified cumulative JSON array")
    fit.add_argument("--config", required=True, type=Path)
    fit.add_argument("--rows", required=True, type=Path)
    fit.add_argument("--previous", type=Path)
    plan = cmd.add_parser("plan", help="compare offline plans on the same input")
    plan.add_argument("--snapshot", required=True, type=Path)
    plan.add_argument("--belief", nargs=4, required=True, type=float)
    plan.add_argument("--remaining-s", type=float, required=True)
    plan.add_argument("--allowed", choices=SKILLS, nargs="+", required=True)
    for c in (sim, fit, plan):
        c.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "simulate":
        params = {k: v for k, v in vars(args).items() if k not in ("cmd", "out")}
        results = simulate(args.out, **params)
        print("SYNTHETIC ONLY | No real trials, VLA weights or hardware")
        print(json.dumps(results["test"], indent=2))
    elif args.cmd == "fit":
        result = fit_round(load_json(args.config), load_json(args.rows),
                           load_json(args.previous) if args.previous else None)
        save(args.out, result)
        print("Offline fit", result["round"], result["version"])
    else:
        data = load_json(args.snapshot)
        cfg = data["config"]
        inputs = dict(belief=args.belief, remaining_s=args.remaining_s, allowed=args.allowed)
        result = dict(synthetic=cfg["synthetic"], robot_commands_sent=0,
                      inputs=inputs, plan=recommend(data, **inputs),
                      fixed_rule=fixed_rule(**inputs, probe_s=cfg["probe_s"],
                                            min_action_s=cfg["min_action_s"]))
        save(args.out, result)
        print("Offline comparison", args.out)


if __name__ == "__main__":
    main()
