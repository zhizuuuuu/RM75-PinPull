"""Run with python -m pinexp.simrl --out NEW_DIRECTORY."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
from pathlib import Path
from statistics import fmean

from .environment import settings
from .experiment import GRID, TRAIN_FIELDS, replicate, summarize
from .report import build_report


def save_json(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(directory, *, seed=121501, repeats=8, train=200, dev=400, test=1000):
    if any(type(n) is not int for n in (seed, repeats, train, dev, test)) or (
            seed < 0 or repeats < 1 or train < 20 or dev < 1 or test < 1):
        raise ValueError("seed must be nonnegative, train >= 20 and all counts positive")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    src = Path(__file__).resolve().parent
    files = sorted(src.glob("*.py")) + [src.parent / "policy.py"]
    seeds = list(range(seed, seed + repeats))
    config = dict(schema="simrl-1", synthetic=True, python=platform.python_version(),
                  seeds=seeds, train_per_first_action=train, dev_per_cell=dev,
                  test_per_cell=test, simulator=settings(), grid=GRID,
                  source_sha256={str(p.relative_to(src.parent)): digest(p) for p in files})
    save_json(root / "config.json", config)
    rows, runs = [], []
    with gzip.GzipFile(root / "experience.csv.gz", mode="xb", mtime=0) as z, \
            io.TextIOWrapper(z, encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TRAIN_FIELDS)
        for number in seeds:
            results, trial = replicate(number, train, dev, test, writer)
            rows.extend(results)
            runs.append(trial)
            print(f"synthetic seed={number} frozen, evaluated", flush=True)
    with (root / "cells.csv").open("x", encoding="utf-8-sig", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    with gzip.GzipFile(root / "models.jsonl.gz", mode="xb", mtime=0) as z:
        for rec in runs:
            snapshot = dict(synthetic=True, seed=rec["seed"], models=rec.pop("models"))
            z.write((json.dumps(snapshot, allow_nan=False, separators=(",", ":")) + "\n").encode())
    curve = [dict(n_per_action=step["n_per_action"],
                  dev_utility=fmean(r["learning"][i]["dev_utility"] for r in runs))
             for i, step in enumerate(runs[0]["learning"])]
    training = dict(synthetic=True, learning=curve, replicates=runs)
    save_json(root / "training.json", training)
    summary = summarize(rows)
    save_json(root / "summary.json", dict(synthetic=True, **summary))
    with (root / "report.html").open("x", encoding="utf8") as f:
        f.write(build_report(config, summary, training))
    save_json(root / "sha256.json", {p.name: digest(p) for p in sorted(root.iterdir())})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅用合成数据训练和评估两阶段接触策略")
    parser.add_argument("--out", required=True, help="尚未创建的目录")
    parser.add_argument("--seed", type=int, default=121501)
    parser.add_argument("--repeats", type=int, default=8, help="连续独立种子数")
    parser.add_argument("--train", type=int, default=200, help="每格每种首动作的训练次数，至少 20")
    parser.add_argument("--dev", type=int, default=400, help="每格开发配对次数")
    parser.add_argument("--test", type=int, default=1000, help="每格测试配对次数")
    args = parser.parse_args()
    run(args.out, seed=args.seed, repeats=args.repeats, train=args.train, dev=args.dev, test=args.test)
    print("Report:", Path(args.out) / "report.html")
