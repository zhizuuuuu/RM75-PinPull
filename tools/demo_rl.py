"""Rehearse v3 on synthetic observations, responses and feedback only.

Run without arguments for a temporary smoke test. Use --out NEW_DIR to keep
the evidence, then --replay NEW_DIR to check it in place. No site files,
model weights, SDK, network service or attached cameras are required.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
CASES = ("ok", "coupled", "camera", "no_reply", "wrong_reply", "force",
         "drift", "arm_fault", "late_reply")
# Independent pin for the shared, disabled example and the controller sources.
# Never use or generate the field kit's manifest in this demonstration.
DEMO_SHA = "c5a018ebde49a03125b07b3702fb29c73b43383f355919024cedee21dba49dcd"


def prepare(scratch: Path) -> str:
    """Isolate even the paths resolved relative to field_input.__file__."""
    deploy = scratch / "pi05_deploy"
    patch = Path("codes/pinexp/v3/execution_local.patch")
    example = Path("pi05_deploy/configs/deployment.json.example")
    files = [patch, example, Path("pi05_deploy/configs/tasks.json")]
    for package in ("client", "shared"):
        files.extend(p.relative_to(ROOT) for p in (ROOT / "pi05_deploy" / package).glob("*.py"))
    digest = sha256()
    for name in sorted(files):
        data = (ROOT / name).read_bytes()
        digest.update(name.as_posix().encode() + b"\0" + sha256(data).digest())
        target = scratch / (name.with_suffix("") if name == example else name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if digest.hexdigest() != DEMO_SHA:
        raise ValueError("离线控制器或示例配置的版本发生变化，请核对当前分支和文件换行。")
    for package in ("tests", "pinexp", "pinexp/v3", "pinexp/rl_bridge", "pinexp/simrl", "pinexp/mbrl"):
        dst = scratch / "codes" / package
        dst.mkdir(parents=True, exist_ok=True)
        for path in (ROOT / "codes" / package).glob("*.py"):
            shutil.copyfile(path, dst / path.name)
    if not shutil.which("patch"):
        raise SystemExit("需要 GNU patch。Ubuntu 或 WSL 可用 sudo apt install patch 安装。")
    subprocess.run(["patch", "-s", "--batch", "--fuzz=0", "-p1", "-i", str(scratch / patch)],
                   cwd=deploy, check=True)
    sys.path[:0] = [str(scratch / "codes"), str(deploy)]
    return sha256((deploy / "client/execution.py").read_bytes()).hexdigest()


def run_cases(scratch: Path, dst: Path, names: tuple[str, ...]) -> list[dict]:
    """Run the existing in-memory fixture in its own interpreter."""
    dst.mkdir()
    worker = scratch / "codes/tests/test_field_owner.py"
    result = subprocess.run([sys.executable, "-I", "-B", str(worker), str(dst), *names],
                            cwd=scratch / "pi05_deploy", stdout=subprocess.PIPE,
                            text=True, check=True, timeout=90)
    return json.loads(result.stdout)


def rehearse(scratch: Path, out: Path, replay: bool) -> dict:
    controller = prepare(scratch)
    from pinexp.design import load_json, require
    from pinexp.v3 import field_fit, flow, rounds, session
    from tests.test_v3_contact import PROTOCOL

    run = out / "run"
    if not replay:
        out.mkdir(parents=True, exist_ok=False)
        cases = run_cases(scratch, run, CASES)
        edge, = run_cases(scratch, out / "boundary", ("edge",))
        session.save(out / "cases.json", dict(synthetic=True, hardware=False,
                     controller=controller, cases=cases, edge=edge))
    record = load_json(out / "cases.json")
    cases, edge = record["cases"], record["edge"]
    require(record["controller"] == controller and record["synthetic"] is True
            and record["hardware"] is False, "wrong demonstration source")
    require(tuple(r["case"] for r in cases) == CASES and edge["case"] == "edge"
            and all(r["synthetic"] is True for r in [*cases, edge]), "incorrect case set")
    require(edge["retained"] == 0 and edge["discarded"] == 50 and edge["gripper"] == [101, 1],
            "first-point close not retired")
    require([r["interrupted"] for r in cases] == [False, False] + [True] * 7,
            "unexpected interruption status")
    cfg = load_json(run / "ok/config.json")
    require(cfg["synthetic"] is True, "expected synthetic protocol")
    edge_root = out / "boundary/edge"
    field_fit.verify_run(edge_root / "front", edge_root / "inputs", cfg)
    if not replay:
        first = field_fit.fit(cfg, [run / "ok"])
        update = field_fit.fit(cfg, [run / "coupled"], previous=first)
        excluded = field_fit.fit(cfg, [run / name for name in CASES[2:]])
        for name, bundle in (("pilot", first), ("update", update), ("interrupted", excluded)):
            session.save(out / (name + ".json"), bundle)
    first, update, excluded = (load_json(out / (name + ".json"))
                               for name in ("pilot", "update", "interrupted"))
    parent, child = field_fit.replay(first), field_fit.replay(update)
    require(parent["version"] == load_json(run / "ok/fit.json")["snapshot"]["version"]
            and child["version"] == load_json(run / "coupled/fit.json")["snapshot"]["version"]
            and child["parent"] == parent["version"], "changed training")
    require(field_fit.replay(excluded) is None, "interrupted trial entered training")
    linked = flow.join(run / "coupled/front", parent, run / "coupled/rear", PROTOCOL)
    require(linked == load_json(run / "coupled/rear/joined.json") and linked["actual"] == ["advance"],
            "changed simulated handoff")
    report = dict(synthetic=True, hardware=False, field_episodes=0, posterior=linked["actual"],
                  pilot=rounds.summary(first["rounds"]), update=rounds.summary(update["rounds"]),
                  excluded=rounds.summary(excluded["rounds"]))
    require(report["pilot"]["total_steps"] == 3 and report["update"]["total_steps"] == 6
            and report["excluded"]["submitted"] == 7 and report["excluded"]["accepted"] == 0,
            "unexpected synthetic training counts")
    if replay:
        require(report == load_json(out / "summary.json"), "changed demo summary")
    else:
        session.save(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--out", type=Path, help="保存至全新的演练目录")
    target.add_argument("--replay", type=Path, help="原地复核 --out 生成的记录")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("请使用普通 Python 模式，以保留全部演练断言。")
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    with TemporaryDirectory(prefix="rm75-demo-") as tmp:
        scratch = Path(tmp).resolve()
        out = (args.replay or args.out or scratch / "results").resolve()
        if "bench" in out.parts or (args.out and out.exists()) or (args.replay and not out.is_dir()):
            parser.error("请为 --out 使用全新目录，或为 --replay 提供原演练目录。禁止使用 bench 目录。")
        report = rehearse(scratch, out, args.replay is not None)
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
