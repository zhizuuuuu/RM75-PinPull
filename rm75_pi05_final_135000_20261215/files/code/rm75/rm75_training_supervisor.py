#!/usr/bin/env python3
"""Cloud-owned RM75 process supervisor. No ML libraries or GPU use here."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import uuid


DEFAULT_ROOT = "/root/autodl-tmp/pi_real"
TRAINER_OPTIONS = (
    "micro_batch_size", "num_train_steps", "validation_interval",
    "validation_samples_per_episode", "validation_max_episodes_per_task",
    "stop_after_step",
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def valid_name(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value):
        raise argparse.ArgumentTypeError("实验名只能包含字母、数字、下划线、点和横线，且以字母或数字开头")
    return value


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须为正整数")
    return number


def add_training_arguments(parser):
    parser.add_argument("--exp-name", type=valid_name, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continuation-plan", help="Explicit continuation plan; selects the separate continuation trainer")
    for option in TRAINER_OPTIONS:
        parser.add_argument("--" + option.replace("_", "-"), type=positive_int)


def read_json(path):
    try:
        if Path(path).stat().st_size > 4 * 1024**2:
            return {}
        result = json.loads(Path(path).read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def process_identity(pid):
    """Include kernel boot and process start tick; PID existence alone is unsafe."""
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return {
            "pid": int(pid),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "start_ticks": int(fields[19]),
            "state": fields[0],
        }
    except (OSError, ValueError, IndexError):
        return None


def identity_alive(identity):
    if not isinstance(identity, dict) or not identity.get("pid"):
        return False
    actual = process_identity(identity["pid"])
    return bool(actual and actual["state"] not in {"Z", "X"} and all(
        actual[key] == identity.get(key) for key in ("pid", "boot_id", "start_ticks")
    ))


def tail_text(path, lines=40, max_bytes=256 * 1024):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - max_bytes))
            result = stream.read().decode("utf-8", errors="replace").splitlines()
        return "\n".join(result[-lines:])
    except OSError:
        return ""


def trainer_arguments(args):
    result = ["--exp-name", args.exp_name]
    if args.resume:
        result.append("--resume")
    if getattr(args, "continuation_plan", None):
        result.extend(["--continuation-plan", str(args.continuation_plan)])
    for key in TRAINER_OPTIONS:
        value = getattr(args, key, None)
        if value is not None:
            result.extend(["--" + key.replace("_", "-"), str(value)])
    return result


def selected_trainer(root, exp_name, continuation_plan=None):
    """Choose a known entrypoint by plan schema; ordinary runs stay unchanged."""
    if continuation_plan:
        path = Path(continuation_plan).expanduser()
        if not path.is_absolute():
            path = root / path
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(f"缺少续训计划或计划是符号链接：{path}")
        plan = read_json(path)
        entrypoints = {
            "rm75_continuation_v1": "train_rm75_continued.py",
            "rm75_fast_continuation_v1": "train_rm75_fast.py",
        }
        if plan.get("schema") not in entrypoints or plan.get("exp_name") != exp_name:
            raise RuntimeError("续训计划格式或实验名不匹配")
        script = entrypoints[plan["schema"]]
    else:
        script = "train_rm75_managed.py"
    if not (root / "scripts" / script).is_file():
        raise RuntimeError(f"缺少运行文件：{root / 'scripts' / script}")
    return script


def submit(args):
    root = Path(args.root).expanduser().resolve(strict=True)
    script = selected_trainer(root, args.exp_name, getattr(args, "continuation_plan", None))
    for required in (root / "env_pi.sh",):
        if not required.is_file():
            raise RuntimeError(f"缺少运行文件：{required}")
    jobs = root / "outputs/rm75_training"
    jobs.mkdir(parents=True, exist_ok=True)
    with (jobs / "submission.lock").open("a+") as submission_lock:
        fcntl.flock(submission_lock, fcntl.LOCK_EX)
        run = jobs / args.exp_name
        if run.is_symlink():
            raise RuntimeError("实验输出目录不能是符号链接")
        previous = read_json(run / "supervisor.json")
        if any(identity_alive(previous.get(key)) for key in ("supervisor_process", "trainer_process")):
            raise RuntimeError("此实验仍有存活进程，拒绝重复提交")
        # Refuse other managed training as well. The trainer independently holds
        # the shared GPU acceptance lock, including for unmanaged commands.
        for metadata in jobs.glob("*/supervisor.json"):
            current = read_json(metadata)
            if any(identity_alive(current.get(key)) for key in ("supervisor_process", "trainer_process")):
                raise RuntimeError(f"已有训练在运行：{metadata.parent.name}")
        checkpoints = root / "checkpoints/pi05_rm75_multitask" / args.exp_name
        existed = run.exists() and any(run.iterdir())
        if not args.resume and (existed or checkpoints.exists()):
            raise RuntimeError("实验已有输出或检查点；不会覆盖。继续此实验请显式加 --resume")
        if args.resume and not existed:
            raise RuntimeError("找不到此实验的运行记录，不能 resume")
        attempt_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
        attempt = run / "attempts" / attempt_id
        attempt.mkdir(parents=True, exist_ok=False)
        if previous:
            atomic_json(attempt / "previous_supervisor.json", previous)
        request = {
            "schema": "rm75_training_request_v1", "attempt_id": attempt_id,
            "root": str(root), "exp_name": args.exp_name,
            "trainer_script": script,
            "trainer_arguments": trainer_arguments(args), "submitted_at_utc": utc_now(),
            "python": sys.executable,
        }
        request_path = attempt / "request.json"
        atomic_json(request_path, request)
        with (run / "supervisor.log").open("ab", buffering=0) as output:
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "run", "--request", str(request_path)],
                cwd=root, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True,
            )
        # Only wait for the supervisor launch receipt, never for training.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            metadata = read_json(run / "supervisor.json")
            if metadata.get("attempt_id") == attempt_id:
                atomic_json(jobs / "active_run.json", {
                    "exp_name": args.exp_name, "attempt_id": attempt_id,
                    "output_dir": str(run), "submitted_at_utc": request["submitted_at_utc"],
                })
                return metadata
            if process.poll() is not None:
                raise RuntimeError("监督进程启动失败：\n" + tail_text(run / "supervisor.log"))
            time.sleep(0.1)
        # Do not kill a potentially valid detached training run on receipt delay.
        atomic_json(jobs / "active_run.json", {
            "exp_name": args.exp_name, "attempt_id": attempt_id,
            "output_dir": str(run), "submitted_at_utc": request["submitted_at_utc"],
        })
        return {"state": "launch_receipt_pending", "exp_name": args.exp_name,
                "attempt_id": attempt_id, "output_dir": str(run),
                "supervisor_process": process_identity(process.pid)}


def supervise(request_path):
    request = read_json(request_path)
    if request.get("schema") != "rm75_training_request_v1":
        raise RuntimeError("无效的监督器请求")
    root = Path(request["root"]).resolve(strict=True)
    name = valid_name(request["exp_name"])
    run = root / "outputs/rm75_training" / name
    attempt_id = request["attempt_id"]
    if not re.fullmatch(r"[A-Za-z0-9_]+", attempt_id):
        raise RuntimeError("无效的启动编号")
    if Path(request_path).resolve() != run / "attempts" / attempt_id / "request.json":
        raise RuntimeError("请求路径与实验不匹配")
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    trainer_args = parser.parse_args(request["trainer_arguments"])
    if trainer_args.exp_name != name:
        raise RuntimeError("请求中的训练实验名不匹配")
    script = selected_trainer(root, name, trainer_args.continuation_plan)
    if request.get("trainer_script", "train_rm75_managed.py") != script:
        raise RuntimeError("请求的训练入口与续训计划不匹配")
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with (run / "supervisor.lock").open("a+") as lock:
        # This is a process-management lock, NOT the trainer's shared GPU lock.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata = {
            "schema": "rm75_training_supervisor_v1", "exp_name": name,
            "attempt_id": attempt_id, "state": "starting", "output_dir": str(run),
            "submitted_at_utc": request["submitted_at_utc"], "started_at_utc": utc_now(),
            "supervisor_process": process_identity(os.getpid()), "trainer_process": None,
            "trainer_arguments": request["trainer_arguments"],
            "trainer_script": script,
            "log_path": str(run / "train.log"), "exit_code": None,
        }

        def persist():
            metadata["heartbeat_at_utc"] = utc_now()
            atomic_json(run / "supervisor.json", metadata)

        persist()
        child = None
        try:
            command = [
                "/bin/bash", "-c",
                'source "$1" && shift && export PYTHONUNBUFFERED=1 && exec "$@"',
                "rm75-training", str(root / "env_pi.sh"), request["python"], "-u",
                str(root / "scripts" / script), *request["trainer_arguments"],
            ]
            environment = os.environ.copy()
            environment.update({"RM75_PROJECT_ROOT": str(root), "PYTHONUNBUFFERED": "1"})
            with (run / "train.log").open("ab", buffering=0) as output:
                output.write(("\n=== training attempt " + attempt_id + " " + utc_now() + " ===\n").encode())
                child = subprocess.Popen(
                    command, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True,
                )
                metadata.update(state="running", trainer_process=process_identity(child.pid))
                persist()
                while child.poll() is None:
                    time.sleep(2)
                    persist()
                metadata.update(state="finished" if child.returncode == 0 else "failed",
                                exit_code=child.returncode, ended_at_utc=utc_now(),
                                final_log_tail=tail_text(run / "train.log"))
                persist()
        except BaseException as error:
            metadata.update(state="supervisor_error", ended_at_utc=utc_now(), error=str(error),
                            final_log_tail=tail_text(run / "train.log"))
            if child is not None:
                metadata["exit_code"] = child.poll()
            persist()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description="RM75 云端独立训练监督器")
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("submit")
    start.add_argument("--root", default=DEFAULT_ROOT)
    add_training_arguments(start)
    run = commands.add_parser("run", help=argparse.SUPPRESS)
    run.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "submit":
            result = submit(args)
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            supervise(args.request)
        return 0
    except Exception as error:
        if args.action == "run":
            traceback.print_exc()
        else:
            print(f"提交失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
