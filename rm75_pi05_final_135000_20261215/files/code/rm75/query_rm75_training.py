#!/usr/bin/env python3
"""On-demand RM75 cloud training control/status, using only Python stdlib."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from rm75_training_supervisor import (
    DEFAULT_ROOT, add_training_arguments, identity_alive, read_json,
    submit, tail_text, trainer_arguments, valid_name,
)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="按需提交、查询 RM75 云端训练；无需持续连接")
    parser.add_argument("--remote", help="SSH 别名，例如 autodl；不传则读取当前机器")
    parser.add_argument("--root", default=os.environ.get("RM75_REMOTE_ROOT", DEFAULT_ROOT))
    parser.add_argument("--remote-python", default=os.environ.get(
        "RM75_REMOTE_PYTHON", "/root/autodl-tmp/conda/envs/pi_real/bin/python"))
    commands = parser.add_subparsers(dest="action")
    start = commands.add_parser("submit", help="提交后立即断开，由云端独立运行")
    add_training_arguments(start)
    start.add_argument("--json", action="store_true")
    status = commands.add_parser("status", help="查看一次当前状态")
    status.add_argument("--exp-name", type=valid_name)
    status.add_argument("--json", action="store_true")
    logs = commands.add_parser("logs", help="读取最后若干行日志，不持续跟踪")
    logs.add_argument("--exp-name", type=valid_name)
    logs.add_argument("--lines", type=int, default=50)
    args = parser.parse_args(argv)
    if args.action is None:
        args.action, args.exp_name, args.json = "status", None, False
    if args.action == "logs" and not 1 <= args.lines <= 1000:
        parser.error("--lines 范围为 1 到 1000")
    return args


def remotely(args):
    if args.remote.startswith("-") or any(c.isspace() for c in args.remote):
        raise ValueError("无效 SSH 别名")
    command = [args.remote_python, str(Path(args.root) / "scripts/query_rm75_training.py"),
               "--root", args.root, args.action]
    if args.action == "submit":
        command.extend(trainer_arguments(args))
    elif args.exp_name:
        command.extend(["--exp-name", args.exp_name])
    if getattr(args, "json", False):
        command.append("--json")
    if args.action == "logs":
        command.extend(["--lines", str(args.lines)])
    result = subprocess.run([
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-o", "UpdateHostKeys=no", args.remote, shlex.join(command),
    ], stdin=subprocess.DEVNULL, check=False)
    return result.returncode


def selected_run(root, name):
    if name:
        return name
    pointer = read_json(root / "outputs/rm75_training/active_run.json")
    return valid_name(pointer["exp_name"]) if pointer.get("exp_name") else None


def training_status(root, name):
    disk_path = root if root.exists() else root.parent
    report = {"exp_name": name, "state": "not_found", "supervisor_alive": False,
              "trainer_alive": False, "progress": {}, "supervisor": {}}
    try:
        disk = shutil.disk_usage(disk_path)
        report.update(free_disk_bytes=disk.free, total_disk_bytes=disk.total)
    except OSError:
        pass
    if name is None:
        return report
    run = root / "outputs/rm75_training" / name
    supervisor = read_json(run / "supervisor.json")
    progress = read_json(run / "progress.json")
    checkpoints = read_json(run / "checkpoints.json")
    # The transactional store index describes committed checkpoints, including
    # when a save completed just before progress.json could be updated.
    if checkpoints:
        progress = dict(progress)
        latest_step = checkpoints.get("latest_step")
        # A continuation may still be running from its external source before
        # its first checkpoint. An empty new store must not erase that source.
        if latest_step is not None:
            for key in ("best_step", "best_score", "best_observed_step", "best_observed_score"):
                if key in checkpoints:
                    progress[key] = checkpoints[key]
            progress["latest_checkpoint"] = str(
                root / "checkpoints/pi05_rm75_multitask" / name / str(latest_step))
    supervisor_alive = identity_alive(supervisor.get("supervisor_process"))
    trainer_alive = identity_alive(supervisor.get("trainer_process"))
    report.update(output_dir=str(run), supervisor=supervisor, progress=progress,
                  checkpoints=checkpoints, supervisor_alive=supervisor_alive,
                  trainer_alive=trainer_alive)
    state = supervisor.get("state")
    if trainer_alive:
        report["state"] = "running" if supervisor_alive else "orphaned_running"
    elif supervisor_alive and state in {"starting", "running"}:
        report["state"] = "starting" if state == "starting" else "finalizing"
    elif state == "finished" and supervisor.get("exit_code") == 0:
        finished = progress.get("phase") in {"complete", "completed", "finished"}
        if progress.get("phase") == "acceptance_stopped":
            report["state"] = "integration_stopped"
        else:
            report["state"] = "completed" if finished else "finished_unconfirmed"
    elif state in {"failed", "supervisor_error"}:
        report["state"] = "failed"
    elif supervisor or progress:
        report["state"] = "interrupted"
    return report


def gib(value):
    return f"{value / 1024**3:.1f} GiB" if isinstance(value, (float, int)) else "未知"


def human_status(report):
    state_names = {
        "not_found": "尚无训练记录", "running": "运行中", "starting": "启动中",
        "finalizing": "训练进程已退出，监督器正在记录结果", "completed": "已完成",
        "finished_unconfirmed": "进程正常退出，但尚无训练完成标记", "failed": "失败",
        "interrupted": "进程已停止，运行记录未正常结束",
        "orphaned_running": "训练进程存活，但监督器已退出",
        "integration_stopped": "集成验收已按指定步数保存并停止，可显式 resume",
    }
    phases = {
        "initializing": "初始化", "loading": "加载模型", "baseline_validation": "基线验证",
        "loading_data": "加载数据", "loading_model": "加载模型",
        "training": "训练", "validating": "验证", "validation": "验证", "saving": "保存",
        "complete": "完成", "completed": "完成", "finished": "完成", "failed": "失败",
        "acceptance_stopped": "集成验收按计划停止",
    }
    progress, supervisor = report["progress"], report["supervisor"]
    print(f"实验：{report.get('exp_name') or '未提交'}")
    print(f"状态：{state_names[report['state']]}")
    if progress:
        step, total = progress.get("completed_step", 0), progress.get("total_steps")
        percent = f" ({step / total:.1%})" if isinstance(total, (int, float)) and total > 0 else ""
        print(f"进度：{step} / {total or '未知'}{percent}")
        phase = progress.get("phase", "未知")
        validation_stage = progress.get("validation_stage") if phase == "validating" else None
        stage_names = {"preparing_cache": "读取验证数据", "inference": "评估模型"}
        print(f"阶段：{stage_names.get(validation_stage, phases.get(phase, phase))}")
        loss, lr = progress.get("loss"), progress.get("learning_rate")
        if isinstance(loss, (float, int)):
            line = f"最近训练 loss：{loss:.6g}"
            if isinstance(lr, (float, int)):
                line += f"；学习率：{lr:.4g}"
            print(line)
        if progress.get("validation_samples_total"):
            sample_label = {"preparing_cache": "读取进度", "inference": "评估进度"}.get(validation_stage, "验证样本")
            print(f"{sample_label}：{progress.get('validation_samples_done', 0)} / {progress['validation_samples_total']}")
        if isinstance(progress.get("eta_seconds"), (float, int)) and report["trainer_alive"]:
            print(f"剩余训练计算时间估计：{progress['eta_seconds'] / 3600:.1f} 小时（不含额外验证和保存）")
        print(f"最新保存：{progress.get('latest_checkpoint') or '尚未保存'}")
        if progress.get("source_checkpoint"):
            print(f"续训起点：step {progress.get('source_step', '未知')}，{progress['source_checkpoint']}")
            baseline = progress.get("baseline_validation_score")
            if isinstance(baseline, (float, int)):
                print(f"原模型验证分数：{baseline:.6g}")
        best_step, best_score = progress.get("best_step"), progress.get("best_score")
        if progress.get('checkpoint_retention') == 'latest':
            print('保存策略：仅保留本轮最新模型；原30,000步模型单独保留')
            historical_step, historical_score = progress.get('best_observed_step'), progress.get('best_observed_score')
            if historical_step is not None and isinstance(historical_score, (int, float)):
                print(f'本轮历史最佳验证：step {historical_step}，分数 {historical_score:.6g}（不代表保留该权重）')
        elif best_step is not None:
            score = f"，验证分数 {best_score:.6g}" if isinstance(best_score, (int, float)) else ""
            print(f"最佳保存：step {best_step}{score}")
        else:
            print("最佳保存：尚未产生")
        updated = progress.get("updated_at_utc")
        if updated:
            print(f"最后更新（UTC）：{updated}")
    print("进程：训练" + ("存活" if report["trainer_alive"] else "未运行") +
          "，监督器" + ("存活" if report["supervisor_alive"] else "未运行"))
    print(f"云盘剩余：{gib(report.get('free_disk_bytes'))} / {gib(report.get('total_disk_bytes'))}")
    if supervisor.get("exit_code") is not None:
        print(f"退出码：{supervisor['exit_code']}")
    if supervisor.get("error"):
        print(f"错误：{supervisor['error']}")


def main(argv=None):
    args = parse_arguments(sys.argv[1:] if argv is None else argv)
    try:
        if args.remote:
            return remotely(args)
        root = Path(args.root).expanduser().resolve()
        if args.action == "submit":
            result = submit(args)
            if args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print(f"已提交：{result['exp_name']}\n云端独立运行，可关闭本机和 SSH。")
                print(f"日志：{root / 'outputs/rm75_training' / result['exp_name'] / 'train.log'}")
            return 0
        name = selected_run(root, args.exp_name)
        if args.action == "logs":
            if name is None:
                print("尚无训练记录。")
            else:
                print(tail_text(root / "outputs/rm75_training" / name / "train.log", args.lines) or "暂无训练日志。")
            return 0
        report = training_status(root, name)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            human_status(report)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"操作失败：{error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
