"""One CLI with isolated protocol, collection, analysis and model commands."""
import argparse
import json
import sqlite3

from . import control, demo, evidence, event_eval, ledger, policy, report, stats, trials, vision
from .design import load_json


def emit(data):
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))


def run(args):
    cmd = args.cmd
    if cmd == "demo":
        return emit(demo.demo(args.out))
    if cmd == "register":
        return emit(ledger.register(args.study, load_json(args.config),
                                    load_json(args.model) if args.model else None,
                                    previous=args.previous,
                                    network=vision.load_model(args.vision) if args.vision else None))
    data = load_json(args.data) if hasattr(args, "data") else None
    with ledger.study(args.study, write=hasattr(args, "data")) as book:
        if cmd == "progress":
            result = list(book.progress())
        elif cmd == "ballots":
            result = report.ballots(book)
        elif cmd == "report":
            result = report.summarize(book, draws=args.draws, out=args.out)
        elif cmd == "start":
            result = trials.start(book, data)
        elif cmd == "witness":
            result = trials.witness(book, args.blind, data)
        elif cmd == "show":
            result = book.lookup(args.trial)
        else:
            result = getattr(trials, cmd)(book, args.trial, data)
    emit(result)  # Only expose assignment after the transaction has committed.


def parser():
    p = argparse.ArgumentParser(prog="pinexp", description="地面台架实验。不会连接机器人。")
    sub = p.add_subparsers(required=True, dest="cmd")
    commands = dict(demo="纯合成 E1 至 E7 演练", register="冻结实验设计和模型，生成随机区组",
                    progress="查询各区组名额，不揭示策略顺序", start="登记一次真实启动，返回随机分配",
                    contact="完整任务首次接触后的高层决策", feedback="记录检查或等时等待的真实反馈",
                    finish="结束一次采集，保留失败和协议偏离", ballots="输出不含分组的待核验清单",
                    witness="按盲号追加独立核验", show="协调员查看单次试验", report="统计并可选导出")
    for cmd, text in commands.items():
        q = sub.add_parser(cmd, help=text)
        q.set_defaults(func=run)
        if cmd != "demo":
            q.add_argument("--study", required=True)
        if cmd == "register":
            q.add_argument("--config", required=True)
            q.add_argument("--model")
            q.add_argument("--previous", action="append", default=[],
                           help="排除先前已关闭的试次库，可多次指定")
            q.add_argument("--vision", help="锁定视觉 checkpoint 并排除开发批次")
        if cmd in ("start", "contact", "feedback", "finish", "witness"):
            q.add_argument("--data", required=True, help="JSON 文件")
        if cmd in ("contact", "feedback", "finish", "show"):
            q.add_argument("--trial", required=True)
        if cmd == "witness":
            q.add_argument("--blind", required=True)
        if cmd in ("demo", "report"):
            q.add_argument("--out", required=cmd == "demo")
        if cmd == "report":
            q.add_argument("--draws", type=int, default=2000)
    for module in (evidence, policy, stats, vision, control, event_eval):
        module.add_commands(sub)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        p.error(str(exc))
