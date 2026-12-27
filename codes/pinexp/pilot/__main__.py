"""以腕部和左右相机复核已结束的试次。仅读取本地记录。"""
import argparse
import sqlite3
import sys
from pathlib import Path
from .files import DEFAULT, Trial, audit
from .review import review


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    cmds = arg.add_subparsers(dest="cmd",required=True)
    cmds.add_parser("check", help="read-only local inventory")
    for name, help_text in (("review", "核对三路录像、反馈及日志，先复看腕部画面"),
                            ("sync", "可选，仅供已有额外手机原片的试次对时")):
        sub = cmds.add_parser(name, help=help_text)
        sub.add_argument("episode")
        sub.add_argument("--root", type=Path, default=DEFAULT)
    sub.add_argument("--camera", choices=audit.CAMERAS, default="left_camera")
    sub.add_argument("--port", type=int, default=8792)
    args = arg.parse_args()
    if args.cmd == "check":
        from .preflight import check
        return check()
    trial=Trial(args.root,args.episode)
    if args.cmd=="sync":
        from .sync import serve
        serve(trial,args.camera,args.port)
        return 0
    folder, info = review(trial)
    print("已保存",folder/"index.html")
    for msg in info["issues"]+info["notes"]:
        print("待核对",msg)
    print("仅检查记录。未评定抓拔结果，未写入训练。")
    return 2 if info["status"]=="review" else 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, sqlite3.Error, ImportError) as exc:
        sys.exit(f"无法复核，请检查文件或环境。{exc}")
