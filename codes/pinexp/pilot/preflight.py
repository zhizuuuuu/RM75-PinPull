"""Quick read-only inventory. A successful check never authorizes hardware."""
from importlib.util import find_spec
import os
import shutil
import sys

from .files import CODES, DEFAULT, digest, read

DEPLOY = CODES.parent/"pi05_deploy"


def inventory(root=DEFAULT):
    root = root.resolve(strict=True)
    file = DEPLOY/"configs/deployment.json"
    cfg = read(file)
    tasks = read(DEPLOY/"configs/tasks.json")
    checks = {
        "python":sys.version_info[:2]>=(3,10),
        "checkpoint_135000":cfg["policy"]["checkpoint_step"]==135000,
        "preprocess":cfg["policy"]["preprocess"]=="openpi_resize_with_pad_224",
        "left_upper_task":tasks["pull_out_lu"]=="Pull out the pin from the upper left.",
        "three_video_streams":cfg["logging"]["video"]["enabled"] is True and
                 all(k in cfg["cameras"] for k in ("left_camera","hand_camera","right_camera")),
        "bench_folder_writable":root.is_dir() and os.access(root,os.W_OK),
        # PyAV and Pillow are used only by the optional phone pairing viewer.
        "decoder":bool(shutil.which("ffprobe")) and bool(find_spec("numpy")),
        "demo_separate":root != (CODES/"work/sim/20261215-03-field-demo").resolve(),
    }
    pending=[k for k,v in cfg["confirmations"].items() if v is not True]
    if cfg["confirmations"].get("autodl_inference") is not True and "autodl_inference" not in pending:
        pending.append("autodl_inference")
    return dict(checks=checks, config_sha256=digest(file), tasks_sha256=digest(DEPLOY/"configs/tasks.json"),
                space_gib=round(shutil.disk_usage(root).free/2**30,1),
                pending=pending,custom_thresholds=cfg["execution"].get("motion_thresholds_enabled"),
                existing_ledger=(root/"field.sqlite").exists(),
                recording_dirs=sum(f.is_dir() for f in (root/"raw").glob("*")),
                hardware_checked=False, live_inference_checked=False, permits_motion=False)


def check():
    data=inventory()
    for key, value in data["checks"].items():
        print("通过" if value else "需复查", key)
    print("工作区可用空间",data["space_gib"],"GiB。另查 Windows 宿主盘余量。")
    print("配置待核对项",", ".join(data["pending"]) or "无。仍需按实测复核。")
    print("自定义运动阈值", {True:"开启",False:"关闭"}.get(data["custom_thresholds"],"未知"))
    print("已存在采集目录数", data["recording_dirs"],"。不覆盖已有会话。")
    print("只读文件检查。没有检查硬件或在线推理，不授予运动许可。")
    return 0 if all(data["checks"].values()) else 1
