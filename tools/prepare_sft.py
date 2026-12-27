"""Restore the 135000 snapshot's source layout only. Never load model weights."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "rm75_pi05_final_135000_20261215/files"


def prepare(project: Path) -> None:
    from cloud.serve_pi05 import assert_project

    project = project.resolve()
    if "bench" in project.parts or project.is_relative_to(ARCHIVE):
        raise ValueError("请使用归档及现场数据目录之外的全新目录。")
    project.mkdir(exist_ok=False, parents=True)
    for src, name in (("rm75", "scripts"), ("openpi", "openpi")):
        shutil.copytree(ARCHIVE / "code" / src, project / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".venv*", ".git"))
    config = project / "configs/rm75_pi05"
    config.mkdir(parents=True)
    for name in ("fast_continue_30000_to_135000_save27k.json", "norm_stats.json", "split_manifest.json"):
        shutil.copyfile(ARCHIVE / "config" / name, config / name)
    assets = project / "assets/pi05_rm75_multitask/rm75"
    assets.mkdir(parents=True)
    shutil.copyfile(config / "norm_stats.json", assets / "norm_stats.json")
    assert_project(project)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New source-only directory")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "pi05_deploy"))
    if args.out.exists():
        parser.error("目录已存在，请使用全新目录。")
    prepare(args.out)
    print("SFT 源码、配置和四个任务的指令核对通过。未加载权重或启动服务。")
    print(args.out.resolve())
