"""Run the portable checks in an isolated tree with the disabled example config."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SFT = Path("rm75_pi05_final_135000_20261215/files/code")
GROUPS = (
    ("codes", """
        tests.test_v3_front tests.test_v3_visual tests.test_v3_depth tests.test_v3_rgbd
        tests.test_v3_grip tests.test_v3_contact tests.test_v3_flow tests.test_v3_handeye
        tests.test_field_input tests.test_field_handoff tests.test_v3_transition.CutTests
        tests.test_bridge_commands tests.test_bridge_runtime tests.test_bridge_training
        tests.test_bridge_journal"""),
    ("codes", """
        rgbd_capture.test_capture rgbd_capture.test_store rgbd_capture.test_sync
        rgbd_capture.test_wrist pendant_capture.test_marked_feedback
        pendant_capture.test_marked_rig"""),
    ("codes", """
        front_capture.test_kinematics front_capture.test_controller front_capture.test_simulation
        front_capture.test_recorder front_capture.test_field front_capture.test_ui"""),
    ("pi05_deploy", """
        tests.test_protocol tests.test_windows_camera_identity tests.test_cloud
        tests.test_raw_upload tests.test_joint_alignment tests.test_joint_feedback
        tests.test_gripper_schedule tests.test_control_timing tests.test_windows_helpers
        tests.test_hardware"""),
    (SFT / "scripts", "test_rm75_contract"),
)


def prepare(dst: Path) -> None:
    # Whitelist source directories, including on machines with a full field archive.
    dirs = (
        "codes/tests", "codes/pinexp", "codes/jog_capture_v2", "codes/teleop_capture",
        "codes/pendant_capture", "codes/front_capture", "codes/rgbd_capture", "pi05_deploy/client",
        "pi05_deploy/cloud", "pi05_deploy/scripts", "pi05_deploy/tests",
        "pi05_deploy/shared",
    )
    for rel in dirs:
        for src in (ROOT / rel).rglob("*"):
            if src.suffix not in {".py", ".patch", ".sh", ".ps1"} or not src.is_file():
                continue
            dest = dst / src.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    for name in ("run_client.py", "configs/tasks.json", "configs/deployment.json.example"):
        src = ROOT / "pi05_deploy" / name
        dest = dst / "pi05_deploy" / name
        if name.endswith(".example"):
            if any(json.loads(src.read_bytes())["confirmations"].values()):
                raise ValueError("示例配置含现场确认，已停止离线检查")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            dest = dest.with_suffix("")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    subprocess.run([sys.executable, "-B", str(ROOT / "tools/prepare_sft.py"),
                    "--out", str(dst / SFT)], check=True)


def main() -> None:
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("请关闭 Python 优化模式，以保留测试断言。")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    with TemporaryDirectory(prefix="rm75-offline-") as tmp:
        dst = Path(tmp)
        prepare(dst)
        for folder, cases in GROUPS:
            print(f"\n[{folder}] {cases.split()[0]}", flush=True)
            result = subprocess.run([sys.executable, "-B", "-m", "unittest", *cases.split()],
                                    cwd=dst / folder, env=env, stdout=subprocess.PIPE, text=True)
            if result.returncode:
                print(result.stdout)
                result.check_returncode()


if __name__ == "__main__":
    main()
