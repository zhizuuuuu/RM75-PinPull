#!/usr/bin/env python3
"""Check OpenPI dependencies without loading weights or a full policy.

Each check runs in a fresh process to limit memory use in AutoDL no-GPU mode.
Run again with --require-gpu after starting the A800 instance normally.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback


CHECKS = ("versions", "runtime_imports", "transformers_patches", "lerobot", "video", "gpu")
RESULT_PREFIX = "OPENPI_CHECK_JSON="


def run_check(name: str) -> dict:
    if name == "versions":
        expected = {
            "torch": "2.7.1",
            "torchvision": "0.22.1",
            "transformers": "4.53.2",
            "numpy": "1.26.4",
            "jax": "0.5.3",
            "jaxlib": "0.5.3",
            "flax": "0.10.2",
            "orbax-checkpoint": "0.11.13",
            "torchcodec": "0.4.0",
        }
        versions = {key: importlib.metadata.version(key) for key in expected}
        for key, wanted in expected.items():
            if versions[key].split("+")[0] != wanted:
                raise RuntimeError(f"{key}: expected {wanted}, found {versions[key]}")
        if sys.version_info[:2] != (3, 11):
            raise RuntimeError(f"Expected Python 3.11, found {sys.version}")
        versions["python"] = sys.version.split()[0]
        for package in ("openpi", "openpi-client", "lerobot", "safetensors", "pyarrow", "datasets"):
            versions[package] = importlib.metadata.version(package)
        return {"status": "passed", "versions": versions}

    if name == "runtime_imports":
        modules = (
            "torch", "torchvision", "jax", "flax", "orbax.checkpoint",
            "safetensors.torch", "cv2", "openpi", "openpi_client",
            "openpi.models_pytorch.pi0_pytorch",
        )
        paths = {}
        for name in modules:
            module = importlib.import_module(name)
            paths[name] = getattr(module, "__file__", None)
        import jax
        devices = [str(device) for device in jax.devices()]
        return {"status": "passed", "module_paths": paths, "jax_devices": devices}

    if name == "transformers_patches":
        import openpi
        import transformers
        from transformers.models.siglip import check

        if not check.check_whether_transformers_replace_is_installed_correctly():
            raise RuntimeError("OpenPI Transformers patch check failed")
        source = Path(openpi.__file__).parent / "models_pytorch" / "transformers_replace"
        target = Path(transformers.__file__).parent
        files = sorted(source.rglob("*.py"))
        if not files:
            raise RuntimeError(f"Missing official patch source files: {source}")
        hashes = {}
        for file in files:
            relative = file.relative_to(source)
            actual = target / relative
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            if not actual.is_file() or hashlib.sha256(actual.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Patch content mismatch: {actual}")
            hashes[str(relative)] = digest
        return {"status": "passed", "patched_files_sha256": hashes}

    if name == "lerobot":
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
        import openpi.training.data_loader

        return {
            "status": "passed",
            "dataset_class": f"{LeRobotDataset.__module__}.{LeRobotDataset.__name__}",
            "metadata_class": LeRobotDatasetMetadata.__name__,
            "openpi_loader": openpi.training.data_loader.__file__,
            "real_dataset_loaded": False,
        }

    if name == "video":
        import torch
        from torchcodec.decoders import VideoDecoder

        with tempfile.TemporaryDirectory(prefix="openpi-video-check-") as directory:
            video = Path(directory) / "red_mpeg4.mp4"
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "lavfi", "-i", "color=c=red:s=64x48:r=30",
                "-frames:v", "6", "-c:v", "mpeg4", "-pix_fmt", "yuv420p",
                "-threads", "1", str(video),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
            decoder = VideoDecoder(video, dimension_order="NCHW", num_ffmpeg_threads=1)
            frames = decoder[:]
            if list(frames.shape) != [6, 3, 48, 64] or frames.dtype != torch.uint8:
                raise RuntimeError(f"Unexpected decoded shape/dtype: {frames.shape}, {frames.dtype}")
            means = frames.float().mean(dim=(0, 2, 3)).tolist()
            if not (means[0] > 200 and means[1] < 30 and means[2] < 30):
                raise RuntimeError(f"Decoded RGB colors are unexpected: {means}")
            return {
                "status": "passed", "codec": "mpeg4", "container": "mp4",
                "frames_shape": list(frames.shape), "mean_rgb": means,
                "source": "generated six-frame fixture; real RM75 videos not checked",
            }

    if name == "gpu":
        import torch

        if not torch.cuda.is_available():
            return {"status": "pending", "reason": "CUDA device unavailable; rerun with --require-gpu after GPU startup"}
        device = torch.cuda.get_device_name(0)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError(f"GPU does not support bfloat16: {device}")
        value = torch.ones(64, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        loss = (value @ value.T).float().mean()
        loss.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(loss).item() or not torch.isfinite(value.grad).all().item():
            raise RuntimeError("Nonfinite GPU forward/backward result")
        return {
            "status": "passed", "device": device, "torch_cuda": torch.version.cuda,
            "bfloat16_forward_backward": True, "full_model_tested": False,
        }

    raise ValueError(name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--single-check", choices=CHECKS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.single_check:
        try:
            result = run_check(args.single_check)
        except Exception:
            result = {"status": "failed", "error": traceback.format_exc()}
        print(RESULT_PREFIX + json.dumps(result))
        return int(result["status"] == "failed")
    if args.output is None:
        parser.error("--output is required")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable,
        "gpu_required": args.require_gpu,
        "checks": {},
        "scope": "Environment checks only; no pretrained weights, RM75 data, or full model loaded",
    }
    environment = os.environ.copy()
    environment.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    environment.setdefault("JAX_PLATFORMS", "cpu")
    for name in CHECKS:
        started = time.monotonic()
        try:
            process = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--single-check", name],
                capture_output=True, text=True, env=environment, timeout=180,
            )
            lines = [line for line in process.stdout.splitlines() if line.startswith(RESULT_PREFIX)]
            result = json.loads(lines[-1][len(RESULT_PREFIX):]) if lines else {
                "status": "failed", "error": "Check exited without a result",
            }
            if process.returncode and result["status"] != "failed":
                result = {"status": "failed", "error": "Check returned nonzero", "child_result": result}
            result["returncode"] = process.returncode
            if process.stderr:
                result["stderr_tail"] = process.stderr[-6000:]
        except subprocess.TimeoutExpired:
            result = {"status": "failed", "error": "Check exceeded 180 seconds"}
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        report["checks"][name] = result
        output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{name}: {result['status']}", flush=True)
    report["cpu_checks_passed"] = all(report["checks"][name]["status"] == "passed" for name in CHECKS if name != "gpu")
    report["gpu_status"] = report["checks"]["gpu"]["status"]
    passed = report["cpu_checks_passed"] and report["gpu_status"] != "failed"
    if args.require_gpu:
        passed = passed and report["gpu_status"] == "passed"
    report["requested_checks_passed"] = passed
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Report: {output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
