"""Replay one fixed observation on a Linux GPU. No server, network client or hardware."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np

from cloud import serve_pi05 as server
from shared.checkpoints import CHECKPOINTS, DEFAULT_STEP, selected_checkpoint
from shared.contract import validate_metadata


def predict(policy, observation, count, seed, synchronize):
    """Use normal production sampling for warmup and identical explicit noise for comparison."""
    wrapper = server.ContractPolicy(policy)
    for n in range(2):
        wrapper.infer({**observation, "request_id": f"offline-warmup-{n}"})
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((count, 50, 32), dtype=np.float32)
    actions, elapsed = [], []
    for sample in noise:
        inputs = server.validate_observation(observation)
        synchronize()
        start = time.perf_counter()
        result = policy.infer(inputs, noise=sample.copy())
        synchronize()
        elapsed.append((time.perf_counter() - start) * 1000)
        actions.append(server.validate_actions(result["actions"]))
    return np.stack(actions), noise, elapsed


def replay(args):
    import fcntl  # Same Linux GPU lock as the managed service.

    project = args.project_root.resolve(strict=True)
    step = args.checkpoint_step
    selected = selected_checkpoint(step)
    checkpoint = selected.path_in(project).resolve(strict=True)
    server.assert_project(project)
    observation = server.load_warmup(args.observation)
    observation_hash = server.file_sha256(args.observation)
    lock_path = project / "outputs/pi05_deploy_gpu0.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("GPU in use by a managed inference process. No replay started.") from exc
        args.out.mkdir(parents=True, exist_ok=False)
        identity = server.validate_checkpoint(checkpoint, args.out, step)
        metadata = server.make_metadata(identity)
        validate_metadata(metadata, step)
        start = time.perf_counter()
        policy = server.load_policy(project, checkpoint)
        import torch
        torch.cuda.synchronize(0)
        load_s = time.perf_counter() - start
        actions, noise, times = predict(policy, observation, args.requests, args.seed,
                                        lambda: torch.cuda.synchronize(0))
        arrays = args.out / "predictions.npz"
        np.savez_compressed(arrays, actions=actions, noise=noise)
        report = {
            "status": "offline_gpu_replay", "hardware_tested": False, "robot_commands_sent": 0,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(), "metadata": metadata,
            "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "numpy": np.__version__,
            "observation_sha256": observation_hash, "prompt": observation["prompt"],
            "seed": args.seed, "requests": args.requests, "warmups_excluded": 2,
            "model_load_s": load_s, "inference_ms": times, "median_ms": float(np.median(times)),
            "action_shape": list(actions.shape), "predictions_sha256": server.file_sha256(arrays),
        }
        server.write_json(args.out / "report.json", report)
        return report


def read_result(folder):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["status"] != "offline_gpu_replay" or report["robot_commands_sent"] != 0:
        raise ValueError("Expected an offline GPU replay")
    step = report["metadata"]["checkpoint_step"]
    validate_metadata(report["metadata"], step)
    arrays = folder / "predictions.npz"
    if server.file_sha256(arrays) != report["predictions_sha256"]:
        raise ValueError("Replay file hash mismatch")
    with np.load(arrays, allow_pickle=False) as archive:
        actions, noise = archive["actions"], archive["noise"]
    n = report["requests"]
    if n <= 0 or actions.shape != (n, 50, 13) or noise.shape != (n, 50, 32) or not np.isfinite(noise).all():
        raise ValueError("Unexpected prediction archive")
    for a in actions:
        server.validate_actions(a)
    return report, actions, noise


def compare(first, second):
    left, a, na = read_result(first)
    right, b, nb = read_result(second)
    if left["observation_sha256"] != right["observation_sha256"] or not np.array_equal(na, nb):
        raise ValueError("Comparison requires identical observation and sampling noise")
    difference = np.abs(a.astype(np.float64) - b)
    return {
        "status": "paired_prediction_difference", "requests_per_model": len(a),
        "observation_sha256": left["observation_sha256"],
        "steps": [r["metadata"]["checkpoint_step"] for r in (left, right)],
        "median_inference_ms": [r["median_ms"] for r in (left, right)],
        "mean_absolute_joint_difference_deg": difference[:, :, :7].mean(axis=(0, 1)).tolist(),
        "mean_absolute_gripper_difference_native": float(difference[:, :, 7].mean()),
        "ground_truth_or_task_success_available": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--project-root", type=Path, default=Path("/root/autodl-tmp/pi_real"))
    run.add_argument("--checkpoint-step", type=int, choices=tuple(CHECKPOINTS), default=DEFAULT_STEP)
    run.add_argument("--observation", type=Path, default=Path(__file__).resolve().parents[1] / "fixtures/replay_224.npz")
    run.add_argument("--requests", type=int, default=5)
    run.add_argument("--seed", type=int, default=1215)
    run.add_argument("--out", type=Path, required=True)
    diff = commands.add_parser("compare")
    diff.add_argument("first", type=Path)
    diff.add_argument("second", type=Path)
    diff.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.requests < 1 or args.seed < 0:
            parser.error("Use a positive --requests and a nonnegative --seed")
        result = replay(args)
    else:
        result = compare(args.first, args.second)
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
