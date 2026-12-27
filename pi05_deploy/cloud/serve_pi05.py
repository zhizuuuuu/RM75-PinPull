#!/usr/bin/env python3
"""Serve the selected RM75 checkpoint, after a real offline observation warmup.

This entry point never imports robot or camera drivers. It intentionally uses the
training project's pinned OpenPI installation, and has no base-policy fallback.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import socket
import sys
import time
from typing import Any
import uuid

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.checkpoints import CHECKPOINTS, DEFAULT_STEP, MODEL_BYTES, NORMS_SHA256, selected_checkpoint


MODEL_SHA256 = selected_checkpoint(DEFAULT_STEP).model_sha256
CAMERA_KEYS = (
    "observation.images.left_camera",
    "observation.images.hand_camera",
    "observation.images.right_camera",
)
ZERO_STATE_INDICES = tuple(range(8, 13)) + tuple(range(33, 44)) + tuple(range(45, 56))
TASK_PROMPTS = {
    "pull_out_ld": "Pull out the pin from the lower left.",
    "pull_out_lu": "Pull out the pin from the upper left.",
    "pull_out_rd": "Pull out the pin from the lower right.",
    "pull_out_ru": "Pull out the pin from the upper right.",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()), "device": stat.st_dev, "inode": stat.st_ino,
        "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
    }


def verified_hash(path: Path, expected: str, cache_path: Path) -> str:
    """Cache a full hash only while the same local file identity remains intact."""
    identity = file_identity(path)
    if cache_path.is_file():
        try:
            previous = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if previous.get("file") == identity and previous.get("sha256") == expected:
            return "cached_full_sha256"
    actual = file_sha256(path)
    if file_identity(path) != identity:
        raise RuntimeError("Checkpoint changed while its hash was being checked")
    if actual != expected:
        raise ValueError(f"Selected model SHA256 mismatch: {path}")
    write_json(cache_path, {"file": identity, "sha256": actual, "verified_at_utc": utc_now()})
    return "full_sha256"


def validate_manifest(manifest_path: Path, checkpoint_step: int) -> dict[str, Any]:
    selected = selected_checkpoint(checkpoint_step)
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != selected.manifest_sha256:
        raise ValueError(f"Step {checkpoint_step} checkpoint manifest SHA256 mismatch")
    manifest = json.loads(raw)
    if manifest.get("status") != "complete" or manifest.get("step") != checkpoint_step:
        raise ValueError(f"This deployment requires the completed step {checkpoint_step} checkpoint")
    for name, expected in (("model.safetensors", selected.model_sha256),
                           ("assets/rm75/norm_stats.json", NORMS_SHA256)):
        if manifest.get("files", {}).get(name, {}).get("sha256") != expected:
            raise ValueError(f"Final checkpoint manifest does not match {name}")
    return manifest


def validate_checkpoint(checkpoint: Path, runtime: Path, checkpoint_step: int = DEFAULT_STEP) -> dict[str, Any]:
    checkpoint = checkpoint.resolve(strict=True)
    selected = selected_checkpoint(checkpoint_step)
    manifest = validate_manifest(checkpoint / ".rm75_checkpoint.json", checkpoint_step)
    for name in ("model.safetensors", "assets/rm75/norm_stats.json"):
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size != manifest["files"][name]["bytes"]:
            raise ValueError(f"Checkpoint size mismatch: {name}")
    model_path = checkpoint / "model.safetensors"
    if model_path.stat().st_size != MODEL_BYTES:
        raise ValueError("Unexpected final model size")
    norms_path = checkpoint / "assets/rm75/norm_stats.json"
    if file_sha256(norms_path) != NORMS_SHA256:
        raise ValueError("Normalization differs from the selected checkpoint")
    norms = json.loads(norms_path.read_text(encoding="utf-8"))["norm_stats"]
    for name, dimension in (("state", 29), ("actions", 13)):
        values = norms.get(name)
        if not isinstance(values, dict):
            raise ValueError(f"Missing normalization group: {name}")
        for field in ("mean", "std", "q01", "q99"):
            array = np.asarray(values.get(field), dtype=np.float64)
            if array.shape != (dimension,) or not np.isfinite(array).all():
                raise ValueError(f"Invalid {name}.{field} normalization shape or values")
    verification = verified_hash(model_path, selected.model_sha256, runtime / "model_hash_cache.json")
    return {"checkpoint": str(checkpoint), **selected.identity(), "hash_verification": verification}


def validate_observation(observation: Any) -> dict[str, Any]:
    if not isinstance(observation, dict):
        raise ValueError("Observation must be a mapping")
    state = np.asarray(observation.get("observation.state"), dtype=np.float32)
    if state.shape != (56,) or not np.isfinite(state).all():
        raise ValueError("observation.state must contain 56 finite raw SDK values")
    if np.any(state[list(ZERO_STATE_INDICES)] != 0):
        raise ValueError("A state channel discarded during training is now nonzero")
    prompt = observation.get("prompt")
    if not isinstance(prompt, str) or prompt not in TASK_PROMPTS.values():
        raise ValueError("prompt must exactly match one of the four training task instructions")
    result = {"observation.state": state.copy(), "prompt": prompt}
    for key in CAMERA_KEYS:
        image = np.asarray(observation.get(key))
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"{key} must be uint8 RGB in HWC order")
        if image.shape[:2] not in ((224, 224), (720, 1280)):
            raise ValueError(f"Unexpected image dimensions for {key}: {image.shape}")
        result[key] = np.ascontiguousarray(image)
    return result


def validate_actions(actions: Any) -> np.ndarray:
    result = np.asarray(actions, dtype=np.float32)
    if result.shape != (50, 13) or not np.isfinite(result).all():
        raise ValueError("Policy output must be 50 x 13 finite decoded actions")
    if np.any(result[:, 8:] != 0):
        raise ValueError("Reserved action channels must remain zero")
    return result


def load_warmup(path: Path) -> dict[str, Any]:
    """NPZ must be exported from a recorded episode, not a synthetic observation."""
    with np.load(path, allow_pickle=False) as archive:
        observation = {key: archive[key] for key in ("observation.state", *CAMERA_KEYS)}
        prompt = archive["prompt"]
        if prompt.shape != () or prompt.dtype.kind != "U":
            raise ValueError("Warmup prompt must be a scalar Unicode string")
        observation["prompt"] = str(prompt.item())
    return validate_observation(observation)


class ContractPolicy:
    """Validate the wire contract; OpenPI already converts deltas to absolutes."""
    def __init__(self, policy: Any) -> None:
        self.policy = policy

    def infer(self, observation: dict[str, Any]) -> dict[str, Any]:
        request_id = observation.get("request_id") if isinstance(observation, dict) else None
        if (type(request_id) not in (str, int) or
                (isinstance(request_id, str) and not 1 <= len(request_id) <= 128)):
            raise ValueError("Each inference request needs a nonempty request_id string or integer")
        model_input = validate_observation(observation)
        result = self.policy.infer(model_input)
        return {"actions": validate_actions(result.get("actions")), "request_id": request_id}


def make_metadata(identity: dict[str, Any]) -> dict[str, Any]:
    selected = selected_checkpoint(identity.get("checkpoint_step", DEFAULT_STEP))
    if identity.get("checkpoint_model_sha256") != selected.model_sha256:
        raise ValueError("Model digest does not match the selected checkpoint")
    return {
        "deployment_contract_version": 1, "robot": "RM75", "model": "pi0.5",
        "configuration": "pi05_rm75_multitask", **selected.identity(),
        "raw_state_dim": 56, "selected_state_dim": 29, "model_action_dim": 32,
        "wire_action_dim": 13, "action_horizon": 50, "model_fps": 30,
        "wire_action_representation": "absolute_joint_degrees",
        "gripper_representation": "absolute_native_sdk_position",
        "reserved_output_indices": list(range(8, 13)), "task_prompts": TASK_PROMPTS,
        "sampling_implementation": "eager", "flow_sampling_steps": 10,
        "single_active_client": True, **identity,
    }


def assert_project(project: Path) -> None:
    required = ("scripts/rm75_openpi.py", "scripts/rm75_contract.py", "openpi/src/openpi/policies/policy_config.py",
                "configs/rm75_pi05/split_manifest.json")
    for relative in required:
        if not (project / relative).is_file():
            raise FileNotFoundError(f"Missing pinned training project file: {project / relative}")
    manifest = json.loads((project / required[-1]).read_text(encoding="utf-8"))
    prompts = {key: value["task"] for key, value in manifest["datasets"].items()}
    if prompts != TASK_PROMPTS:
        raise ValueError("Training manifest task instructions differ from this deployment")


def load_policy(project: Path, checkpoint: Path) -> Any:
    os.environ["RM75_PROJECT_ROOT"] = str(project)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    sys.path.insert(0, str(project / "scripts"))
    sys.path.insert(0, str(project / "openpi/src"))
    sys.path.insert(0, str(project / "openpi/packages/openpi-client/src"))
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available; start AutoDL in GPU mode")
    from rm75_openpi import register
    from openpi.training import config as training_config
    from openpi.policies.policy_config import create_trained_policy
    register()
    config = training_config.get_config("pi05_rm75_multitask")
    config = dataclasses.replace(config, model=dataclasses.replace(config.model, pytorch_compile_mode=None))
    if not config.model.pi05 or config.model.action_dim != 32 or config.model.action_horizon != 50:
        raise ValueError("Unexpected model configuration")
    return create_trained_policy(config, checkpoint, sample_kwargs={"num_steps": 10}, pytorch_device="cuda:0")


async def serve(policy: ContractPolicy, metadata: dict[str, Any], host: str, port: int,
                ready_path: Path, ready_record: dict[str, Any]) -> None:
    # Imports stay lazy so --help, checkpoint checks, and unit tests don't load a model.
    import websockets.asyncio.server as ws_server
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer, _health_check

    class SingleClientServer(WebsocketPolicyServer):
        active_client = False

        async def _handler(self, connection):
            if self.active_client:
                await connection.close(code=1013, reason="Another RM75 client is already connected")
                return
            self.active_client = True
            try:
                await super()._handler(connection)
            finally:
                self.active_client = False

    server = SingleClientServer(policy, host=host, port=port, metadata=metadata)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stopped.set)
    try:
        async with ws_server.serve(server._handler, host, port, compression=None, max_size=16 * 1024 * 1024,
                                   process_request=_health_check, close_timeout=5):
            write_json(ready_path, {**ready_record, "status": "ready", "ready_at_utc": utc_now()})
            logging.info("RM75 inference ready at ws://%s:%s; awaiting one client", host, port)
            await stopped.wait()
    finally:
        for signum in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(signum)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--project-root", type=Path, required=True)
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--checkpoint-step", type=int, choices=tuple(CHECKPOINTS), default=DEFAULT_STEP)
    result.add_argument("--port", type=int, required=True)
    result.add_argument("--host", choices=("127.0.0.1",), default="127.0.0.1")
    result.add_argument("--warmup-observation", type=Path, required=True)
    result.add_argument("--runtime-dir", type=Path, default=Path(__file__).resolve().parents[1] / "runtime/cloud")
    result.add_argument("--instance-id", default=None, help=argparse.SUPPRESS)
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    project = args.project_root.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    runtime = args.runtime_dir.resolve()
    runtime.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    # A second instance in another runtime directory must not load a second copy
    # of the model onto this project's GPU.
    import fcntl
    lock_path = project / "outputs/pi05_deploy_gpu0.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = lock_path.open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("Another pi05_deploy inference process owns this project's GPU lock")
    ready_path = runtime / "ready.json"
    instance_id = args.instance_id or uuid.uuid4().hex
    record: dict[str, Any] = {"instance_id": instance_id, "pid": os.getpid(), "host": args.host,
                              "port": args.port, "started_at_utc": utc_now()}
    try:
        write_json(ready_path, {**record, "status": "starting"})
        # Detect a busy port before spending time loading the model. The real
        # bind below remains authoritative if another process races this check.
        with socket.socket() as probe:
            probe.bind((args.host, args.port))
        assert_project(project)
        identity = validate_checkpoint(checkpoint, runtime, args.checkpoint_step)
        observation_path = args.warmup_observation.resolve(strict=True)
        observation = load_warmup(observation_path)
        start = time.monotonic()
        policy = ContractPolicy(load_policy(project, checkpoint))
        load_s = time.monotonic() - start
        durations = []
        for index in range(2):
            start = time.monotonic()
            result = policy.infer({**observation, "request_id": f"offline-warmup-{index}"})
            durations.append((time.monotonic() - start) * 1000)
        metadata = make_metadata(identity)
        record.update({"metadata": metadata, "load_seconds": load_s, "warmup_ms": durations,
                       "warmup_observation": str(observation_path),
                       "warmup_observation_sha256": file_sha256(observation_path),
                       "warmup_action_shape": list(result["actions"].shape),
                       "warmup_is_robot_execution": False})
        asyncio.run(serve(policy, metadata, args.host, args.port, ready_path, record))
        write_json(ready_path, {**record, "status": "stopped", "stopped_at_utc": utc_now()})
        return 0
    except BaseException as exc:
        write_json(ready_path, {**record, "status": "failed", "failed_at_utc": utc_now(),
                               "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
