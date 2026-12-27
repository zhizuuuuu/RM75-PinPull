#!/usr/bin/env python3
"""Verify and retire ONLY rm75_managed_acceptance_20261128 checkpoints.

Keeps all training logs, original journal, ownership marker, checkpoint manifests
and a deletion receipt. A held GPU lock or matching live trainer blocks cleanup.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import fcntl
import json
import os
from pathlib import Path
import time
import uuid

from rm75_checkpoint_store import CheckpointStore, MANIFEST, OWNER, _atomic_json, _read_json, _sha256


EXPERIMENT = "rm75_managed_acceptance_20261128"


def _safe_absolute(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise RuntimeError(f"Refusing path traversing symbolic links: {path}")
    return path


def _assert_no_trainer():
    active = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            raw = (process / "cmdline").read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            raise RuntimeError(f"Cannot verify process {process.name}; refusing cleanup") from error
        words = raw.decode("utf-8", errors="replace").split("\0")
        command = " ".join(words)
        names = [Path(word).name for word in words if word and not word.startswith("-")]
        trainer = any(name.startswith(("train_rm75", "supervise_rm75", "rm75_train_supervisor"))
                      or name in ("train_pytorch.py", "torchrun") for name in names)
        if trainer and EXPERIMENT in command:
            active.append({"pid": int(process.name), "command": command})
    if active:
        raise RuntimeError("Acceptance training/supervisor is still running: " + json.dumps(active))


@contextmanager
def _exclusive_existing_lock(path, label):
    path = _safe_absolute(path)
    if not path.is_file():
        raise RuntimeError(f"Expected the existing {label} lock file: {path}")
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"{label} lock is held; cleanup is forbidden") from error
        try:
            _assert_no_trainer()
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def cleanup(checkpoint_dir, run_output_dir, gpu_lock, trainer_lock):
    root, output = _safe_absolute(checkpoint_dir), _safe_absolute(run_output_dir)
    if root.name != EXPERIMENT or output.name != EXPERIMENT or root == output:
        raise RuntimeError(f"Both distinct run directories must end exactly in {EXPERIMENT}")
    if not root.is_dir() or not output.is_dir():
        raise FileNotFoundError("Acceptance checkpoint/output directories are required")
    owner = _read_json(root / OWNER)
    if (owner.get("checkpoint_dir") != str(root) or owner.get("run_output_dir") != str(output)
            or not owner.get("store_id")):
        raise RuntimeError("Acceptance owner marker is not bound to these exact directories")
    # Do not invoke the constructor: it can recover/prune before the cleanup's
    # explicit verification pass. Reuse only its scoped validation/deletion code.
    store = object.__new__(CheckpointStore)
    store.root, store.output, store.store_id = root, output, owner["store_id"]
    store.lock_path, store.index_path = root / ".store.lock", output / "checkpoints.json"
    if store.lock_path.is_symlink() or not store.lock_path.is_file():
        raise RuntimeError("Expected an ordinary existing store lock file")
    with (_exclusive_existing_lock(gpu_lock, "GPU"),
          _exclusive_existing_lock(trainer_lock, "trainer"), store._lock()):
        index = _read_json(store.index_path)
        if index.get("store_id") != store.store_id or index.get("checkpoint_dir") != str(root):
            raise RuntimeError("Acceptance journal ownership mismatch")
        if index.get("pending") is not None:
            raise RuntimeError("Acceptance store has an unfinished save; recover/inspect it before cleanup")
        if index.get("cleanup", {}).get("status") == "complete":
            record_dir = _safe_absolute(index["cleanup"]["record_dir"])
            if not record_dir.is_relative_to(output / "checkpoint_cleanup_records"):
                raise RuntimeError("Cleanup record directory is outside this run")
            return _read_json(record_dir / "receipt.json")
        known = set(index["checkpoints"])
        for path in root.iterdir():
            if store._looks_like_checkpoint(path.name) and path.name not in known:
                raise RuntimeError(f"Unregistered checkpoint directory; preserving {path}")
        manifests = {}
        for key, record in index["checkpoints"].items():
            if record.get("name") != key or int(key) != record.get("step"):
                raise RuntimeError("Journal checkpoint name/step mismatch")
            path = store._path(key)
            if record.get("cleanup_deleted"):
                if path.exists():
                    raise RuntimeError(f"Previously cleaned checkpoint reappeared: {path}")
                continue
            if record.get("cleanup_deleting"):
                # Interrupted deletions were fully hashed before the original
                # cleanup commit. Verify every remaining file against that list.
                if not path.exists():
                    continue
                files, dirs = store._inventory(path)
                if not files and not dirs:
                    continue
                marker = path / MANIFEST
                if _sha256(marker) != record["manifest_sha256"]:
                    raise RuntimeError("Changed manifest during interrupted cleanup")
                manifest = _read_json(marker)
                allowed = set(manifest["files"]) | {MANIFEST}
                if files - allowed:
                    raise RuntimeError("Unknown files during interrupted cleanup")
                for name in files - {MANIFEST}:
                    file = path / name
                    if (file.stat().st_size != manifest["files"][name]["bytes"]
                            or _sha256(file) != manifest["files"][name]["sha256"]):
                        raise RuntimeError("Changed payload during interrupted cleanup")
                manifests[key] = manifest
            else:
                manifests[key] = store._inspect(path, step=int(key),
                                               expected_digest=record["manifest_sha256"], full_hash=True)
        # Every candidate was hashed before deleting any candidate.
        if not index.get("cleanup"):
            record_dir = _safe_absolute(output / "checkpoint_cleanup_records" / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]))
            record_dir.mkdir(parents=True, exist_ok=False)
            _atomic_json(record_dir / "original_checkpoints.json", copy.deepcopy(index))
            _atomic_json(record_dir / "owner.json", owner)
            for key, manifest in manifests.items():
                _atomic_json(record_dir / f"checkpoint_{key}_manifest.json", manifest)
            index["cleanup"] = {"status": "in_progress", "record_dir": str(record_dir),
                                "experiment": EXPERIMENT, "started_at": time.time(),
                                "steps": sorted(map(int, index["checkpoints"])),
                                "payload_bytes": sum(item["payload_bytes"] for item in index["checkpoints"].values())}
            _atomic_json(store.index_path, index)
        record_dir = _safe_absolute(index["cleanup"]["record_dir"])
        if not record_dir.is_relative_to(output / "checkpoint_cleanup_records"):
            raise RuntimeError("Cleanup record directory is outside this run")
        for key, record in index["checkpoints"].items():
            if record.get("cleanup_deleted"):
                continue
            _assert_no_trainer()
            record["cleanup_deleting"] = True
            _atomic_json(store.index_path, index)
            path = store._path(key)
            if path.exists():
                store._remove_owned(path, step=int(key), complete=True, deleting=True,
                                    expected_digest=record["manifest_sha256"])
            record["cleanup_deleted"] = True
            _atomic_json(store.index_path, index)
        receipt = {"experiment": EXPERIMENT, "store_id": store.store_id,
                   "checkpoint_dir": str(root), "run_output_dir": str(output),
                   "deleted_steps": index["cleanup"]["steps"],
                   "deleted_payload_bytes": index["cleanup"]["payload_bytes"],
                   "preserved_records": str(record_dir), "completed_at": time.time(),
                   "verification": "SHA256 and sizes verified before deletion; owner/index matched; GPU and trainer locks held"}
        _atomic_json(record_dir / "receipt.json", receipt)
        index["cleanup"]["status"] = "complete"
        index["cleanup"]["completed_at"] = receipt["completed_at"]
        index["latest_step"] = index["best_step"] = index["best_score"] = index["final_step"] = None
        index["checkpoints"] = {}
        _atomic_json(store.index_path, index)
        return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/root/autodl-tmp/pi_real",
                        help="Project root; acceptance run paths are fixed relative to it")
    args = parser.parse_args()
    root = _safe_absolute(args.root)
    checkpoint_dir = root / "checkpoints" / "pi05_rm75_multitask" / EXPERIMENT
    run_output_dir = root / "outputs" / "rm75_training" / EXPERIMENT
    gpu_lock = root / "outputs" / "rm75_gpu_acceptance.lock"
    trainer_lock = run_output_dir / "trainer.lock"
    print(json.dumps(cleanup(checkpoint_dir, run_output_dir, gpu_lock, trainer_lock), indent=2))


if __name__ == "__main__":
    main()
