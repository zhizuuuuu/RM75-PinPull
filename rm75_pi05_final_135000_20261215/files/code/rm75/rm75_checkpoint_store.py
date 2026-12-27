#!/usr/bin/env python3
"""Transactional, bounded latest/best checkpoint storage for one RM75 run.

Only directories named in this store's journal AND carrying its ownership marker
may be removed. Unknown directories, extra files and symbolic links fail closed.
The index is the authority; no latest/best model copies or symbolic links exist.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import dataclasses
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid


GIB = 1024**3
OWNER = ".rm75_store.json"
MANIFEST = ".rm75_checkpoint.json"
PAYLOAD = {"model.safetensors", "optimizer.pt", "metadata.pt", "assets/rm75/norm_stats.json"}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path, value):
    # A fixed helper name is safe under the store's exclusive lock and can be
    # replaced after a process dies during an index/manifest write.
    temporary = path.with_name(path.name + ".new")
    if temporary.is_symlink() or path.is_symlink():
        raise RuntimeError(f"Refusing symbolic-link JSON path: {path}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _sync_dir(path.parent)


def _read_json(path):
    if path.is_symlink():
        raise RuntimeError(f"Refusing symbolic link: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _plain_json(value):
    """Validation reports must be JSON; RNG tensors stay solely in metadata.pt."""
    return json.loads(json.dumps(value, allow_nan=False))


class CheckpointStore:
    def __init__(self, config, run_output_dir, reserve_bytes=8 * GIB):
        self.config = config
        self.root = Path(config.checkpoint_dir).absolute()
        self.output = Path(run_output_dir).absolute()
        self.reserve_bytes = int(reserve_bytes)
        if self.reserve_bytes < 0:
            raise ValueError("reserve_bytes must be nonnegative")
        for path in (self.root, self.output):
            if path.resolve() != path:
                raise RuntimeError(f"Store paths must not traverse symbolic links: {path}")
            path.mkdir(parents=True, exist_ok=True)
        self.index_path = self.output / "checkpoints.json"
        self.lock_path = self.root / ".store.lock"
        if self.lock_path.is_symlink():
            raise RuntimeError("Checkpoint lock is a symbolic link")
        with self._lock():
            owner_path = self.root / OWNER
            if owner_path.exists():
                owner = _read_json(owner_path)
                if owner.get("checkpoint_dir") != str(self.root) or owner.get("run_output_dir") != str(self.output):
                    raise RuntimeError("Checkpoint store belongs to a different output directory")
                self.store_id = owner["store_id"]
            else:
                if self.index_path.exists() or any(self._looks_like_checkpoint(p.name) for p in self.root.iterdir()):
                    raise RuntimeError("Unowned checkpoint/index already exists; refusing to adopt or delete it")
                self.store_id = str(uuid.uuid4())
                _atomic_json(owner_path, {"version": 1, "store_id": self.store_id,
                                         "checkpoint_dir": str(self.root), "run_output_dir": str(self.output)})
            if not self.index_path.exists():
                if any(self._looks_like_checkpoint(p.name) for p in self.root.iterdir()):
                    raise RuntimeError("Missing journal with checkpoint directories present")
                self._write_index({"version": 1, "store_id": self.store_id,
                                   "checkpoint_dir": str(self.root), "latest_step": None,
                                   "best_step": None, "best_score": None, "final_step": None,
                                   "checkpoints": {}, "pending": None, "deleted": []})
            self._recover()

    @staticmethod
    def _looks_like_checkpoint(name):
        return name.isdigit() or name.startswith((".tmp_", "tmp_"))

    @contextmanager
    def _lock(self):
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read_index(self):
        index = _read_json(self.index_path)
        if index.get("store_id") != self.store_id or index.get("checkpoint_dir") != str(self.root):
            raise RuntimeError("Checkpoint journal ownership mismatch")
        if index.get("cleanup") is not None:
            raise RuntimeError("This checkpoint store has been retired by the acceptance cleanup tool")
        return index

    def _write_index(self, index):
        _atomic_json(self.index_path, index)

    def _path(self, name):
        if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
            raise RuntimeError(f"Unsafe checkpoint child name: {name!r}")
        path = self.root / name
        if path.is_symlink():
            raise RuntimeError(f"Refusing checkpoint symbolic link: {path}")
        return path

    def _inventory(self, path):
        if path.is_symlink() or not path.is_dir():
            raise RuntimeError(f"Expected an ordinary checkpoint directory: {path}")
        files, dirs = set(), set()
        for current, dirnames, filenames in os.walk(path, followlinks=False):
            for name in dirnames + filenames:
                entry = Path(current) / name
                if entry.is_symlink():
                    raise RuntimeError(f"Refusing checkpoint symbolic link: {entry}")
                relative = entry.relative_to(path).as_posix()
                if entry.is_dir():
                    dirs.add(relative)
                elif entry.is_file():
                    files.add(relative)
                else:
                    raise RuntimeError(f"Refusing special checkpoint file: {entry}")
        if dirs - {"assets", "assets/rm75"}:
            raise RuntimeError(f"Unknown directories inside checkpoint: {sorted(dirs)}")
        return files, dirs

    def _inspect(self, path, *, step, expected_digest=None, full_hash=False):
        files, _ = self._inventory(path)
        if files != PAYLOAD | {MANIFEST}:
            raise RuntimeError(f"Unexpected/incomplete checkpoint contents: {path}: {sorted(files)}")
        manifest_path = path / MANIFEST
        if expected_digest is not None and _sha256(manifest_path) != expected_digest:
            raise RuntimeError(f"Checkpoint manifest changed: {path}")
        manifest = _read_json(manifest_path)
        if (manifest.get("store_id") != self.store_id or manifest.get("step") != step
                or manifest.get("status") != "complete" or set(manifest.get("files", {})) != PAYLOAD):
            raise RuntimeError(f"Checkpoint ownership/completion mismatch: {path}")
        total = 0
        for name, record in manifest["files"].items():
            file = path / name
            size = file.stat().st_size
            if size != record["bytes"] or (full_hash and _sha256(file) != record["sha256"]):
                raise RuntimeError(f"Checkpoint payload verification failed: {file}")
            total += size
        if total != manifest["payload_bytes"]:
            raise RuntimeError(f"Incorrect checkpoint byte accounting: {path}")
        return manifest

    def _remove_owned(self, path, *, step, complete=False, expected_digest=None, deleting=False):
        files, dirs = self._inventory(path)
        marker = path / MANIFEST
        # The journal is written before mkdir/marker. An empty journaled staging
        # directory is the only missing-marker case that can safely be removed.
        if not files and not dirs and (not complete or deleting):
            path.rmdir()
            return
        if MANIFEST not in files:
            raise RuntimeError(f"Missing ownership marker; preserving {path}")
        manifest = _read_json(marker)
        if manifest.get("store_id") != self.store_id or manifest.get("step") != step:
            raise RuntimeError(f"Foreign checkpoint; preserving {path}")
        if complete and deleting:
            # Deletion itself is journaled. Missing payload files are permitted
            # only on this retry path after a crash partway through unlinking.
            if (_sha256(marker) != expected_digest or manifest.get("status") != "complete"
                    or set(manifest.get("files", {})) != PAYLOAD or files - (PAYLOAD | {MANIFEST})):
                raise RuntimeError(f"Changed checkpoint during deletion; preserving {path}")
            for name in files - {MANIFEST}:
                if (path / name).stat().st_size != manifest["files"][name]["bytes"]:
                    raise RuntimeError(f"Changed payload during deletion; preserving {path / name}")
        elif complete:
            self._inspect(path, step=step, expected_digest=expected_digest)
        elif files - (PAYLOAD | {MANIFEST, MANIFEST + ".new"}):
            raise RuntimeError(f"Unknown staging files; preserving {path}")
        # Do not recursively remove unknown files that appear after inspection.
        for name in sorted(files - {MANIFEST}):
            file = path / name
            if file.is_symlink():
                raise RuntimeError(f"Symbolic link appeared while pruning: {file}")
            file.unlink()
        for name in sorted(dirs, key=lambda name: name.count("/"), reverse=True):
            (path / name).rmdir()
        marker.unlink()
        path.rmdir()
        _sync_dir(self.root)

    def _adopt(self, index, step, manifest, final):
        score = float(manifest["score"])
        index["checkpoints"][str(step)] = {
            "name": str(step), "step": step, "score": score,
            "payload_bytes": manifest["payload_bytes"],
            "manifest_sha256": _sha256(final / MANIFEST),
            "saved_at": manifest["saved_at"],
        }
        index["latest_step"] = step
        if index["best_step"] is None or score < index["best_score"]:
            index["best_step"], index["best_score"] = step, score
        if step == int(self.config.num_train_steps):
            index["final_step"] = step
        index["pending"] = None
        self._write_index(index)

    def _prune(self, index):
        keep = {index["latest_step"], index["best_step"]}
        for key, record in list(index["checkpoints"].items()):
            step = int(key)
            if step in keep:
                continue
            path = self._path(record["name"])
            if path.exists():
                if not record.get("deleting"):
                    self._inspect(path, step=step, expected_digest=record["manifest_sha256"])
                    record["deleting"] = True
                    self._write_index(index)
                self._remove_owned(path, step=step, complete=True,
                                   expected_digest=record["manifest_sha256"], deleting=True)
            # A crash after unlinking but before journaling the deletion is safe.
            del index["checkpoints"][key]
            index["deleted"].append({"step": step, "deleted_at": time.time()})
            self._write_index(index)
        return index

    def _recover(self):
        index = self._read_index()
        pending = index.get("pending")
        if pending:
            step = int(pending["step"])
            temporary, final = self._path(pending["temporary"]), self._path(str(step))
            if final.exists():
                if temporary.exists():
                    raise RuntimeError("Both staging and final checkpoint exist; preserving both for inspection")
                manifest = self._inspect(final, step=step, full_hash=True)
                self._adopt(index, step, manifest, final)
            else:
                if temporary.exists():
                    self._remove_owned(temporary, step=step)
                index["pending"] = None
                self._write_index(index)
        allowed = set(index["checkpoints"])
        for path in self.root.iterdir():
            if self._looks_like_checkpoint(path.name) and path.name not in allowed:
                raise RuntimeError(f"Unregistered checkpoint/staging directory; preserving {path}")
        for step in {index["latest_step"], index["best_step"]} - {None}:
            record = index["checkpoints"][str(step)]
            self._inspect(self._path(record["name"]), step=step,
                          expected_digest=record["manifest_sha256"])
        return self._prune(index)

    def snapshot(self):
        with self._lock():
            index = self._read_index()
            result = copy.deepcopy(index)
            for label in ("latest", "best"):
                step = index[f"{label}_step"]
                result[f"{label}_path"] = str(self.root / str(step)) if step is not None else None
            return result

    def latest_path(self, *, verify_hashes=False):
        with self._lock():
            index = self._recover()
            step = index["latest_step"]
            if step is None:
                return None
            record = index["checkpoints"][str(step)]
            path = self._path(record["name"])
            self._inspect(path, step=step, expected_digest=record["manifest_sha256"], full_hash=verify_hashes)
            return path

    def latest_metadata(self):
        import torch
        path = self.latest_path(verify_hashes=True)
        return None if path is None else torch.load(path / "metadata.pt", map_location="cpu", weights_only=False)

    def _accounting(self, one_bytes, index):
        managed = sum(record["payload_bytes"] for record in index["checkpoints"].values())
        free = shutil.disk_usage(self.root).free
        peak = int(one_bytes) * 3
        required = max(0, peak - managed) + self.reserve_bytes
        accounting = {"max_concurrent_copies": 3, "estimated_checkpoint_bytes": int(one_bytes),
                      "peak_checkpoint_bytes": peak, "owned_checkpoint_bytes": managed,
                      "reserve_bytes": self.reserve_bytes, "free_bytes": free,
                      "additional_free_required_bytes": required,
                      "margin_bytes": free - required}
        if free < required:
            raise RuntimeError("Insufficient checkpoint storage (latest + best + new + reserve): "
                               + json.dumps(accounting, sort_keys=True))
        return accounting

    def preflight_storage(self, weight_bytes):
        if int(weight_bytes) <= 0:
            raise ValueError("weight_bytes must be positive")
        with self._lock():
            index = self._recover()
            previous = max((item["payload_bytes"] for item in index["checkpoints"].values()), default=0)
            # Loaded BF16 weights can be partly promoted to FP32. 3.3x base
            # weights covers this run's model plus Adam moments with headroom.
            estimate = max(math.ceil(int(weight_bytes) * 3.3), math.ceil(previous * 1.05)) + 1024**2
            return self._accounting(estimate, index)

    def _payload_bytes(self, model, optimizer):
        import torch
        target = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        def count(root):
            seen = set()
            def visit(value):
                if isinstance(value, torch.Tensor):
                    storage = value.untyped_storage()
                    key = (str(value.device), storage.data_ptr(), storage.nbytes())
                    if key not in seen:
                        seen.add(key)
                        return storage.nbytes()
                    return 0
                if isinstance(value, dict):
                    return sum(visit(item) for item in value.values())
                if isinstance(value, (list, tuple)):
                    return sum(visit(item) for item in value)
                return 0
            return visit(root)
        # These are separate serialized files; storage shared across files must
        # be counted twice, while aliases within each state_dict count once.
        return count(target.state_dict()) + count(optimizer.state_dict())

    def _write_payload(self, temporary, model, optimizer, step, data_config, validation_report, runtime_state):
        import safetensors.torch
        import torch
        from openpi.shared import normalize
        if data_config.asset_id != "rm75" or data_config.norm_stats is None:
            raise ValueError("A complete RM75 checkpoint requires rm75 normalization assets")
        target = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
        safetensors.torch.save_model(target, temporary / "model.safetensors")
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
        metadata = {"global_step": step, "checkpoint_step": step,
                    "config": dataclasses.asdict(self.config), "timestamp": time.time(),
                    "runtime_state": runtime_state, "validation_report": validation_report,
                    "store_id": self.store_id}
        torch.save(metadata, temporary / "metadata.pt")
        normalize.save(temporary / "assets" / "rm75", data_config.norm_stats)

    def save(self, model, optimizer, step, data_config, validation_report, runtime_state):
        step = int(step)
        if step <= 0:
            raise ValueError("Step zero is validation only; complete checkpoints start after training")
        report = _plain_json(validation_report)
        score = float(report.get("score", report.get("macro_normalized_mae", float("nan"))))
        if not math.isfinite(score) or score < 0:
            raise ValueError("validation_report requires a finite nonnegative score (lower is better)")
        with self._lock():
            index = self._recover()
            final = self._path(str(step))
            if final.exists() or (index["latest_step"] is not None and step <= index["latest_step"]):
                raise FileExistsError(f"Checkpoint step must be new and increasing: {step}")
            tensor_bytes = self._payload_bytes(model, optimizer)
            estimate = math.ceil(tensor_bytes * 1.05) + 1024**2
            accounting = self._accounting(estimate, index)
            if shutil.disk_usage(self.root).free < estimate + self.reserve_bytes:
                raise RuntimeError("Insufficient free space for new checkpoint plus reserve")
            temporary = self._path(f".tmp_{step}_{uuid.uuid4().hex}")
            index["pending"] = {"step": step, "temporary": temporary.name, "started_at": time.time()}
            self._write_index(index)
            published = False
            try:
                temporary.mkdir()
                _atomic_json(temporary / MANIFEST, {"store_id": self.store_id, "step": step, "status": "writing"})
                self._write_payload(temporary, model, optimizer, step, data_config, report, runtime_state)
                files, _ = self._inventory(temporary)
                if files != PAYLOAD | {MANIFEST}:
                    raise RuntimeError("Checkpoint writer did not produce the complete expected payload")
                records = {}
                for name in sorted(PAYLOAD):
                    path = temporary / name
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
                    records[name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
                manifest = {"version": 1, "store_id": self.store_id, "step": step,
                            "score": score, "saved_at": time.time(), "status": "complete",
                            "validation_report": report, "files": records,
                            "payload_bytes": sum(item["bytes"] for item in records.values())}
                _atomic_json(temporary / MANIFEST, manifest)
                self._inspect(temporary, step=step, full_hash=True)
                if shutil.disk_usage(self.root).free < self.reserve_bytes:
                    raise RuntimeError("Checkpoint serialization exhausted the configured disk reserve")
                # fsync nested directories before committing their parent rename.
                _sync_dir(temporary / "assets" / "rm75")
                _sync_dir(temporary / "assets")
                _sync_dir(temporary)
                if final.exists() or final.is_symlink():
                    raise FileExistsError(f"Checkpoint appeared while saving: {final}")
                os.rename(temporary, final)
                published = True
                _sync_dir(self.root)
                self._adopt(index, step, manifest, final)
                index = self._prune(index)
            except BaseException:
                # Once published, leave the journal for recovery to adopt the
                # fully verified final checkpoint. Never roll back a final dir.
                if not published and temporary.exists():
                    self._remove_owned(temporary, step=step)
                    index["pending"] = None
                    self._write_index(index)
                raise
            return {"step": step, "path": str(final), "checkpoint_path": str(final),
                    "score": score, "payload_bytes": manifest["payload_bytes"],
                    "latest_step": index["latest_step"], "best_step": index["best_step"],
                    "best_score": index["best_score"], "final_step": index["final_step"],
                    "retained_steps": sorted(map(int, index["checkpoints"])),
                    "free_bytes": shutil.disk_usage(self.root).free, "accounting": accounting}
