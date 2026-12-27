"""Read-only inference checkpoint audit. No network, GPU, pickle or device drivers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from cloud.serve_pi05 import validate_checkpoint, validate_manifest, verified_hash
from shared.checkpoints import CHECKPOINTS, DEFAULT_STEP, selected_checkpoint


def audit(archive: Path, step: int) -> dict:
    selected = selected_checkpoint(step)
    report = {
        "checkpoint_step": step, "archive": str(archive.resolve()),
        "expected": selected.identity(), "inference_files_verified": False,
        "gpu_inference_tested": False, "hardware_tested": False,
    }
    download = json.loads((archive / "download_manifest.json").read_text(encoding="utf-8"))
    if (download.get("step") != step or download.get("experiment") != selected.experiment
            or download.get("checkpoint_manifest_sha256") != selected.manifest_sha256):
        raise ValueError("Download manifest does not match the requested checkpoint")
    groups = [g for g in download["groups"] if g["label"] == "model"]
    if len(groups) != 1:
        raise ValueError("Expected a single model group")
    entries = {r["path"]: r for r in groups[0]["files"]}
    if (len(entries) != len(groups[0]["files"])
            or entries[".rm75_checkpoint.json"]["sha256"] != selected.manifest_sha256):
        raise ValueError("Inconsistent model file list")
    folder = archive / "files/model"
    if not folder.exists():
        folder = archive / ".partial/model"
    report["directory"] = str(folder.resolve())
    report["staging_directory"] = folder == archive / ".partial/model"
    manifest_file = folder / ".rm75_checkpoint.json"
    if not manifest_file.is_file():
        return dict(report, status="awaiting_checkpoint_manifest")
    manifest = validate_manifest(manifest_file, step)
    report["manifest_verified"] = True
    report["validation_score"] = manifest.get("score")
    report["score_definition"] = manifest.get("validation_report", {}).get("score_definition")
    sizes = {}
    for name in ("model.safetensors", "assets/rm75/norm_stats.json"):
        entry = manifest["files"][name]
        if any(entry[key] != entries[name][key] for key in ("bytes", "sha256")):
            raise ValueError(f"Download and checkpoint manifests disagree for {name}")
        path = folder / name
        sizes[name] = {"expected": entry["bytes"], "present": path.stat().st_size if path.is_file() else 0}
    report["bytes"] = sizes
    # A temporary cache always forces a fresh full hash without writing to the archive.
    with tempfile.TemporaryDirectory() as tmp:
        if any(r["expected"] != r["present"] for r in sizes.values()):
            if not report["staging_directory"] or any(r["expected"] < r["present"] for r in sizes.values()):
                raise ValueError(f"Invalid inference file sizes: {sizes}")
            for name, size in sizes.items():
                if size["expected"] == size["present"]:
                    verified_hash(folder / name, entries[name]["sha256"], Path(tmp) / "cache.json")
                    report.setdefault("individually_verified", []).append(name)
            return dict(report, status="awaiting_inference_files")
        report["verified"] = validate_checkpoint(folder, Path(tmp), step)
    report["inference_files_verified"] = True
    report["status"] = "verified_in_staging" if report["staging_directory"] else "verified_inference_files"
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--checkpoint-step", type=int, choices=tuple(CHECKPOINTS), default=DEFAULT_STEP)
    args = p.parse_args()
    try:
        result = audit(args.archive, args.checkpoint_step)
    except (KeyError, OSError, TypeError, RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "verified_inference_files" else 2


if __name__ == "__main__":
    raise SystemExit(main())
