#!/usr/bin/env python3
"""Export one recorded validation observation for model warmup and replay.

Run in the existing WSL data environment. This script reads recorded Parquet and
MP4 files only; it never imports a robot SDK, opens a camera, or contacts AutoDL.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq


DEPLOY_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = DEPLOY_ROOT.parent / "rm75_pi05_final_135000_20261215"
sys.path.insert(0, str(DEPLOY_ROOT))
from shared.openpi_image_tools import resize_with_pad

CAMERA_KEYS = (
    "observation.images.left_camera",
    "observation.images.hand_camera",
    "observation.images.right_camera",
)
DISCARDED_STATE = tuple(range(8, 13)) + tuple(range(33, 44)) + tuple(range(45, 56))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def probe_video(path: Path) -> dict:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
         "-show_entries", "stream=width,height,nb_frames,avg_frame_rate,r_frame_rate,time_base,duration:frame=best_effort_timestamp_time",
         "-of", "json", str(path)], check=True, capture_output=True, timeout=120,
    )
    return json.loads(completed.stdout)


def decode_frame(path: Path, frame_index: int, episode_frames: int, fps: int, shape: tuple) -> tuple[np.ndarray, dict]:
    probe = probe_video(path)
    stream = probe["streams"][0]
    frames = probe.get("frames", [])
    if len(frames) != episode_frames or int(stream.get("nb_frames", len(frames))) != episode_frames:
        raise ValueError(f"Video/Parquet frame counts differ: {path}")
    if Fraction(stream["avg_frame_rate"]) != fps:
        raise ValueError(f"Unexpected video frame rate: {path}")
    height, width = stream["height"], stream["width"]
    if (height, width, 3) != shape:
        raise ValueError(f"Video dimensions differ from dataset metadata: {path}")
    selected_pts = float(frames[frame_index]["best_effort_timestamp_time"])
    first_pts = float(frames[0]["best_effort_timestamp_time"])
    expected_pts = first_pts + frame_index / fps
    if abs(selected_pts - expected_pts) > 1e-5:
        raise ValueError(f"Selected video frame timestamp does not match frame_index/fps: {path}")
    # Decode from the beginning and select by decoded presentation-order frame
    # number. Input seeking (-ss) is intentionally not used: it can land on a
    # neighbouring keyframe and is unsuitable for a strict replay fixture.
    completed = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
         "-vf", f"select=eq(n\\,{frame_index})", "-vsync", "0", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True, timeout=120,
    )
    expected_bytes = height * width * 3
    if len(completed.stdout) != expected_bytes:
        raise ValueError(f"Expected exactly one RGB frame from {path}, got {len(completed.stdout)} bytes")
    image = np.frombuffer(completed.stdout, np.uint8).reshape(height, width, 3).copy()
    return image, {
        "path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size,
        "frame_index_zero_based": frame_index, "decoded_frame_count": len(frames),
        "selected_pts_seconds": selected_pts, "first_pts_seconds": first_pts,
        "shape_hwc": list(image.shape), "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "decoder": "ffmpeg sequential decode, select=eq(n,frame_index), RGB24",
        "stream": stream,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True, help="Local LeRobot dataset directory")
    parser.add_argument("--split-manifest", type=Path, default=ARCHIVE_ROOT / "files/config/split_manifest.json")
    parser.add_argument("--task", choices=("pull_out_ld", "pull_out_lu", "pull_out_rd", "pull_out_ru"), default="pull_out_lu")
    parser.add_argument("--episode", type=int, help="Must belong to validation; default: first validation episode")
    parser.add_argument("--frame", type=int, help="Zero-based frame; default: middle recorded frame")
    parser.add_argument("--output-dir", type=Path, default=DEPLOY_ROOT / "fixtures")
    parser.add_argument("--report", type=Path, default=DEPLOY_ROOT / "reports/fixture_provenance.json")
    args = parser.parse_args()
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            parser.error(f"{executable} is required in the WSL data environment")
    started = time.monotonic()
    source_root = args.dataset_root.resolve(strict=True)
    manifest_path = args.split_manifest.resolve(strict=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected_task = manifest["datasets"][args.task]
    episode = selected_task["validation"][0] if args.episode is None else args.episode
    if episode not in selected_task["validation"]:
        parser.error("Replay episode must belong to the frozen validation split")
    if episode in selected_task["train"]:
        raise ValueError("Training/validation overlap in split manifest")
    root = source_root / args.task
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info["fps"] != 30 or info["features"]["observation.state"]["shape"] != [56]:
        raise ValueError("Unexpected dataset state dimension or FPS")
    episode_chunk = episode // info["chunks_size"]
    path_values = {"episode_chunk": episode_chunk, "episode_index": episode}
    parquet = root / info["data_path"].format(**path_values)
    table = pq.read_table(parquet, columns=["observation.state", "action", "frame_index", "episode_index", "timestamp"])
    frame_index = table.num_rows // 2 if args.frame is None else args.frame
    if not 0 <= frame_index < table.num_rows:
        parser.error("Selected frame lies outside the episode")
    actual_indices = np.asarray(table["frame_index"].to_pylist())
    if not np.array_equal(actual_indices, np.arange(table.num_rows)):
        raise ValueError("Parquet frame_index is not a contiguous zero-based sequence")
    if set(table["episode_index"].to_pylist()) != {episode}:
        raise ValueError("Parquet episode_index differs from selected file")
    raw_state = np.asarray(table["observation.state"][frame_index].as_py(), dtype=np.float32)
    if raw_state.shape != (56,) or not np.isfinite(raw_state).all() or np.any(raw_state[list(DISCARDED_STATE)] != 0):
        raise ValueError("Selected state is incompatible with the training contract")
    timestamp = float(table["timestamp"][frame_index].as_py())
    if abs(timestamp - frame_index / info["fps"]) > 1e-5:
        raise ValueError("Parquet timestamp does not match frame index")
    observation = {"observation.state": raw_state, "prompt": np.asarray(selected_task["task"])}
    provenance = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(root), "task": args.task, "prompt": selected_task["task"],
        "split": "validation", "episode_index": episode, "frame_index_zero_based": frame_index,
        "episode_frame_count": table.num_rows, "dataset_timestamp_seconds": timestamp,
        "fps": info["fps"], "selection": "First validation episode, middle frame unless CLI overrides",
        "split_manifest": {"path": str(manifest_path), "sha256": sha256(manifest_path)},
        "info_json": {"path": str(info_path), "sha256": sha256(info_path)},
        "parquet": {"path": str(parquet), "sha256": sha256(parquet), "bytes": parquet.stat().st_size},
        "source_data_modified": False, "robot_commands_sent": False, "cameras": {},
        "opencv_or_hardware_sdk_used": False,
    }

    def decode(key):
        path = root / info["video_path"].format(**path_values, video_key=key)
        return key, decode_frame(path, frame_index, table.num_rows, info["fps"], tuple(info["features"][key]["shape"]))

    with ThreadPoolExecutor(max_workers=3) as pool:
        for key, (image, receipt) in pool.map(decode, CAMERA_KEYS):
            observation[key] = image
            provenance["cameras"][key] = receipt

    # Test preprocessing against the actual archived OpenPI helper, rather than
    # just checking output shapes or running the same function twice.
    reference_path = ARCHIVE_ROOT / "files/code/openpi/packages/openpi-client/src/openpi_client/image_tools.py"
    spec = importlib.util.spec_from_file_location("archived_openpi_image_tools", reference_path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    resized = {"observation.state": raw_state.copy(), "prompt": observation["prompt"].copy()}
    for key in CAMERA_KEYS:
        resized[key] = resize_with_pad(observation[key], 224, 224)
        if not np.array_equal(resized[key], reference.resize_with_pad(observation[key], 224, 224)):
            raise ValueError(f"Local preprocessing differs from archived OpenPI for {key}")
        if not np.array_equal(resized[key], reference.resize_with_pad(resized[key], 224, 224)):
            raise ValueError(f"Server would modify the already resized image for {key}")
        provenance["cameras"][key]["resized_pixel_sha256"] = hashlib.sha256(resized[key].tobytes()).hexdigest()
    provenance["preprocessing"] = {
        "implementation": "Pinned OpenPI resize_with_pad, PIL bilinear, aspect ratio preserved, black padding",
        "target_shape_hwc": [224, 224, 3], "pixel_equivalence_with_archived_helper": True,
        "second_server_resize_is_identity": True,
        "vendored_helper_sha256": sha256(DEPLOY_ROOT / "shared/openpi_image_tools.py"),
        "archived_helper_sha256": sha256(reference_path),
        "openpi_commit": "215abfb217dbac7d5f1273282331b9b1866c0479",
    }
    # Extra non-observation arrays preserve provenance and the recorded future
    # actions for optional offline comparison. Warmup/client loaders select only
    # the observation keys above, so these are never sent as policy inputs.
    source_actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    future_indices = np.arange(frame_index, frame_index + 50)
    extras = {
        "source_dataset": np.asarray(str(root)), "source_episode": np.asarray(episode, dtype=np.int64),
        "source_frame": np.asarray(frame_index, dtype=np.int64),
        "reference_actions": source_actions[np.minimum(future_indices, table.num_rows - 1)],
        "reference_action_is_pad": future_indices >= table.num_rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name, value in (("replay_raw.npz", observation), ("replay_224.npz", resized)):
        output = args.output_dir / name
        np.savez_compressed(output, **value, **extras)
        outputs[name] = {"path": str(output.resolve()), "sha256": sha256(output), "bytes": output.stat().st_size}
    provenance["outputs"] = outputs
    provenance["builder_sha256"] = sha256(Path(__file__))
    provenance["duration_seconds"] = time.monotonic() - started
    version = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    provenance["ffmpeg_version"] = version
    write_json(args.report, provenance)
    write_json(args.output_dir / "provenance.json", provenance)
    print(json.dumps({"task": args.task, "episode": episode, "frame": frame_index,
                      "outputs": outputs, "preprocessing_equivalent": True,
                      "report": str(args.report.resolve())}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
