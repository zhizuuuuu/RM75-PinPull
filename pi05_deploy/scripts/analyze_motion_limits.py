#!/usr/bin/env python3
"""Read all demonstration vectors and report motion ranges without changing config.

Example (from the repository root):
    python pi05_deploy/scripts/analyze_motion_limits.py --data-root /path/to/datasets

Only the requested JSON report is written. No robot SDK is imported and no
hardware limits or runtime configuration are changed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq


TASKS = ("pull_out_ld", "pull_out_lu", "pull_out_rd", "pull_out_ru")
QUANTILES = {"q50": .5, "q90": .9, "q95": .95, "q99": .99, "q99_9": .999, "q99_99": .9999}
CONTROLLER_DOC = "https://develop.realman-robotics.com/en/robot/apipython/classes/jointsConfigQuery/"
JOINT_SPEED_DOC = "https://develop.realman-robotics.com/en/robot/apic/struct/jointStatus/"


def describe(values: np.ndarray) -> dict:
    """Per-column and per-frame maximum statistics; quantile method is explicit."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Statistics require a nonempty finite 2-D array")
    absolute = np.abs(values)
    frame_max = absolute.max(axis=1)
    joint_quantiles = np.quantile(absolute, list(QUANTILES.values()), axis=0, method="linear")
    frame_quantiles = np.quantile(frame_max, list(QUANTILES.values()), method="linear")
    return {
        "count_rows": int(len(values)), "dimensions": int(values.shape[1]),
        "signed_min_per_joint": values.min(axis=0).tolist(),
        "signed_max_per_joint": values.max(axis=0).tolist(),
        "absolute_max_per_joint": absolute.max(axis=0).tolist(),
        "absolute_quantiles_per_joint": {
            name: joint_quantiles[index].tolist() for index, name in enumerate(QUANTILES)
        },
        "max_absolute_across_joints_per_frame": {
            **{name: float(frame_quantiles[index]) for index, name in enumerate(QUANTILES)},
            "max": float(frame_max.max()),
        },
    }


def gap_summary(frames: np.ndarray, fps: float) -> dict:
    frames = np.asarray(frames, dtype=np.int64)
    if not len(frames):
        return {"count_complete_gaps": 0, "histogram_frames": {}}
    lengths, counts = np.unique(frames, return_counts=True)
    return {
        "count_complete_gaps": int(len(frames)),
        "histogram_frames": {str(int(length)): int(count) for length, count in zip(lengths, counts)},
        "median_frames": float(np.median(frames)), "mean_frames": float(frames.mean()),
        "max_frames": int(frames.max()),
        "nominal_grid_median_gap_s": float(np.median(frames) / fps),
        "nominal_grid_update_rate_hz": float(fps / frames.mean()),
        "note": "Calculated on frame_index/fps, not measured wall-clock timestamps; excludes partial first/last runs",
    }


def summarize(arrays: dict[str, np.ndarray], fps: float) -> dict:
    delta = arrays["joint_delta_deg"]
    gripper = arrays["gripper_action"]
    max_delta = np.abs(delta).max(axis=1)
    return {
        "joint_positions_deg": {
            "min_per_joint": arrays["joint_positions_deg"].min(axis=0).tolist(),
            "max_per_joint": arrays["joint_positions_deg"].max(axis=0).tolist(),
        },
        "adjacent_state_joint_delta_deg": describe(delta),
        "implied_target_velocity_deg_s_at_dataset_fps": describe(delta * fps),
        "recorded_joint_speed_raw": describe(arrays["joint_speed_raw"]),
        "recorded_joint_speed_deg_s_if_sdk_rpm_definition_applies": describe(arrays["joint_speed_raw"] * 6),
        "state_update_timing": {
            "identical_full_state_adjacent_count": int(arrays["repeat_counts"][:, 0].sum()),
            "identical_full_state_adjacent_fraction": float(arrays["repeat_counts"][:, 0].sum() / len(delta)),
            "identical_joint_positions_adjacent_count": int(np.count_nonzero(max_delta == 0)),
            "identical_joint_positions_adjacent_fraction": float(np.mean(max_delta == 0)),
            "all_complete_distinct_state_update_gaps": gap_summary(arrays["state_update_gap_frames"], fps),
            "moving_complete_distinct_state_update_gaps": gap_summary(arrays["moving_update_gap_frames"], fps),
            "quiet_complete_distinct_state_update_gaps": gap_summary(arrays["quiet_update_gap_frames"], fps),
            "moving_filter": "At least one joint position changes between distinct full-state updates AND at least one raw joint_speed endpoint is nonzero",
            "quiet_filter": "Complement of moving_filter; this is a numerical classification, not verified physical stillness",
            "velocity_between_distinct_updates_on_nominal_grid": describe(arrays["state_update_velocity_deg_s"]),
            "max_timestamp_error_from_frame_index_div_fps_s": float(arrays["repeat_counts"][:, 1].max()),
        },
        "adjacent_transitions_exceeding_any_joint_delta_deg": {
            str(threshold): {"count": int(np.count_nonzero(max_delta > threshold)),
                             "fraction": float(np.mean(max_delta > threshold))}
            for threshold in (.5, 1., 2., 3., 5.)
        },
        "gripper_action_channel_7": {
            "count": int(len(gripper)), "min": float(gripper.min()), "max": float(gripper.max()),
            "quantiles": {name: float(np.quantile(gripper, q, method="linear")) for name, q in QUANTILES.items()},
            "below_1_count": int(np.count_nonzero(gripper < 1)),
            "below_1_fraction": float(np.mean(gripper < 1)),
            "equal_zero_count": int(np.count_nonzero(gripper == 0)),
            "below_zero_count": int(np.count_nonzero(gripper < 0)),
            "above_1000_count": int(np.count_nonzero(gripper > 1000)),
            "outside_1_to_1000_count": int(np.count_nonzero((gripper < 1) | (gripper > 1000))),
            "noninteger_count": int(np.count_nonzero(gripper != np.rint(gripper))),
        },
    }


def analyze_dataset(root: Path) -> tuple[dict, dict[str, np.ndarray]]:
    info_path = root / "meta" / "info.json"
    info_bytes = info_path.read_bytes()
    info = json.loads(info_bytes)
    fps = float(info["fps"])
    if fps != 30:
        raise ValueError(f"{root}: expected the trained 30 Hz dataset, got {fps}")
    files = sorted((root / "data").rglob("*.parquet"))
    if len(files) != info["total_episodes"]:
        raise ValueError(f"{root}: Parquet count differs from total_episodes")
    parts = {key: [] for key in (
        "joint_positions_deg", "joint_delta_deg", "joint_speed_raw", "gripper_action",
        "state_update_gap_frames", "moving_update_gap_frames", "quiet_update_gap_frames",
        "state_update_velocity_deg_s", "repeat_counts",
    )}
    max_locations = [None] * 7
    maxima = np.full(7, -np.inf)
    seen_episode_ids = set()
    frame_count = 0
    file_inventory_digest = hashlib.sha256()
    for number, path in enumerate(files, 1):
        table = pq.read_table(path, columns=["observation.state", "action", "episode_index", "frame_index", "timestamp"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        n = table.num_rows
        if n < 2 or state.shape != (n, 56) or action.shape != (n, 13):
            raise ValueError(f"{path}: unexpected episode/vector shape")
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            raise ValueError(f"{path}: nonfinite values; refusing to silently omit them")
        ids = np.unique(table["episode_index"].to_numpy())
        if len(ids) != 1 or int(ids[0]) in seen_episode_ids:
            raise ValueError(f"{path}: episode identity is ambiguous or duplicated")
        seen_episode_ids.add(int(ids[0]))
        if not np.array_equal(table["frame_index"].to_numpy(), np.arange(n)):
            raise ValueError(f"{path}: noncontiguous frame_index")
        positions = state[:, :7]
        delta = np.diff(positions, axis=0)  # Never concatenate episodes before differencing.
        parts["joint_positions_deg"].append(positions.copy())
        parts["joint_delta_deg"].append(delta)
        parts["joint_speed_raw"].append(state[:, 19:26].copy())
        parts["gripper_action"].append(action[:, 7].copy())
        changed = np.any(state[1:] != state[:-1], axis=1)
        changes = np.flatnonzero(changed) + 1
        gaps = np.diff(changes)
        update_delta = np.diff(positions[changes], axis=0)
        update_speed = state[changes, 19:26]
        moving = np.any(update_delta != 0, axis=1) & (
            np.any(update_speed[:-1] != 0, axis=1) | np.any(update_speed[1:] != 0, axis=1))
        parts["state_update_gap_frames"].append(gaps)
        parts["moving_update_gap_frames"].append(gaps[moving])
        parts["quiet_update_gap_frames"].append(gaps[~moving])
        parts["state_update_velocity_deg_s"].append(update_delta / (gaps[:, None] / fps))
        timestamps = table["timestamp"].to_numpy()
        grid_error = float(np.max(np.abs(timestamps - np.arange(n) / fps)))
        parts["repeat_counts"].append(np.array([[np.count_nonzero(~changed), grid_error]]))
        absolute = np.abs(delta)
        for joint in range(7):
            index = int(absolute[:, joint].argmax())
            if absolute[index, joint] > maxima[joint]:
                maxima[joint] = absolute[index, joint]
                max_locations[joint] = {
                    "joint_number": joint + 1, "dataset": root.name,
                    "relative_file": str(path.relative_to(root)), "episode_index": int(ids[0]),
                    "from_frame_index": index, "to_frame_index": index + 1,
                    "before_deg": float(positions[index, joint]),
                    "after_deg": float(positions[index + 1, joint]),
                    "delta_deg": float(delta[index, joint]),
                    "implied_velocity_deg_s": float(delta[index, joint] * fps),
                }
        frame_count += n
        stat = path.stat()
        # Inventory fingerprint, not a claimed content hash of all Parquet files.
        file_inventory_digest.update(f"{path.relative_to(root)}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
        if number % 100 == 0 or number == len(files):
            print(f"{root.name}: {number}/{len(files)} episodes", file=sys.stderr, flush=True)
    if frame_count != info["total_frames"]:
        raise ValueError(f"{root}: actual frame count differs from metadata")
    arrays = {key: np.concatenate(value, axis=0) for key, value in parts.items()}
    report = {
        "dataset": root.name, "root": str(root), "fps": fps,
        "episodes": len(files), "frames": frame_count,
        "within_episode_transitions": int(len(arrays["joint_delta_deg"])),
        "metadata_sha256": hashlib.sha256(info_bytes).hexdigest(),
        "file_name_size_mtime_inventory_sha256": file_inventory_digest.hexdigest(),
        "largest_adjacent_delta_locations_per_joint": max_locations,
        **summarize(arrays, fps),
    }
    return report, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Directory containing the four pull_out_* datasets")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "reports" / "demonstration_motion_stats.json")
    args = parser.parse_args()
    root = args.data_root.resolve()
    datasets, all_arrays = [], []
    for task in TASKS:
        report, arrays = analyze_dataset(root / task)
        datasets.append(report)
        all_arrays.append(arrays)
    combined = {key: np.concatenate([item[key] for item in all_arrays], axis=0) for key in all_arrays[0]}
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(root), "read_only_source_data": True,
        "scope": "Every Parquet row in the four datasets; no videos read; no hardware accessed",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "method": {
            "joint_position_source": "observation.state[0:7], in degrees",
            "joint_speed_source": "observation.state[19:26], recorded SDK values without unit reinterpretation",
            "joint_speed_optional_unit_conversion": "Official rm_joint_status_t documents RPM, so RPM * 6 yields deg/s; the conditional report does not change training/deployment inputs",
            "gripper_source": "action[7], recorded SDK position value",
            "adjacent_delta": "state[t+1,0:7] - state[t,0:7], within each episode only",
            "implied_target_velocity": "adjacent_delta_deg * 30; nominal 30 Hz playback, not measured motor speed",
            "quantile_method": "numpy.quantile(method='linear')",
            "joint_numbering": "1 through 7 in report tables; array indices are 0 through 6",
            "episode_boundaries": "Excluded before differencing; no artificial reset transitions included",
            "state_update_cadence": "Detect exact changes in all 56 state values; only intervals between two observed changes are complete intervals",
            "inventory_fingerprint": "Names, sizes and mtimes only; this is not a hash of Parquet contents",
        },
        "total_episodes": sum(item["episodes"] for item in datasets),
        "total_frames": sum(item["frames"] for item in datasets),
        "total_within_episode_transitions": sum(item["within_episode_transitions"] for item in datasets),
        "combined": summarize(combined, 30), "datasets": datasets,
        "limitations_and_use": [
            "These are demonstration ranges, not the robot's hardware or configured joint limits.",
            "Quantiles describe this dataset; no threshold is automatically written into runtime configuration.",
            "Recorded joint_speed channels are reported in SDK raw units; do not equate them to the finite-difference target velocity without confirming units.",
            "The conditional RPM-to-deg/s conversion follows current official documentation; the exact historical SDK/version and true recording timing have not been reconstructed.",
            "Repeated full-state rows produce staircase targets. Adjacent-frame delta * 30 is not the physical joint speed.",
            "Only synthetic frame_index/30 timestamps are present in these Parquet files; callback arrival time and physical update rate cannot be recovered exactly.",
            "Policy outputs may be outside demonstration ranges; these data are not a validation of model output safety or physical tracking.",
            "Force/current calibration, camera synchronization and true task success are outside this analysis.",
            "Absolute joint limits should be read from the actual controller and then reviewed; training min/max cannot substitute for controller limits.",
            "A tiny target step does not establish a safe initial transition; current feedback and actual tracking must also be checked.",
        ],
        "controller_limit_query_reference": {
            "source_url": CONTROLLER_DOC,
            "read_only_methods": ["rm_get_joint_min_pos", "rm_get_joint_max_pos", "rm_get_joint_max_speed"],
            "expected_result": "(return_code, per_joint_list); check code==0, seven finite values, and min<max",
            "executed_in_this_analysis": False,
        },
        "recorded_speed_unit_reference": {
            "source_url": JOINT_SPEED_DOC, "documented_unit": "RPM", "documented_precision": "0.01 RPM",
            "conversion_to_deg_s": "multiply by 6", "changes_to_training_input": False,
        },
        "collection_code_review": {
            "source_path": "get_data_codes/collect_vla_data.py",
            "historical_revision_proven": False,
            "default_argument": "--push_cycle_ms=20 (line 222)",
            "sdk_assignment": "cycle=cycle_ms with no division by 5 (line 471)",
            "documented_sdk_cycle_unit_ms": 5,
            "default_implied_push_interval_ms": 100,
            "default_implied_push_rate_hz": 10,
            "timestamp_export": "frame_index / args.fps, rather than sample.robot_timestamp (lines 370-374)",
            "interpretation": "Consistent with repeated states, but defaults do not establish the actual historical command-line arguments or true recording frame rate",
            "sdk_cycle_reference_url": "https://develop.realman-robotics.com/en/robot/apipython/classes/udpConfig/",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = report["combined"]["adjacent_state_joint_delta_deg"]["max_absolute_across_joints_per_frame"]
    print(json.dumps({"report": str(args.output), "episodes": report["total_episodes"],
                      "frames": report["total_frames"], "max_joint_delta_per_frame_deg": summary,
                      "gripper": report["combined"]["gripper_action_channel_7"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
