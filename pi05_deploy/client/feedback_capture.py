"""Optional post-session export of the existing SDK state buffer.

No SDK, motion commands, additional callback, worker or per-tick file write.
"""
from __future__ import annotations

from copy import deepcopy
from collections import deque
import json
import math
from pathlib import Path
import re

import numpy as np

from shared import clock

CAPACITY = 120_000  # Nominally 20 min at 100 Hz. An overflow is reported.
COLUMNS = {
    "joint_position": [0, 7], "plus_position": [7, 13], "force": [13, 19],
    "joint_speed": [19, 26], "zero_force": [26, 32], "plus_speed": [32, 38],
    "plus_angle": [38, 44], "plus_current": [44, 50], "plus_force": [50, 56],
}
PLUS_STATUS_FIELDS = ("system", "dof_state", "dof_error", "online_code")


class CommandTrace:
    """Keep SDK-returned joint targets and the exact pre-call feedback ID.

    Only touched by the existing dispatch worker until shutdown. Target is
    already a private copy at dispatch, never mutated by the SDK adapter.
    """

    def __init__(self):
        self.rows = deque(maxlen=CAPACITY)
        self.count = self.errors = 0

    def returned(self, target, state):
        try:
            self.rows.append((clock.monotonic(), state.sequence, target))
            self.count += 1
        except Exception:
            self.errors += 1

    def save(self, session):
        rows = list(self.rows)
        with (Path(session) / "joint_commands.npz").open("xb") as stream:
            np.savez(stream,
                     returned_at_s=np.asarray([r[0] for r in rows], dtype=np.float64),
                     state_sequence=np.asarray([r[1] for r in rows], dtype=np.int64),
                     target_joints_deg=np.asarray([r[2] for r in rows], dtype=np.float32).reshape(-1, 7),
                     overwritten=self.count - len(rows), errors=self.errors)


def _record_plus_status(config):
    enabled = config["robot"].get("record_plus_status", False)
    if type(enabled) is not bool:
        raise ValueError("robot.record_plus_status must be boolean")
    return enabled


def capture_config(config, args):
    directory = getattr(args, "capture_dir", None)
    episode = getattr(args, "episode_id", None)
    seconds = getattr(args, "inspect_seconds", 0)
    if not (math.isfinite(seconds) and 0 <= seconds <= 60):
        raise ValueError("--inspect-seconds must be in [0, 60]")
    if directory is None and episode is None and not seconds:
        return config
    if directory is None or episode is None:
        raise ValueError("Use --capture-dir and --episode-id together")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", episode):
        raise ValueError("Use an alphanumeric episode ID, with optional hyphens or underscores")
    _record_plus_status(config)
    root = Path(directory).resolve() / episode
    durable = deepcopy(config)
    durable["logging"]["root"] = str(root)
    durable["robot"]["feedback_history_capacity"] = CAPACITY
    durable["capture"] = {
        "schema": "rm75-feedback-1", "episode_id": episode, "mode": args.command,
        "task": args.task, "inspect_seconds": seconds,
        "requested_observations": getattr(args, "chunks", getattr(args, "requests", 1)),
    }
    # Atomic admission. A failed or interrupted attempt keeps its own directory.
    root.mkdir(parents=True, exist_ok=False)
    return durable


def _save_plus_status(session, rows, received, sequence):
    """Write independent RM+ telemetry with one row per retained state56."""
    columns = {}
    present_counts = {}
    for name in PLUS_STATUS_FIELDS:
        values = np.fromiter(
            (getattr(getattr(row, "plus_status", None), name, None) for row in rows),
            dtype=np.float64, count=len(rows),
        )
        present = np.isfinite(values)
        values[~present] = np.nan
        columns[name] = values
        columns[name + "_present"] = present
        present_counts[name] = int(present.sum())
    filename = "plus_status.npz"
    with (Path(session) / filename).open("xb") as out:
        np.savez(out, received_at_s=received, sequence=sequence, **columns)
    return dict(schema="rm75-plus-status-1", file=filename, present_counts=present_counts,
                missing="NaN with <field>_present=False", units="SDK native codes")


def save_feedback(session, buffer, config):
    record_plus = _record_plus_status(config)
    rows = buffer.history()
    stats = buffer.stats()
    received = np.fromiter((r.received_at_s for r in rows), dtype=np.float64)
    sequence = np.fromiter((r.sequence for r in rows), dtype=np.int64)
    state = np.empty((len(rows), 56), dtype=np.float32)
    for i, row in enumerate(rows):
        state[i] = row.raw_state
    missed = stats["valid_callback_count"] - len(rows)
    gaps = np.diff(received)
    expected_hz = config["robot"]["feedback_hz"]
    status = dict(
        **config["capture"], **stats, columns_start_stop=COLUMNS,
        requested_hz=expected_hz, force_coordinate=config["robot"]["force_coordinate"],
        clock="host perf_counter at callback entry, seconds", units="SDK native",
        retained=len(rows), overwritten=missed, capacity=config["robot"]["feedback_history_capacity"],
        max_interval_s=float(gaps.max()) if len(gaps) else None,
        intervals_over_two_periods=int(np.sum(gaps > 2 / expected_hz)),
        all_valid_callbacks_retained=bool(len(rows) and not missed and
                                         np.array_equal(sequence, np.arange(1, len(rows) + 1))),
        timestamps_increasing=bool(len(rows) and np.all(gaps > 0)),
    )
    # Presence of status is the commit marker. An interrupted file is not
    # accepted by the offline audit on its own.
    with (Path(session) / "feedback.npz").open("xb") as out:
        np.savez(out, received_at_s=received, sequence=sequence, state=state)
    if record_plus:
        status["plus_status"] = _save_plus_status(session, rows, received, sequence)
    if config['robot'].get('verify_arm_status'):
        modes = np.array([getattr(r, 'arm_mode', None) for r in rows], dtype=float)
        with (Path(session) / 'arm_modes.npz').open('xb') as out:
            np.savez(out, received_at_s=received, sequence=sequence, arm_mode=modes)
        status['arm_modes'] = dict(file='arm_modes.npz', reported=int(np.isfinite(modes).sum()))
    with (Path(session) / "feedback_status.json").open("x", encoding="utf-8") as out:
        json.dump(status, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")
    return status
