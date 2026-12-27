"""Freeze the exact RGB and state56 inputs used by a post-close estimator.

Use copied, already received frame histories and robot snapshots only. No
video decoding, hardware, online labels or retroactive nearest-frame search.
"""
from hashlib import sha256
from pathlib import Path

from ..design import name, number, require

CAMERAS = ("hand", "left", "right")
COLUMNS = {"joint": (0, 7), "gripper": (7, 8), "wrench": (13, 19)}


def _range(indices, stamps, cutoff_s, max_gap_s):
    require(len(indices) == len(stamps) > 0, "empty stream")
    for i, (seq, at) in enumerate(zip(indices, stamps)):
        require(type(seq) is int and seq >= 1, "missing sequence")
        number(at, "receipt time", high=cutoff_s)
        if i:
            require(seq == indices[i-1]+1 and 0 < at-stamps[i-1] <= max_gap_s,
                    "unobserved interval")
    return dict(first_index=indices[0], last_index=indices[-1],
                first_s=stamps[0], last_s=stamps[-1], valid=True)


def freeze(path, frames, states, *, episode_id, synthetic, cutoff_s, max_gap_s,
           max_image_skew_s, max_state_image_skew_s):
    """One NPZ per choice. Returns read-only arrays and replay signal references.

    Inputs match the deployment's CameraFrame and RobotSnapshot attributes.
    The estimator must consume the returned arrays before stamping its own
    result. The decision cutoff is taken after inference. Each limit is explicit.
    """
    import numpy as np

    name(episode_id, "episode")
    require(type(synthetic) is bool, "missing source")
    for limit in (max_gap_s, max_image_skew_s, max_state_image_skew_s):
        number(limit, "time tolerance", low=1e-6)
    number(cutoff_s, "input cutoff")
    raw = dict(episode_id=episode_id, synthetic=synthetic, input_cutoff_s=cutoff_s)
    seq = [v.sequence for v in states]
    times = [v.received_at_s for v in states]
    span = _range(seq, times, cutoff_s, max_gap_s)
    x = np.stack([v.raw_state for v in states])
    require(x.shape == (len(seq),56) and x.dtype.kind in "fiu" and np.isfinite(x).all()
            and ((0 <= x[:,7]) & (x[:,7] <= 1000)).all(), "invalid state56")
    require(np.any(x[:,13:19] != 0, axis=1).all(), "unavailable wrench")
    raw.update(state56=x, sequence=seq, received_at_s=times)
    signals = {k: span.copy() for k in COLUMNS}
    for role in CAMERAS:
        history = frames[f"observation.images.{role}_camera"]
        times = [v.captured_at_s for v in history]
        seq = [v.sequence for v in history]
        signals[role] = _range(seq, times, cutoff_s, max_gap_s)
        rgb = np.stack([v.rgb for v in history])
        require(rgb.ndim == 4 and rgb.shape[-1] == 3 and rgb.dtype == np.uint8 and rgb.size,
                "invalid RGB")
        raw[role], raw[role+"_s"], raw[role+"_sequence"] = rgb, times, seq
    last = [signals[r]["last_s"] for r in CAMERAS]
    require(max(last)-min(last) <= max_image_skew_s and
            max(abs(t-span["last_s"]) for t in last) <= max_state_image_skew_s,
            "unsynchronized views or feedback")
    path = Path(path)
    arrays = {k: np.asarray(v) for k, v in raw.items()}
    for v in arrays.values():
        v.flags.writeable = False
    with path.open("xb") as f:
        np.savez(f, **arrays)
    checksum = sha256(path.read_bytes()).hexdigest()
    for role, signal in signals.items():
        signal["ref"] = f"{path.name}#sha256={checksum}/{role}"
    return arrays, signals
