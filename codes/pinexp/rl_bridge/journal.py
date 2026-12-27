"""Read-only reconciliation of the online journal, original inputs and later labels."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from ..design import digest, keys, number, require
from ..mbrl import replay
from .capture import CAMERAS, COLUMNS
from .runtime import validate_trace


def _inputs(folder, row):
    import numpy as np

    refs = row["decision"]["signals"]
    filename = refs["hand"]["ref"].split("#")[0]
    require(filename == Path(filename).name and filename.endswith(".npz"), "invalid archive name")
    path = folder/filename
    require(path.resolve().parent == folder.resolve(), "input outside journal folder")
    checksum = sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as raw:
        require(raw["episode_id"].item() == row["episode_id"]
                and raw["synthetic"].item() is row["synthetic"], "wrong sample source")
        cutoff = number(raw["input_cutoff_s"].item(), "input cutoff",
                        high=row["decision"]["cutoff_s"])
        x = raw["state56"]
        require(x.shape == (len(raw["sequence"]), 56) and np.isfinite(x).all(),
                "invalid feedback archive")
        for k in (*CAMERAS, *COLUMNS):
            signal = refs[k]
            require(signal["ref"] == f"{filename}#sha256={checksum}/{k}", "input checksum mismatch")
            if k in CAMERAS:
                seq, stamps = raw[k+"_sequence"], raw[k+"_s"]
                rgb = raw[k]
                require(rgb.ndim == 4 and len(rgb) == len(seq) and rgb.shape[-1] == 3
                        and rgb.dtype == np.uint8, "invalid camera archive")
            else:
                seq, stamps = raw["sequence"], raw["received_at_s"]
            require(len(seq) == len(stamps) > 0 and (np.diff(seq) == 1).all()
                    and (np.diff(stamps) > 0).all() and stamps[-1] <= cutoff
                    and [seq[0], seq[-1], stamps[0], stamps[-1]] ==
                    [signal[k] for k in ("first_index","last_index","first_s","last_s")],
                    "input interval mismatch")


def read(path, *, snapshot=None):
    """Return a completed row only if both the event stream and raw inputs match.

    For an interrupted attempt the caller retains the journal and the exclusion
    reason. The last recorded intent does not imply that a command was sent.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        stream = [json.loads(line) for line in f]
    require(stream and stream[-1]["event"] == "completed", "interrupted or truncated journal")
    row = stream[-1]["payload"]
    validate_trace(row)
    t = row["trace"]
    expected = ["start", "capture", "frozen"]
    values = [None, t["input"], row["decision"]]
    if row["advice"] is not None:
        require(snapshot is not None and snapshot["version"] == row["collector"]
                and snapshot["bridge_release"] == digest(t["release"])
                and snapshot["config"] == t["config"]
                and snapshot["round"]+1 == row["round"], "missing or wrong frozen policy")
        expected.append("advice")
        values.append(replay.replay(snapshot, row["decision"], synthetic=row["synthetic"]))
        require(digest(values[-1]) == digest(row["advice"]), "policy replay mismatch")
    for leg in t["legs"]:
        expected.extend(["intent", "receipt", "feedback"])
        values.extend([{k: leg[k] for k in ("request", "selected_s", "source", "propensity")},
                       leg["receipt"], leg["result"]])
    require([e["event"] for e in stream] == expected+["completed"], "event sequence changed")
    start = stream[0]["payload"]
    require(all(start[k] == row[k] for k in start if k not in
                ("trace", "execution", "decision", "closure_status", "advice"))
            and all(start["trace"][k] == t[k] for k in start["trace"]
                    if k not in ("legs", "status")), "start identity changed")
    require(row["review"] == replay.template()["review"], "online label contamination")
    last = 0
    for event in stream:
        last = number(event["at_s"], "journal clock", low=last)
    for event, value in zip(stream[1:-1], values[1:]):
        require(digest(event["payload"]) == digest(value), "journal payload changed")
    _inputs(path.parent, row)
    return row


def reviewed(path, annotation, *, snapshot=None):
    """Attach independent first-action evidence without touching the online file."""
    row = read(path, snapshot=snapshot)
    keys(annotation, ("episode_id", "seal", "review", "provenance"))
    require(annotation["episode_id"] == row["episode_id"]
            and annotation["seal"] == row["trace"]["seal"], "wrong review target")
    keys(annotation["review"], replay.template()["review"])
    independent = "synthetic_oracle" if row["synthetic"] else "independent_measurement"
    if annotation["review"]["independent"] is True:
        require(annotation["provenance"] == independent, "self review is not independent")
    row["review"] = dict(annotation["review"])
    validate_trace(row)
    return row
