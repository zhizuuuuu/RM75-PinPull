"""Convert closed capture sessions to causal, unlabelled fusion input.
Uses only the offline log checker in the sibling deployment source tree.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import tempfile

from . import design, evidence as ev, fusion
from .design import number, require

HEADER = ["episode_id", "batch_id", "split", "condition"]
DEPLOY = Path(__file__).resolve().parents[2] / "pi05_deploy"


def _checker():
    # Load a known, read-only tool by source path. No SDK or robot imports.
    path = DEPLOY / "scripts/audit_capture.py"
    require(path.is_file(), "run from the project source tree with pi05_deploy")
    spec = importlib.util.spec_from_file_location("pinexp_capture_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.audit


def _groups(path):
    rows, batches = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == HEADER, "expected " + ",".join(HEADER))
        for row in reader:
            design.keys(row, HEADER)
            eid = design.name(row["episode_id"], "episode_id")
            require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", eid) and eid not in rows,
                    "invalid or duplicate episode_id")
            batch = design.name(row["batch_id"], "batch_id")
            group = row["split"]
            require(group in ("train", "dev", "test", "exclude"), "unknown split")
            require(row["condition"] in ("natural", *design.CONDITIONS), "unknown condition")
            if group != "exclude":
                require(batches.setdefault(batch, group) == group, "batch crosses splits")
                require(not row["condition"].startswith("masked"),
                        "unmodified camera inputs cannot represent a masked intervention")
            rows[eid] = row
    require(any(r["split"] != "exclude" for r in rows.values()), "no included runs")
    return rows


def _session(folder, fields, destination, size, audit, decode):
    eid = fields["episode_id"]
    report = audit(folder, decode=decode)
    require(report["status"] == "record_checks_passed" and not report["errors"],
            f"{eid} needs review: {report['errors']}")
    require(report["episode_id"] == eid and report["mode"] in ("predict", "run"),
            f"{eid} needs predict/run observations, with matching episode ID")
    status = design.load_json(folder/"feedback_status.json")
    origin = status.get("synthetic", False)
    require(type(origin) is bool, f"invalid data source for {eid}")
    target = design.load_json(DEPLOY/"configs/tasks.json")[status["task"]]
    times = {c: ev._camera_times(folder, c) for c in ev.CAMERAS}
    root = destination/"images"/eid
    root.mkdir(parents=True)
    records, trace = [], []
    for index in range(report["observation_count"]):
        meta = design.load_json(folder/f"{index:05d}_prediction.json")
        timing = meta["observation_timing"]
        sequences = timing["frame_sequences"]
        stamps = {c: times[c][sequences[ev._key(c)]] for c in ev.CAMERAS}
        # build_observation logs max(now - camera_time) over the three views.
        # Its measured observation cutoff is exactly min(camera_time) + max_age.
        # This is the pre-inference input cutoff, never a guessed motor time.
        decision = min(stamps.values()) + number(timing["frame_age_s"], "frame_age_s")
        response = number(meta["client_timing"]["response_received_at_s"], "response_received_at_s")
        require(max(max(stamps.values()), timing["state_received_at_s"]) <= decision <= response,
                f"{eid}/{index} inconsistent decision cutoff")
        path = folder/f"{index:05d}_observation.npz"
        prompt, strip, width = ev._image(path)
        require(prompt == target, f"{eid}/{index} target differs from capture configuration")
        views = {}
        for j, cam in enumerate(ev.CAMERAS):
            dest = root / f"{index:05d}-{cam}.png"
            strip.crop((j*size, 0, (j+1)*size, size)).save(dest)
            views[cam] = dest.relative_to(destination).as_posix()
        records.append(dict(run_id=eid, index=index, views=views, view_at_s=stamps,
                            target=target, decision_at_s=decision, batch_id=fields["batch_id"],
                            split=fields["split"], condition=fields["condition"]))
        trace.append(dict(index=index, capture_sequences=sequences, width=width,
                          snapshot_sequence=timing["state_sequence"],
                          source_sha256=sha256(path.read_bytes()).hexdigest()))
    report["source_observations"] = trace
    return records, report, origin


def convert(raw, groups, out, *, max_age_s, wrench, history=3, decode=False):
    source, root = Path(raw).resolve(), Path(out).resolve()
    require(source.is_dir() and source.parent == root.parent and source != root,
            "raw and out must be sibling directories")
    require(not root.exists(), "choose a new output directory")
    require(number(max_age_s, "max_age_s") > 0 and wrench in fusion.WRENCH, "invalid input settings")
    rows = _groups(Path(groups))
    sessions, records, reports, origins = {}, [], {}, set()
    audit = _checker()
    with tempfile.TemporaryDirectory(prefix=".fusion-import-", dir=root.parent) as tmp:
        dest = Path(tmp)
        for eid, fields in rows.items():
            if fields["split"] == "exclude":
                continue
            trial = source/eid
            require(trial.resolve().parent == source and trial.is_dir(), f"missing trial {eid}")
            choices = [p for p in trial.iterdir() if p.is_dir() and (p/"config.json").is_file()]
            require(len(choices) == 1 and choices[0].resolve().parent == trial,
                    f"{eid} requires exactly one session")
            folder = choices[0]
            frames, report, origin = _session(folder, fields, dest, 224, audit, decode)
            origins.add(origin)
            require(len(origins) == 1, "mixed synthetic and real captures")
            sessions[eid] = folder.relative_to(source).as_posix()
            records.extend(frames)
            reports[eid] = report
        synthetic = origins.pop()
        manifest = dest/"frames.jsonl"
        with manifest.open("x", encoding="utf8") as f:
            for item in records:
                f.write(design.canonical(item) + "\n")
        fusion._write(dest/"feedback.json", dict(synthetic=synthetic,
                                               raw_sibling=source.name, sessions=sessions))
        ev.import_frames(manifest, dest/"pack", history=history, camera="hand")
        # Validate the actual archive and causal sensor joins before publishing.
        ds = fusion.Dataset(dest/"pack", dest/"feedback.json", max_age_s=max_age_s, wrench=wrench)
        summary = dict(synthetic=synthetic, records=len(records), sessions=len(sessions),
                       labels_supplied=0, max_age_s=max_age_s, wrench=wrench, history=history,
                       windows={k: len(ds.archive.subset(k, "multi")) for k in ("train","dev","test")},
                       excluded=[key for key in rows if key not in sessions],
                       unassigned_dirs=sorted(p.name for p in source.iterdir()
                                              if p.is_dir() and p.name not in rows))
        fusion._write(dest/"audit.json", dict(**summary, reports=reports,
                                            alignment=ds.alignment, archive=ds.digest))
        ev._write_csv(dest/"groups.csv", HEADER, rows.values())
        root.mkdir()
        for child in dest.iterdir():
            child.rename(root / child.name)
    return summary


def main():
    parser = argparse.ArgumentParser(description="把已封存的原始会话转为未标注的视觉与反馈数据包")
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--groups", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-age-s", required=True, type=float)
    parser.add_argument("--wrench", required=True, choices=fusion.WRENCH)
    parser.add_argument("--history", type=int, default=3)
    parser.add_argument("--decode-video", action="store_true")
    args = parser.parse_args()
    print(ev._dump(convert(args.raw, args.groups, args.out, max_age_s=args.max_age_s,
                           wrench=args.wrench, history=args.history, decode=args.decode_video)))


if __name__ == "__main__":
    main()
