"""E0: a causal, read-only view of legacy camera observations and blind reviews.

The archive is for exploration only. Completed control prefixes select samples,
never label them. Only independent pointwise annotations enter model scoring.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
from random import Random
import tempfile


CAMERAS = ("left", "hand", "right")
MODES = ("single", "history", "multi")
STAGES = ("approach", "close", "lift", "separate")
OCCLUSION = ("clear", "partial", "blocked")
SPLITS = ("run_id", "batch_id", "split")
BALLOT = ("item", "target", "evidence")
LABELS = ("sample_id", "source", "witness", "stage", "occlusion", "relation",
          "success", "achieved_at_s")
PREDICTIONS = ("sample_id", "mode", "p0", "p1", "p2", "p3", "declared", "issued_at_s")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(data):
    return json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _number(value):
    if isinstance(value, bool):
        raise ValueError("expected a finite nonnegative number")
    n = float(value)
    if not math.isfinite(n) or n < 0:
        raise ValueError(f"expected a finite nonnegative number, got {value}")
    return n


def _write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path, fields, keys, expected):
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(fields):
            raise ValueError(f"unexpected header: {path}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"irregular CSV row: {path}:{reader.line_num}")
            key = tuple(row[field] for field in keys)
            if key in out:
                raise ValueError(f"duplicate entry {key}: {path}")
            out[key] = {k: v.strip() for k, v in row.items()}
    if set(out) != set(expected):
        raise ValueError(f"unexpected or missing rows in {path}. Keep all template rows.")
    return out


def _prefixes(folder, counters):
    # Match the audit in 审阅_20261213/runtime_review.py, not all saved predictions.
    feedback = None
    selected = []
    actions = 0
    with (folder / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            event = row["event"]
            if event == "prediction_feedback":
                feedback, actions = row, 0
            elif event == "model_action":
                actions += 1
            elif event == "chunk_complete":
                counters["all_completed_prefixes"] += 1
                if feedback and row.get("executed_steps") == 40 and row.get("stop_between_chunks") is True:
                    index = row["index"]
                    if (actions != 40 or type(index) is not int or index < 0
                            or (selected and index <= selected[-1][0])):
                        raise ValueError(f"invalid prefix index/action count in {folder}")
                    selected.append((index, feedback))
                feedback = None
    return selected


def _camera_times(folder, camera):
    path = folder / "video" / f"{camera}_camera_frames.csv"
    times = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            # cameras.py numbers captured frames from 1; video_recorder.py from 0.
            seq = int(row["capture_index"]) + 1
            if seq <= 0 or seq in times:
                raise ValueError(f"invalid capture index in {path}")
            times[seq] = _number(row["monotonic_time_s"])
    return times


def _key(camera):
    return f"observation.images.{camera}_camera"


def _timestamps(folder, index, feedback, times):
    meta = _read(folder / f"{index:05d}_prediction.json")
    timing = meta["observation_timing"]
    stamps = {}
    for camera in CAMERAS:
        seq = timing["frame_sequences"][_key(camera)]
        if type(seq) is not int or seq not in times[camera]:
            raise ValueError(f"missing exact camera sequence: {folder}/{index}/{camera}/{seq}")
        stamps[camera] = times[camera][seq]
    cutoff = max(stamps.values())
    received = _number(meta["client_timing"]["response_received_at_s"])
    state = _number(timing["state_received_at_s"])
    if (timing["state_sequence"] != feedback["observation_sequence"]
            or not max(state, cutoff) <= received <= _number(feedback["monotonic_s"])
            or abs(cutoff - min(stamps.values()) - _number(timing["image_skew_s"])) > 1e-6
            or abs(max(abs(state - t) for t in stamps.values())
                   - _number(timing["state_image_skew_s"])) > 1e-6):
        raise ValueError(f"camera/state/feedback timestamps do not align: {folder}/{index}")
    return stamps, received


def _image(path):
    import numpy as np
    from PIL import Image

    strip = Image.new("RGB", (224 * len(CAMERAS), 224))
    with np.load(path, allow_pickle=False) as archive:
        target = archive["prompt"].item()
        if not isinstance(target, str) or not target or target.lstrip().startswith(("=", "+", "-", "@")):
            raise ValueError(f"invalid target prompt: {path}")
        sizes = set()
        for col, camera in enumerate(CAMERAS):
            rgb = archive[_key(camera)]
            if rgb.dtype != np.uint8 or rgb.shape not in {(224, 224, 3), (720, 1280, 3)}:
                raise ValueError(f"unexpected image shape or type: {path}/{camera}")
            image = Image.fromarray(rgb)
            sizes.add(image.size)
            if image.size != (224, 224):
                image = image.resize((224, 126), Image.Resampling.BILINEAR)
            strip.paste(image, (224 * col, (224 - image.height) // 2))
    if len(sizes) != 1:
        raise ValueError(f"mixed camera formats: {path}")
    return target, strip, sizes.pop()[0]


def _samples(folder, frames, prefixes, history):
    status = _read(folder / "logging_status.json")
    if (status["writer_stopped"] is not True or status["writer_error"] is not None
            or status["dropped_events"] != 0):
        raise ValueError(f"event log may be incomplete: {folder}")
    times = {camera: _camera_times(folder, camera) for camera in CAMERAS}
    run = []
    recent = []
    for index, feedback in prefixes:
        stamps, received = _timestamps(folder, index, feedback, times)
        path = folder / f"{index:05d}_observation.npz"
        target, strip, width = _image(path)
        if run:
            prev = run[-1]
            if (target != prev["target"] or max(stamps.values()) <= prev["observed_at_s"]
                    or received <= prev["response_at_s"]
                    or any(stamps[c] < prev["view_at_s"][c] for c in CAMERAS)):
                raise ValueError(f"inconsistent run or noncausal history: {path}")
            if index != prev["index"] + 1:
                recent.clear()
        sid = sha256(f"{folder.name}/{index}".encode()).hexdigest()[:24]
        strip.save(frames / f"{sid}.png")
        recent = (recent + [sid])[-history:]
        run.append(dict(sample_id=sid, run_id=folder.name, index=index, target=target,
                        source_width=width, frame_sha256=sha256(strip.tobytes()).hexdigest(),
                        view_at_s=stamps, observed_at_s=max(stamps.values()),
                        response_at_s=received, history=recent, source_sha256=sha256(path.read_bytes()).hexdigest()))
    return run


def _sheet(sample, mode, camera, frames):
    from PIL import Image

    ids = sample["history"] if mode != "single" else [sample["sample_id"]]
    width = 672 if mode == "multi" else 224
    x = 0 if mode == "multi" else CAMERAS.index(camera) * 224
    result = Image.new("RGB", (width, 224 * len(ids)))
    for i, sid in enumerate(ids):
        with Image.open(frames / f"{sid}.png") as strip:
            result.paste(strip.crop((x, 0, x + width, 224)), (0, 224 * i))
    return result


def _ballots(out, rng, anchors, camera, raters):
    # Never give the same reviewer two cutoffs or two modalities from one run.
    assignments = {}
    for replica in range(raters):
        rotation = list(range(len(anchors)))
        rng.shuffle(rotation)
        for column in range(3):
            name = f"r{replica * 3 + column + 1:02d}"
            folder = out / "blind" / name
            folder.mkdir(parents=True)
            rows = []
            mapping = {}
            for sample, offset in zip(anchors, rotation):
                mode = MODES[(column + offset) % 3]
                item = f"b{rng.getrandbits(64):016x}"
                sheet = _sheet(sample, mode, camera, out / "frames")
                sheet.save(folder / f"{item}.png")
                mapping[item] = [sample["sample_id"], mode]
                rows.append(dict(item=item, target=sample["target"]))
            rng.shuffle(rows)
            _write_csv(folder / "ballot.csv", BALLOT, rows)
            assignments[name] = mapping
    return assignments


def _modes(sample, history):
    return MODES if len(sample["history"]) == history else ("single",)


def _manifest_runs(path, frames, history):
    from PIL import Image
    from .design import CONDITIONS, SEALED, keys, name, number, require

    by_run = defaultdict(list)
    batches = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            item = json.loads(line)
            keys(item, ("run_id", "batch_id", "split", "index", "condition", "target", "decision_at_s",
                        "views", "view_at_s"))
            for field in ("views", "view_at_s"):
                keys(item[field], CAMERAS)
            run_id, index = name(item["run_id"], "run_id"), item["index"]
            target = name(item["target"], "target")
            batch, split = name(item["batch_id"], "batch_id"), item["split"]
            require(all(not s.startswith(("=", "+", "-", "@")) for s in (run_id, target, batch)),
                    "invalid spreadsheet field")
            require(type(index) is int and index >= 0, "invalid frame index")
            require(split in ("train", "dev", "test", "exclude"), "unknown split")
            require(item["condition"] in (*CONDITIONS, "natural"), "unknown condition")
            require(item["condition"] != SEALED or split in ("test", "exclude"),
                    "reserved combination cannot enter development")
            if split != "exclude":
                require(batches.setdefault(batch, split) == split, "reset batch crosses splits")
            run = by_run[run_id]
            stamps = {c: number(item["view_at_s"][c], c) for c in CAMERAS}
            cutoff = max(stamps.values())
            decision = number(item["decision_at_s"], "decision_at_s")
            require(cutoff <= decision, "future frame at decision")
            previous = []
            if run:
                prev = run[-1]
                require(all(prev[k] == item[k] for k in ("target", "batch_id", "split", "condition")),
                        "run metadata changed")
                require(index > prev["index"] and cutoff > prev["observed_at_s"]
                        and decision > prev["decision_at_s"]
                        and all(stamps[c] >= prev["view_at_s"][c] for c in CAMERAS),
                        "backwards frame order")
                if index == prev["index"] + 1:
                    previous = prev["history"]
            strip = Image.new("RGB", (672, 224))
            for col, camera in enumerate(CAMERAS):
                file = (path.parent / item["views"][camera]).resolve()
                require(file.is_relative_to(path.parent), "place images under manifest directory")
                with Image.open(file) as image:
                    require(image.format == "PNG" and image.size == (224, 224) and image.mode == "RGB",
                            "expected 224x224 RGB PNG")
                    strip.paste(image, (col * 224, 0))
            sid = sha256(f"{run_id}/{index}".encode()).hexdigest()[:24]
            strip.save(frames / f"{sid}.png")
            run.append(dict(sample_id=sid, run_id=run_id, index=index, target=target,
                            batch_id=batch, split=split, condition=item["condition"],
                            source_width=224, frame_sha256=sha256(strip.tobytes()).hexdigest(),
                            view_at_s=stamps, observed_at_s=cutoff, decision_at_s=decision,
                            history=(previous + [sid])[-history:]))
    yield from by_run.values()


def _logs_runs(logs, frames, history, counters):
    for event_file in sorted(logs.glob("*_run_*/events.jsonl")):
        counters["run_event_files"] += 1
        folder = event_file.parent
        selected = _prefixes(folder, counters)
        if selected:
            yield _samples(folder, frames, selected, history)


def pack(logs, out, *, history=3, camera="hand", seed=1215, raters=2):
    """Create a new pack. A failed validation leaves no partial pack."""
    logs, out = Path(logs).resolve(), Path(out).resolve()
    if not logs.is_dir() or out.is_relative_to(logs):
        raise ValueError("use a logs directory and a new destination outside it")
    return _build_pack(logs, out, history, camera, seed, raters, from_manifest=False)


def import_frames(manifest, out, *, history=3, camera="hand", seed=1215, raters=2):
    return _build_pack(Path(manifest).resolve(), Path(out).resolve(), history, camera, seed, raters,
                       from_manifest=True)


def _build_pack(source, out, history, camera, seed, raters, *, from_manifest):
    if out.exists():
        raise ValueError("use a new destination")
    if history < 2 or raters < 2 or camera not in CAMERAS:
        raise ValueError("use history >= 2, raters >= 2 and a named camera")
    out.parent.mkdir(exist_ok=True, parents=True)
    counters = Counter()
    rng = Random(seed)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp) / "pack"
        frames = work / "frames"
        frames.mkdir(parents=True)
        samples, anchors = [], []
        runs = (_manifest_runs(source, frames, history) if from_manifest else
                _logs_runs(source, frames, history, counters))
        splits = []
        for run in runs:
            first = run[0]
            splits.append({k: first.get(k, "") for k in SPLITS})
            counters["runs"] += 1
            samples.extend(run)
            paired = [sample for sample in run if len(sample["history"]) == history]
            if paired and first.get("split") not in ("test", "exclude"):
                anchors.append(rng.choice(paired))
            counters["comparable_prefixes"] += len(paired)
        if not samples:
            raise ValueError("no eligible samples")
        counters.update(samples=len(samples), blind_anchors=len(anchors),
                        reviewers=3 * raters if anchors else 0,
                        raw_resized=sum(s["source_width"] != 224 for s in samples))
        ballots = _ballots(work, rng, anchors, camera, raters) if anchors else {}
        _write_csv(work / "splits.csv", SPLITS, splits)
        _write_csv(work / "labels.csv", LABELS, (dict(sample_id=s["sample_id"]) for s in samples))
        _write_csv(work / "predictions.csv", PREDICTIONS,
                   (dict(sample_id=s["sample_id"], mode=m) for s in samples for m in _modes(s, history)))
        meta = dict(schema="pinexp-e0-1", exploratory_only=True, history=history, seed=seed,
                    camera=camera, counters=counters, samples=samples, ballots=ballots)
        (work / "index.json").write_text(_dump(meta), encoding="utf-8")
        work.rename(out)
    return dict(out=str(out), exploratory_only=True, **counters)


def _choice(value, choices):
    if value == "":
        return None
    if value not in choices:
        raise ValueError(f"expected one of {tuple(choices)}, got {value!r}")
    return value


def _class(value, n):
    return None if value == "" else int(_choice(value, tuple(map(str, range(n)))))


def _rate(n, d):
    return n / d if d else None


def _reviews(folder, meta, samples):
    responses = defaultdict(list)
    for name, mapping in meta["ballots"].items():
        if not name.startswith("r") or not name[1:].isdigit():
            raise ValueError("invalid reviewer name")
        path = folder / "blind" / name / "ballot.csv"
        rows = _read_csv(path, BALLOT, ("item",), [(item,) for item in mapping])
        runs = set()
        for (item,), row in rows.items():
            sid, mode = mapping[item]
            sample = samples[sid]
            if (sample["run_id"] in runs or row["target"] != sample["target"]
                    or mode not in MODES or len(sample["history"]) != meta["history"]):
                raise ValueError(f"reviewer repetition or mismatched target: {path}")
            runs.add(sample["run_id"])
            responses[sid, mode].append(_class(row["evidence"], 5))
    result = {}
    for mode in MODES:
        groups = [votes for (_, m), votes in responses.items() if m == mode]
        all_votes = [v for group in groups for v in group]
        submitted = [v for v in all_votes if v is not None]
        pairs = [(a, b) for g in groups for a, b in combinations(g, 2)
                 if a is not None and b is not None]
        known = [(a, b) for a, b in pairs if 4 not in (a, b)]
        result[mode] = dict(
            anchors=len(groups), expected=len(all_votes), submitted=len(submitted),
            missing=len(all_votes) - len(submitted), no_evidence=submitted.count(4),
            decidable_rate=_rate(sum(v != 4 for v in submitted), len(submitted)),
            pairs=len(pairs), disagreement=_rate(sum(a != b for a, b in pairs), len(pairs)),
            decidable_pairs=len(known),
            decidable_disagreement=_rate(sum(a != b for a, b in known), len(known)))
    return result


def _label(row, sample):
    source = _choice(row["source"], ("independent", "same_source"))
    stage = _choice(row["stage"], STAGES)
    occlusion = _choice(row["occlusion"], OCCLUSION)
    relation = _class(row["relation"], 4)
    success = _class(row["success"], 2)
    onset = _number(row["achieved_at_s"]) if row["achieved_at_s"] else None
    if (relation is not None or success is not None or onset is not None) and source is None:
        raise ValueError("relation and outcome labels require source")
    if source == "independent" and not row["witness"]:
        raise ValueError("independent labels require a witness record ID")
    if success == 1 and relation not in (None, 2):
        raise ValueError("verified success conflicts with relation")
    if onset is not None and (success != 1 or onset > sample["observed_at_s"]):
        raise ValueError("achieved_at_s must be verified on a positive frame, at or before cutoff")
    if source != "independent":
        relation = success = onset = None
    return dict(stage=stage, occlusion=occlusion, relation=relation, success=success,
                onset=onset, source=source, run=sample["run_id"], time=sample["observed_at_s"])


def _prediction(row, sample):
    raw = [row[f"p{i}"] for i in range(4)]
    p = None
    if any(raw):
        if not all(raw):
            raise ValueError("predictions need all four probabilities")
        p = [_number(v) for v in raw]
        if max(p) > 1 or abs(sum(p) - 1) > 1e-6:
            raise ValueError("invalid joint probabilities")
        p = [v / sum(p) for v in p]
    declared = _class(row["declared"], 2)
    issued = _number(row["issued_at_s"]) if row["issued_at_s"] else None
    if issued is not None and (declared is None or issued < sample["observed_at_s"]):
        raise ValueError("issued_at_s must accompany a declaration and be at or after cutoff")
    return dict(p=p, declared=declared, issued=issued)


def _belief(rows):
    matrix = [[0] * 4 for _ in range(4)]
    bins = [[] for _ in range(10)]
    losses, brier = [], []
    zero = 0
    for r in rows:
        y, p = r["relation"], r["p"]
        if y is None or p is None:
            continue
        pred = max(range(4), key=p.__getitem__)
        matrix[y][pred] += 1
        if p[y] == 0:
            zero += 1
        else:
            losses.append(-math.log(p[y]))
        brier.append(sum((a - (k == y)) ** 2 for k, a in enumerate(p)))
        bins[min(9, int(p[pred] * 10))].append((p[pred], pred == y))
    n = len(brier)
    table = []
    for i, b in enumerate(bins):
        if b:
            confidence = sum(v[0] for v in b) / len(b)
            accuracy = sum(v[1] for v in b) / len(b)
            table.append(dict(bin=i, n=len(b), confidence=confidence, accuracy=accuracy))
    return dict(samples=len(rows), runs=len({r["run"] for r in rows}),
                annotated=sum(r["relation"] is not None for r in rows),
                predicted=sum(r["p"] is not None for r in rows), scored=n,
                confusion_true_by_predicted=matrix, accuracy=_rate(sum(matrix[i][i] for i in range(4)), n),
                nll=None if zero else _rate(sum(losses), n), zero_true_probability=zero,
                brier=_rate(sum(brier), n), calibration=table,
                ece=_rate(sum(b["n"] * abs(b["confidence"] - b["accuracy"]) for b in table), n))


def _declarations(rows):
    errors = [r for r in rows if r["declared"] == 1 and r["success"] == 0]
    verified = [r for r in rows if r["declared"] == 1 and r["success"] is not None]
    positives = [r for r in rows if r["success"] == 1 and r["declared"] is not None]
    misses = sum(r["declared"] == 0 for r in positives)
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["run"]].append(r)
    delays = {}
    for run, frames in by_run.items():
        issued = [r["issued"] for r in sorted(frames, key=lambda row: row["time"])
                  if r["issued"] is not None]
        if issued != sorted(issued):
            raise ValueError("issued_at_s must be monotonic within each run and mode")
        onsets = {r["onset"] for r in frames if r["onset"] is not None}
        if len(onsets) > 1:
            raise ValueError("multiple completion onsets within the same run")
        if not onsets:
            continue
        onset = onsets.pop()
        if any(r["success"] == 1 and r["time"] < onset for r in frames):
            raise ValueError("verified success precedes first completion")
        # Only give latency for an observed first hit, never impute a clock value.
        for r in sorted(frames, key=lambda row: row["time"]):
            if r["time"] < onset:
                continue
            if r["declared"] is None or (r["declared"] == 1 and r["success"] is None):
                break
            if r["declared"] == 1 and r["success"] == 1:
                if r["issued"] is not None:
                    delays[run] = r["issued"] - onset
                break
    return dict(assessed=sum(r["declared"] is not None for r in rows),
                verified_assessments=sum(r["declared"] is not None and r["success"] is not None for r in rows),
                declarations=sum(r["declared"] == 1 for r in rows), verified_declarations=len(verified),
                incorrect=len(errors), incorrect_share=_rate(len(errors), len(verified)),
                runs_with_incorrect=len({r["run"] for r in errors}),
                verified_positive_assessments=len(positives), missed=misses,
                missed_share=_rate(misses, len(positives)), first_detection_delay_s=delays,
                mean_first_detection_delay_s=_rate(sum(delays.values()), len(delays)))


def score(pack, *, predictions=None):
    folder = Path(pack)
    meta = _read(folder / "index.json")
    if meta["schema"] != "pinexp-e0-1":
        raise ValueError("unknown evidence pack version")
    samples = {s["sample_id"]: s for s in meta["samples"]}
    if len(samples) != len(meta["samples"]):
        raise ValueError("duplicate sample ID")
    labels = _read_csv(folder / "labels.csv", LABELS, ("sample_id",), [(sid,) for sid in samples])
    expected = [(sid, m) for sid, s in samples.items() for m in _modes(s, meta["history"])]
    pred = _read_csv(Path(predictions) if predictions else folder / "predictions.csv", PREDICTIONS, ("sample_id", "mode"), expected)
    by_mode = {m: {} for m in MODES}
    for sid, mode in expected:
        s = samples[sid]
        prediction = _prediction(pred[sid, mode], s)
        if "split" in s and s["split"] != "test":
            if any(v is not None for v in prediction.values()):
                raise ValueError("imported manifest predictions must be restricted to the test split")
            continue
        by_mode[mode][sid] = {**_label(labels[sid,], s), **prediction}
    common = {sid for sid in samples if all(sid in group and group[sid]["p"] is not None
                                            for group in by_mode.values())}
    results = {}
    for mode, group in by_mode.items():
        rows = list(group.values())
        results[mode] = dict(
            belief=_belief(rows), matched_belief=_belief([r for sid, r in group.items() if sid in common]),
            declarations=_declarations(rows))
        for key in ("occlusion", "stage"):
            results[mode]["by_" + key] = {
                value: _belief([r for r in rows if (r[key] or "unknown") == value])
                for value in sorted({r[key] or "unknown" for r in rows})}
    return dict(exploratory_only=True, archive=meta["counters"], blind=_reviews(folder, meta, samples),
                scoring_scope="test" if any("split" in s for s in samples.values()) else "legacy_archive",
                label_sources=Counter(r["source"] or "missing" for r in by_mode["single"].values()),
                modes=results)


def _pack_cmd(args):
    options = dict(history=args.history, camera=args.camera, seed=args.seed, raters=args.raters)
    if hasattr(args, "manifest"):
        report = import_frames(args.manifest, args.out, **options)
    else:
        report = pack(args.logs, args.out, **options)
    print(_dump(report), end="")


def _score_cmd(args):
    report = score(args.pack, predictions=args.predictions)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(_dump(report))
        print(_dump(dict(out=str(args.out), archive=report["archive"])), end="")
    else:
        print(_dump(report), end="")


def add_commands(subparsers):
    p = subparsers.add_parser("evidence-pack", help="E0 只读提取旧日志，生成盲评图和空白标签表")
    p.add_argument("--logs", type=Path, required=True)
    manifest = subparsers.add_parser("evidence-import", help="从有时间戳的三视角 PNG 清单建立新数据包")
    manifest.add_argument("--manifest", type=Path, required=True)
    for command in (p, manifest):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--history", type=int, default=3)
        command.add_argument("--camera", choices=CAMERAS, default="hand")
        command.add_argument("--seed", type=int, default=1215)
        command.add_argument("--raters", type=int, default=2, help="每项每种视图的评者数，最少 2")
        command.set_defaults(func=_pack_cmd)
    p = subparsers.add_parser("evidence-score", help="E0 汇总盲评分歧，按独立逐帧标签评估模型")
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--predictions", type=Path, help="替代空白预测表")
    p.add_argument("--out", type=Path)
    p.set_defaults(func=_score_cmd)
