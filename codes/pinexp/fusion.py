"""Offline, paired M1–M5 ablations over independently labelled causal windows.

No device access. The input is an imported evidence archive plus a map of
run IDs to the deployment client's recorded state56 feedback directories.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from . import design, evidence as ev, vision
from .design import number, require

MODES = {"M1": "single", "M2": "history", "M3": "multi", "M4": None, "M5": "multi"}
NO_FORCE = "M5-no-force"
WRENCH = {"force": [13, 19], "zero_force": [26, 32]}
SCHEMA = "pinexp-fusion-1"


def _write(path, obj):
    with Path(path).open("x", encoding="utf8") as stream:
        stream.write(ev._dump(obj))


def _read_feedback(folder, run, wrench, synthetic):
    import numpy as np

    status = design.load_json(folder / "feedback_status.json")
    require(status["schema"] == "rm75-feedback-1" and status["episode_id"] == run,
            f"incorrect feedback session for {run}")
    require(status.get("synthetic", False) is synthetic, "do not mix synthetic and real sessions")
    require(status["timestamps_increasing"] is True and status["all_valid_callbacks_retained"] is True,
            f"missing or unordered feedback for {run}")
    columns = status["columns_start_stop"]
    require(columns["joint_position"] == [0, 7] and columns["plus_position"] == [7, 13]
            and columns[wrench] == WRENCH[wrench], "unexpected state56 mapping")
    with np.load(folder / "feedback.npz", allow_pickle=False) as data:
        t, seq, state = data["received_at_s"], data["sequence"], data["state"]
    require(t.ndim == 1 and len(t) == status["retained"] and len(t)
            and np.isfinite(t).all() and t[0] >= 0 and (np.diff(t) > 0).all()
            and np.array_equal(seq, np.arange(1, len(t)+1)), "invalid callback clock or sequence")
    require(state.shape == (len(t), 56) and np.isfinite(state).all(), "invalid state56")
    a, b = WRENCH[wrench]
    return t, np.concatenate([state[:, :8], state[:, a:b]], axis=1), status["force_coordinate"]


class Dataset:
    def __init__(self, pack, feedback_map, *, max_age_s, wrench="force"):
        import numpy as np

        require(wrench in WRENCH, "unknown wrench channel")
        require(number(max_age_s, "max_age_s") > 0, "need positive age limit")
        self.wrench, self.age = wrench, max_age_s
        self.archive = data = vision._Archive(pack, None)
        require(data.camera == "hand", "use a wrist camera evidence pack")
        runs = {}
        for sid, item in data.samples.items():
            run = item["run_id"]
            require("decision_at_s" in item and "split" in item,
                    "use evidence-import with independently labelled runs")
            if data.groups[run] == "exclude":
                continue
            require(item["condition"] != design.SEALED or data.groups[run] == "test",
                    "sealed combination in development")
            runs.setdefault(run, []).append(sid)
        path = Path(feedback_map).resolve()
        mapping = design.load_json(path)
        design.keys(mapping, ("synthetic", "sessions"), ("raw_sibling",))
        session_root = path.parent
        if "raw_sibling" in mapping:
            sibling = mapping["raw_sibling"]
            require(type(sibling) is str and sibling and Path(sibling).name == sibling
                    and sibling not in (".", "..") and "\\" not in sibling, "invalid raw sibling")
            session_root = (path.parent.parent / sibling).resolve()
            require(session_root.parent == path.parent.parent and session_root != path.parent,
                    "raw sessions must be in a sibling directory")
        self.synthetic = mapping["synthetic"]
        require(type(self.synthetic) is bool and isinstance(mapping["sessions"], dict)
                and set(mapping["sessions"]) == set(runs), "unexpected feedback sessions")
        self.features, self.alignment = {}, {}
        frames_seen, states_seen, coordinates = {}, {}, set()
        for run, samples in runs.items():
            folder = (session_root / mapping["sessions"][run]).resolve()
            require(folder.is_relative_to(session_root), "feedback outside the session root")
            t, x, coord = _read_feedback(folder, run, wrench, self.synthetic)
            coordinates.add(coord)
            last_index, last_times = -1, [-1.] * 4
            ordered_states = []
            for sid in sorted(samples, key=lambda a: data.samples[a]["index"]):
                frame = data.samples[sid]
                views = [number(frame["view_at_s"][cam], cam) for cam in ev.CAMERAS]
                stamp = number(frame["observed_at_s"], "observed_at_s")
                at = number(frame["decision_at_s"], "decision_at_s")
                require(max(views) == stamp <= at and at - min(views) <= max_age_s,
                        f"future or stale image {sid}")
                times = views + [at]
                require(frame["index"] > last_index and all(y > z for y, z in zip(times, last_times)),
                        f"repeated or reversed image/decision {sid}")
                last_times, last_index = times, frame["index"]
                # Lock to the label's image time, even if a more recent
                # callback was received before the actual model invocation.
                ix = int(np.searchsorted(t, stamp, side="right")) - 1
                require(ix >= 0 and at - t[ix] <= max_age_s,
                        f"missing, future or stale state {sid}")
                require(not ordered_states or ix > ordered_states[-1], f"repeated state at {sid}")
                ordered_states.append(ix)
                self.features[sid] = x[ix].astype(float).tolist()
                self.alignment[sid] = dict(run=run, sequence=ix+1, received_at_s=float(t[ix]),
                                           image_at_s=stamp, decision_at_s=at)
                # The archive verifies whole strips. Protect the wrist-only
                # baseline too if one view silently appears in two splits.
                strip = data.frames(sid, _OneStep())[0]["views"]
                for image in strip.values():
                    sig = sha256(image.tobytes()).digest()
                    require(frames_seen.setdefault(sig, data.groups[run]) == data.groups[run],
                            "a camera image crosses splits")
            for sid in samples:
                ids = data.samples[sid]["history"]
                if len(ids) == data.history:
                    sig = vision._digest([self.features[k] for k in ids])
                    require(states_seen.setdefault(sig, data.groups[run]) == data.groups[run],
                            "a state window crosses splits")
        require(len(coordinates) == 1, "mixed force coordinates")
        self.coordinate = coordinates.pop()
        self.digest = vision._digest([SCHEMA, data.manifest, self.features, self.alignment,
                                      self.coordinate, wrench, max_age_s, self.synthetic])

    def stats(self, training_ids):
        """Fit scaling on unique frames in labelled training windows only."""
        import numpy as np

        ids = sorted({sid for end in training_ids for sid in self.archive.samples[end]["history"]})
        require(ids and all(self.archive.groups[self.archive.samples[i]["run_id"]] == "train"
                            for i in ids), "scaling requires training frames only")
        x = np.asarray([self.features[i] for i in ids], dtype=float)
        scale = x.std(axis=0)
        scale[scale < 1e-8] = 1.
        return dict(n=len(ids), mean=x.mean(axis=0).tolist(), scale=scale.tolist())

    def batch(self, model, ids):
        import torch

        images = states = None
        if model.cameras:
            images = torch.stack([vision._tensor(model, self.archive.frames(sid, model),
                                                 self.archive.samples[sid]["observed_at_s"])
                                  for sid in ids])
        if model.has_state:
            states = torch.tensor([[self.features[i] for i in self.archive.samples[s]["history"]]
                                   for s in ids], dtype=torch.float32)
        return images, states


class _OneStep:
    cameras = ev.CAMERAS
    length = 1


def _build(mode, history, stats):
    import torch
    from torch import nn

    class JointContact(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode = mode
            self.length = 1 if mode == "M1" else history
            self.has_state = mode in ("M4", "M5", NO_FORCE)
            visual = "multi" if mode == NO_FORCE else MODES[mode]
            self.cameras = ()
            if visual:
                base = vision._build(visual, "joint", history, "hand")
                self.cameras = base.cameras
                self.encoder = base.encoder
            if self.has_state:
                self.register_buffer("mean", torch.tensor(stats["mean"], dtype=torch.float32))
                self.register_buffer("scale", torch.tensor(stats["scale"], dtype=torch.float32))
            self.temporal = nn.GRU(48 * len(self.cameras) + 14 * self.has_state,
                                   48, batch_first=True)
            self.classifier = nn.Linear(48, 4)

        def forward(self, images, states):
            pieces = []
            if self.cameras:
                x = self.encoder(images.flatten(0, 2).float().div(255))
                pieces.append(x.reshape(len(images), self.length, -1))
            if self.has_state:
                x = (states-self.mean)/self.scale
                # Keep parameter count and initial weights identical to M5.
                if self.mode == NO_FORCE:
                    x = torch.cat((x[..., :8], torch.zeros_like(x[..., 8:])), dim=-1)
                pieces.append(x)
            _, h = self.temporal(torch.cat(pieces, dim=-1))
            return self.classifier(h[-1])

    return JointContact()


def train(data, out, *, epochs=5, batch_size=8, seed=1215, no_force=False):
    import torch

    require(type(epochs) is int and epochs > 0 and type(batch_size) is int and batch_size > 0,
            "positive epochs and batch size required")
    # Even M1 uses the common complete-window endpoints.
    labels = data.archive.train_labels("multi")
    ids = sorted(labels)
    require(data.archive.subset("test", "multi"), "missing complete held-out windows")
    stats = data.stats(ids)
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    counts = Counter(labels.values())
    run = dict(schema=SCHEMA, synthetic=data.synthetic, exploratory_only=True, archive=data.digest,
               input_version=vision._digest(labels), class_counts=[counts[i] for i in range(4)],
               missing_classes=[i for i in range(4) if not counts[i]],
               training_runs=sorted({data.archive.samples[k]["run_id"] for k in ids}),
               development_batches=data.archive.development_batches,
               max_age_s=data.age, wrench=data.wrench, force_coordinate=data.coordinate,
               history=data.archive.history, normalization=stats, epochs=epochs, seed=seed,
               batch_size=batch_size, training={})
    modes = [*MODES, NO_FORCE] if no_force else list(MODES)
    for mode in modes:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = _build(mode, data.archive.history, stats)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            losses = []
            shuffle = torch.Generator().manual_seed(seed)
            for _ in range(epochs):
                order = torch.randperm(len(ids), generator=shuffle).tolist()
                total = 0.
                for i in range(0, len(order), batch_size):
                    batch = [ids[j] for j in order[i:i+batch_size]]
                    truth = torch.tensor([labels[item] for item in batch], dtype=torch.long)
                    logits = model(*data.batch(model, batch))
                    loss = torch.nn.functional.cross_entropy(logits, truth)
                    require(bool(torch.isfinite(loss)), "invalid loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(batch)
                losses.append(total / len(ids))
            dest = root / f"{mode}.pt"
            with dest.open("xb") as stream:
                torch.save(dict(schema=SCHEMA, synthetic=data.synthetic, mode=mode,
                                state=model.state_dict()), stream)
            run["training"][mode] = dict(loss_by_epoch=losses,
                                        parameters=sum(p.numel() for p in model.parameters()),
                                        sha256=sha256(dest.read_bytes()).hexdigest())
    _write(root/"alignment.json", dict(synthetic=data.synthetic, alignment=data.alignment))
    _write(root/"train.json", run)
    return run


def evaluate(data, trained, out):
    import torch

    trained = Path(trained)
    config = design.load_json(trained/"train.json")
    archive = data.archive
    require(config["schema"] == SCHEMA and config["archive"] == data.digest
            and config["input_version"] == vision._digest(archive.train_labels("multi")),
            "data, settings, split or training labels changed since fit")
    annotations = ev._read_csv(archive.folder/"labels.csv", ev.LABELS, ("sample_id",),
                               [(k,) for k in archive.samples])
    ids = sorted(archive.subset("test", "multi"))
    scores, rows = {}, []
    modes = list(config["training"])
    require(modes in (list(MODES), [*MODES, NO_FORCE]), "unknown comparison set")
    for mode in modes:
        path = trained / f"{mode}.pt"
        require(sha256(path.read_bytes()).hexdigest() == config["training"][mode]["sha256"],
                "checkpoint changed")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        require(checkpoint["schema"] == SCHEMA and checkpoint["mode"] == mode
                and checkpoint["synthetic"] is data.synthetic, "wrong checkpoint")
        model = _build(mode, archive.history, config["normalization"])
        model.load_state_dict(checkpoint["state"], strict=True)
        model.eval()
        scored = []
        with torch.no_grad():
            for sid in ids:
                logits = model(*data.batch(model, [sid]))
                probs = logits.double().softmax(-1)[0].tolist()
                require(all(0 <= p <= 1 for p in probs), "invalid prediction")
                scored.append(dict(**ev._label(annotations[sid,], archive.samples[sid]), p=probs))
                rows.append(dict(synthetic=data.synthetic, sample_id=sid, mode=mode,
                                 **{f"p{i}": p for i, p in enumerate(probs)}))
        scores[mode] = ev._belief(scored)
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    result = dict(schema=SCHEMA, synthetic=data.synthetic, exploratory_only=True,
                  archive=data.digest, modes=scores)
    _write(root / "metrics.json", result)
    ev._write_csv(root/"predictions.csv", ("synthetic", "sample_id", "mode", "p0", "p1", "p2", "p3"), rows)
    return result


def demo_pack(root):
    """Write tiny artificial placeholders for IO validation only."""
    import numpy as np
    from PIL import Image

    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    mapping, frames = {}, []
    for i, split in enumerate(("train", "train", "dev", "test", "test")):
        run = f"demo{i}"
        folder = root/run
        folder.mkdir()
        mapping[run] = run
        times = np.arange(6, dtype=float) + 1.
        state = np.zeros((6, 56), dtype=np.float32)
        state[:, :32] = np.arange(32)[None, :] + i * 100 + times[:, None]
        with (folder/"feedback.npz").open("xb") as f:
            np.savez(f, received_at_s=times, sequence=np.arange(1, 7), state=state)
        _write(folder/"feedback_status.json", dict(schema="rm75-feedback-1", synthetic=True,
               episode_id=run, all_valid_callbacks_retained=True, timestamps_increasing=True,
               force_coordinate=0, retained=6, columns_start_stop=dict(joint_position=[0, 7],
               plus_position=[7, 13], force=[13, 19], zero_force=[26, 32])))
        for j, t in enumerate(times):
            images = {}
            for k, cam in enumerate(ev.CAMERAS):
                images[cam] = f"{run}/{j}-{cam}.png"
                Image.new("RGB", (224, 224), (i*40+j, j*30, k*80)).save(root / images[cam])
            frames.append(dict(run_id=run, batch_id=f"batch{i}", split=split, index=j,
                               target="dummy", condition="natural", views=images,
                               view_at_s={c: t+.01 for c in ev.CAMERAS}, decision_at_s=t+.03))
    _write(root/"feedback.json", dict(synthetic=True, sessions=mapping))
    with (root/"frames.jsonl").open("x", encoding="utf8") as f:
        for row in frames:
            f.write(json.dumps(row) + "\n")
    pack = root/"pack"
    ev.import_frames(root/"frames.jsonl", pack)
    path = pack/"labels.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    for i, row in enumerate(labels):
        row.update(source="independent", witness=f"synthetic-{i}", relation=i%4)
    # Only the newly generated synthetic pack is modified here.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ev.LABELS)
        writer.writeheader()
        writer.writerows(labels)


def main():
    p = argparse.ArgumentParser(description="离线 M1–M5 对照，需要独立物理标签与对齐的 SDK 反馈")
    sub = p.add_subparsers(required=True, dest="cmd")
    for name in ("demo", "train", "evaluate"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--out", required=True, type=Path, help="新目录")
        cmd.add_argument("--threads", type=int, default=1)
        if name != "demo":
            cmd.add_argument("--pack", required=True, type=Path)
            cmd.add_argument("--feedback", required=True, type=Path)
        if name in ("train", "demo"):
            cmd.add_argument("--no-force-ablation", action="store_true",
                             help="额外训练 M5-no-force，屏蔽末端六维力与力矩")
        if name == "train":
            cmd.add_argument("--wrench", choices=WRENCH, required=True)
            cmd.add_argument("--max-age-s", type=float, required=True)
            cmd.add_argument("--seed", type=int, default=1215)
            cmd.add_argument("--batch-size", type=int, default=8)
            cmd.add_argument("--epochs", type=int, default=5)
        elif name == "evaluate":
            cmd.add_argument("--trained", required=True, type=Path)
    args = p.parse_args()
    import torch
    require(args.threads >= 1, "threads must be positive")
    torch.set_num_threads(args.threads)
    if args.cmd == "demo":
        args.out.mkdir(parents=True, exist_ok=False)
        parent = args.out / "synthetic"
        demo_pack(parent)
        data = Dataset(parent/"pack", parent/"feedback.json", max_age_s=.1)
        train(data, args.out/"train", epochs=1, no_force=args.no_force_ablation)
        result = evaluate(data, args.out/"train", args.out/"test")
    elif args.cmd == "train":
        data = Dataset(args.pack, args.feedback, max_age_s=args.max_age_s, wrench=args.wrench)
        result = train(data, args.out, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, no_force=args.no_force_ablation)
    else:
        cfg = design.load_json(args.trained/"train.json")
        data = Dataset(args.pack, args.feedback, max_age_s=cfg["max_age_s"], wrench=cfg["wrench"])
        result = evaluate(data, args.trained, args.out)
    print(json.dumps(dict(synthetic=result["synthetic"], exploratory_only=True,
                          modes=list(result.get("training") or result["modes"]), output=str(args.out)), ensure_ascii=False))


if __name__ == "__main__":
    main()
