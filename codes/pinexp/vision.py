"""Image-only four-state baseline for grouped E0 analyses; no control outputs.

Torch, PIL and NumPy are loaded only by the commands/APIs that use them.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from . import evidence as e

SCHEMA = "pinexp-vision-1"
HEADS = ("joint", "independent")
SPLITS = ("train", "dev", "test", "exclude")


def _build(mode, head, history, camera):
    import torch
    from torch import nn

    if (mode not in e.MODES or head not in HEADS or camera not in e.CAMERAS
            or type(history) is not int or history < 2):
        raise ValueError("invalid vision model configuration")

    class ContactModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.mode, self.head, self.camera, self.history = mode, head, camera, history
            self.cameras = e.CAMERAS if mode == "multi" else (camera,)
            self.length = 1 if mode == "single" else history
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 12, 5, stride=3, padding=2), nn.SiLU(),
                nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
                nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                nn.Linear(32 * 9, 48), nn.SiLU(),
            )
            self.temporal = nn.GRU(48 * len(self.cameras), 48, batch_first=True)
            self.classifier = nn.Linear(48, 4 if head == "joint" else 2)

        def forward(self, images):
            # [batch, chronological frame, view, channel, height, width]
            batch, steps = images.shape[:2]
            x = images.flatten(0, 2).float().div(255)
            encoded = self.encoder(x).reshape(batch, steps, -1)
            _, h = self.temporal(encoded)
            return self.classifier(h[-1])

        def loss(self, logits, truth):
            if self.head == "joint":
                return nn.functional.cross_entropy(logits, truth)
            bits = torch.stack(((truth == 1) | (truth == 2), truth >= 2), dim=-1).float()
            return nn.functional.binary_cross_entropy_with_logits(logits, bits, reduction="sum") / len(truth)

        def probabilities(self, logits):
            if self.head == "joint":
                return logits.double().softmax(-1)
            held, free = logits.double().sigmoid().unbind(-1)
            return torch.stack(((1-held)*(1-free), held*(1-free), held*free, (1-held)*free), dim=-1)

    return ContactModel()


def _tensor(model, frames, at_s):
    import numpy as np
    import torch

    if len(frames) != model.length:
        raise ValueError(f"{model.mode} requires exactly {model.length} ordered observation(s)")
    at_s = e._number(at_s)
    previous = -1
    selected = []
    for frame in frames:
        stamp = e._number(frame["observed_at_s"])
        if not previous < stamp <= at_s:
            raise ValueError("non-increasing timestamps or future image")
        previous = stamp
        if "view_at_s" in frame:
            for camera in model.cameras:
                if e._number(frame["view_at_s"][camera]) > stamp:
                    raise ValueError("a view is newer than its declared frame time")
        views = []
        for camera in model.cameras:
            rgb = np.asarray(frame["views"][camera])
            if rgb.dtype != np.uint8 or rgb.shape != (224, 224, 3):
                raise ValueError(f"{camera} must be a 224x224 RGB uint8 image")
            views.append(rgb)
        selected.append(views)
    return torch.from_numpy(np.stack(selected)).permute(0, 1, 4, 2, 3)


def predict(model, frames, *, at_s):
    """Use a complete causal window. at_s shares the capture clock, not wall time."""
    import torch

    model.eval()
    x = _tensor(model, frames, at_s)
    stamp = float(frames[-1]["observed_at_s"])
    with torch.no_grad():
        belief = model.probabilities(model(x.unsqueeze(0)))[0].tolist()
    if not all(0 <= prob <= 1 for prob in belief):
        raise ValueError("non-finite model output")
    return dict(belief=belief, observed_at_s=stamp, input_age_s=float(at_s)-stamp,
                mode=model.mode, head=model.head)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


class _Archive:
    def __init__(self, folder, split):
        self.folder = Path(folder)
        meta = e._read(self.folder / "index.json")
        if meta["schema"] != "pinexp-e0-1":
            raise ValueError("unknown evidence pack format")
        self.camera, self.history = meta["camera"], meta["history"]
        self.samples = {s["sample_id"]: s for s in meta["samples"]}
        if len(self.samples) != len(meta["samples"]):
            raise ValueError("duplicate sample ID")
        runs = {(s["run_id"],) for s in self.samples.values()}
        assignments = e._read_csv(split or self.folder / "splits.csv", e.SPLITS, ("run_id",), runs)
        self.groups = {}
        batch_split = {}
        for (run,), row in assignments.items():
            batch, group = row["batch_id"], row["split"]
            if not batch or group not in SPLITS:
                raise ValueError(f"{run} requires batch_id and a split in {SPLITS}")
            if group != "exclude" and batch_split.setdefault(batch, group) != group:
                raise ValueError(f"reset batch {batch} crosses splits")
            self.groups[run] = group
        self.development_episodes = sorted(run for run, s in self.groups.items() if s in ("dev", "train"))
        self.development_batches = sorted(b for b, s in batch_split.items() if s in ("dev", "train"))
        self.manifest = _digest([meta["samples"], sorted(assignments.values(), key=lambda r: r["run_id"])])
        seen = {}
        for sid, sample in self.samples.items():
            group = self.groups[sample["run_id"]]
            if "split" in sample and (sample["split"] != group
                  or sample["batch_id"] != assignments[sample["run_id"],]["batch_id"]):
                raise ValueError("cannot change the split or batch of an imported manifest")
            if len(sid) != 24 or not all(c in "0123456789abcdef" for c in sid):
                raise ValueError("invalid sample ID")
            sig = sample["frame_sha256"]
            if group != "exclude" and seen.setdefault(sig, group) != group:
                raise ValueError("duplicate image crosses splits")
            ids = sample["history"]
            if not 1 <= len(ids) <= self.history or ids[-1] != sid:
                raise ValueError(f"incorrect history end at {sid}")
            for i, other in enumerate(ids):
                prior = self.samples[other]
                if (prior["run_id"] != sample["run_id"]
                        or prior["index"] != sample["index"] + i + 1 - len(ids)
                        or prior["observed_at_s"] > sample["observed_at_s"]):
                    raise ValueError(f"noncausal or mixed-run history at {sid}")

    def subset(self, group, mode):
        return [sid for sid, sample in self.samples.items()
                if self.groups[sample["run_id"]] == group and mode in e._modes(sample, self.history)]

    def frames(self, sid, model):
        import numpy as np
        from PIL import Image

        result = []
        for item in self.samples[sid]["history"][-model.length:]:
            sample = self.samples[item]
            with Image.open(self.folder / "frames" / f"{item}.png") as image:
                if (image.mode != "RGB" or image.size != (672, 224)
                        or sha256(image.tobytes()).hexdigest() != sample["frame_sha256"]):
                    raise ValueError(f"changed image: {item}")
                strip = np.array(image)
            result.append(dict(observed_at_s=sample["observed_at_s"], view_at_s=sample["view_at_s"],
                               views={cam: strip[:, i*224:(i+1)*224]
                                      for i, cam in enumerate(e.CAMERAS) if cam in model.cameras}))
        return result

    def train_labels(self, mode):
        rows = e._read_csv(self.folder / "labels.csv", e.LABELS, ("sample_id",),
                           [(sid,) for sid in self.samples])
        # Do not use same-source reviews, unverified frames, success, or test annotations as targets.
        labels = {}
        for sid in self.subset("train", mode):
            y = e._label(rows[sid,], self.samples[sid])["relation"]
            if y is not None:
                labels[sid] = y
        if not labels:
            raise ValueError("no independent train relations with complete context; do not invent labels")
        if len(set(labels.values())) < 2:
            raise ValueError("only one train state; collect additional independently verified states")
        return labels


def train(pack, out, *, split=None, mode="multi", head="joint", epochs=5, batch_size=8, seed=1215):
    import torch

    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive")
    data = _Archive(pack, split)
    labels = data.train_labels(mode)
    if not data.subset("test", mode):
        raise ValueError("reserve at least one complete held-out run")
    config = dict(mode=mode, head=head, history=data.history, camera=data.camera)
    ids = list(labels)
    counts = Counter(labels.values())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = _build(**config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        losses = []
        for _ in range(epochs):
            order = torch.randperm(len(ids)).tolist()
            total = 0.
            for start in range(0, len(order), batch_size):
                batch = [ids[i] for i in order[start:start + batch_size]]
                x = torch.stack([_tensor(model, data.frames(s, model), data.samples[s]["observed_at_s"])
                                 for s in batch])
                y = torch.tensor([labels[s] for s in batch], dtype=torch.long)
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("non-finite training loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            losses.append(total / len(ids))
        report = dict(exploratory_only=True, config=config, seed=seed, epochs=epochs, batch_size=batch_size,
                      train_samples=len(ids), train_runs=len({data.samples[s]["run_id"] for s in ids}),
                      class_counts=[counts[i] for i in range(4)], missing_classes=[i for i in range(4) if not counts[i]],
                      development_episodes=data.development_episodes,
                      development_batches=data.development_batches,
                      loss_by_epoch=losses, train_label_hash=_digest(labels), manifest=data.manifest)
        with Path(out).open("xb") as stream:
            torch.save(dict(schema=SCHEMA, report=report, state=model.state_dict()), stream)
    return report


def load_model(path):
    import torch

    from io import BytesIO
    payload = Path(path).read_bytes()
    checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if checkpoint["schema"] != SCHEMA:
        raise ValueError("unknown vision checkpoint")
    info = checkpoint["report"]
    model = _build(**info["config"])
    model.load_state_dict(checkpoint["state"], strict=True)
    model.report = info
    model.development_batches = info["development_batches"]
    model.development_episodes = info["development_episodes"]
    model.model_id = sha256(payload).hexdigest()
    return model.eval()


def predict_test(pack, models, out, *, split=None):
    data = _Archive(pack, split)
    by_mode = {}
    for path in models:
        model = load_model(path)
        if model.report["manifest"] != data.manifest:
            raise ValueError("archive or split changed since training")
        if model.report["train_label_hash"] != _digest(data.train_labels(model.mode)):
            raise ValueError("training labels changed since training")
        if model.mode in by_mode:
            raise ValueError("use separate outputs when comparing joint and independent heads")
        by_mode[model.mode] = model
    if not by_mode:
        raise ValueError("no checkpoints supplied")
    rows = []
    counts = Counter()
    for sid, sample in data.samples.items():
        for mode in e._modes(sample, data.history):
            row = dict(sample_id=sid, mode=mode)
            if mode in by_mode and data.groups[sample["run_id"]] == "test":
                model = by_mode[mode]
                result = predict(model, data.frames(sid, model), at_s=sample["observed_at_s"])
                row.update({f"p{i}": p for i, p in enumerate(result["belief"])})
                counts[mode] += 1
            rows.append(row)
    e._write_csv(Path(out), e.PREDICTIONS, rows)
    return dict(out=str(out), test_predictions=counts, manifest=data.manifest,
                heads={m: model.head for m, model in by_mode.items()}, exploratory_only=True)


def _command(args):
    import torch

    if args.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(args.threads)
    if hasattr(args, "model"):
        result = predict_test(args.pack, args.model, args.out, split=args.split)
    else:
        result = train(args.pack, args.out, split=args.split, mode=args.mode, head=args.head,
                       epochs=args.epochs, seed=args.seed, batch_size=args.batch_size)
    print(e._dump(result), end="")


def add_commands(subparsers):
    p = subparsers.add_parser("vision-train", help="用独立接触标签训练小型四态视觉基线")
    p.add_argument("--mode", choices=e.MODES, default="multi")
    p.add_argument("--head", choices=HEADS, default="joint")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=1215)
    q = subparsers.add_parser("vision-predict", help="只为预留运行写出四态概率")
    q.add_argument("--model", type=Path, nargs="+", required=True)
    for parser in (p, q):
        parser.add_argument("--pack", type=Path, required=True)
        parser.add_argument("--split", type=Path, help="默认读取打包目录中的 splits.csv")
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--threads", type=int, default=1)
        parser.set_defaults(func=_command)
