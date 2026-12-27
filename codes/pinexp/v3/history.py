"""左上示范的腕图与状态初始化。无设备控制，无接触标注，不生成残差或奖励。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..design import digest, load_json, require

_CODES = Path(__file__).resolve().parents[2]
_PREVIOUS = _CODES / "work/offline/20261219-02-history-review/results"
_MANIFEST = "3b0a06c98feb054a9794ff95350151d208afc8b72c44266d39e6962d86a3b7ac"
_WINDOWS = "9d3a946359c5ab8279f601b8a4def85746c7291ed691959408f341350566c037"
_REVIEW = (3, 5, 9, 12, 16, 18, 26, 30, 40, 152)
_SCHEMA = "rm75-lu-close20-init-2"
_HORIZON = 24
_SIZE = (16, 9)


def _sha(raw):
    return sha256(raw).hexdigest()


def _csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, ensure_ascii=False, indent=2)
        f.write("\n")


def _visual(image):
    """从未填边的当前帧提取低分辨率亮度。训练和推理共用。"""
    return np.asarray(image.convert("L").resize(_SIZE, Image.Resampling.BOX)).ravel()


def _spans(g):
    g = np.asarray(g)
    require(g.ndim == 1 and len(g) and np.isfinite(g).all(), "无有效开度")
    require(g[0] <= 20 and g[-1] <= 20, "不完整开合")
    edges = np.diff((g > 20).astype(int))
    return list(zip((np.flatnonzero(edges == 1)+1).tolist(),
                    (np.flatnonzero(edges == -1)+1).tolist()))


def _partition(train, validation):
    """以整条示范为组。在训练编号内固定每第五条作内部检查，原验证集不访问。"""
    ids = sorted(train)
    require(len(ids) == len(set(ids)) and not set(ids).intersection(validation), "分组交叉或编号重复")
    return {i: ("dev" if n % 5 == 4 else "fit") for n, i in enumerate(ids)}


def _sources():
    audit = load_json(_PREVIOUS / "audit.json")
    manifest = _CODES.parent / audit["manifest"]
    windows = _PREVIOUS / "train_windows_v2.csv"
    require(_sha(manifest.read_bytes()) == _MANIFEST and _sha(windows.read_bytes()) == _WINDOWS,
            "底座划分或示范窗口已变")
    split = load_json(manifest)["datasets"]["pull_out_lu"]
    partition = _partition(split["train"], split["validation"])
    by_ep = defaultdict(list)
    with windows.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i = int(row["episode_index"])
            require(row["split"] == "train" and i in partition, "混入非训练条目")
            by_ep[i].append(row)
    require(set(by_ep) == set(partition) and len(by_ep) == 316 and len(split["validation"]) == 35
            and sum(map(len, by_ep.values())) == 323 and split["fps"] == 30, "历史示范数不符")
    return Path(audit["dataset"]), [(i, partition[i], split["episode_lengths"][str(i)], by_ep[i])
                                   for i in sorted(by_ep)]


def _episode(data, spec, folder):
    import av
    import pyarrow.parquet as pq

    i, group, n, windows = spec
    base = f"episode_{i:06d}"
    parquet = f"data/chunk-000/{base}.parquet"
    video = f"videos/chunk-000/observation.images.hand_camera/{base}.mp4"
    require(all(w["hand_video"] == video for w in windows), "腕图路径错配")
    raw = (data / parquet).read_bytes()
    tab = pq.read_table(io.BytesIO(raw), use_threads=False)
    require(len(tab) == n and (tab["episode_index"].to_numpy() == i).all()
            and np.array_equal(tab["frame_index"].to_numpy(), np.arange(n))
            and np.allclose(tab["timestamp"].to_numpy(), np.arange(n)/30, atol=1e-6, rtol=0),
            f"状态表与编号或时基不匹配 {i}")

    def matrix(key, width):
        col = tab[key].combine_chunks()
        require((np.diff(col.offsets.to_numpy()) == width).all(), "通道长度不符")
        values = col.values.to_numpy().reshape(n, width)
        require(np.isfinite(values).all(), "非有限状态或动作")
        return values

    state, action = matrix("observation.state", 56), matrix("action", 13)
    g = state[:, 7]
    events = _spans(g)
    require(events == [(int(w["open20"]), int(w["close20"])) for w in windows], "开合索引不匹配")
    meta = dict(episode=i, group=group, frames=n, events=len(events), parquet=parquet,
                parquet_sha256=_sha(raw), video=video,
                equal_action_rows=int((action == state[:, :13]).all(axis=1).sum()),
                max_abs_action_state_diff=float(np.max(np.abs(action - state[:, :13]))))
    samples, marks = [], []
    for k, (a, b) in enumerate(events, 1):
        require(b-1+_HORIZON < n, "不足 24 帧的未来观察")
        for j in range(a, b):
            samples.append(dict(episode=i, group=group, event=k, frame=j, open20=a, close20=b,
                                opening=float(g[j]), label=int(b-j <= _HORIZON),
                                at_running_peak=int(g[j] == g[a:j+1].max())))
        if i in _REVIEW:
            peak = a + int(g[a:b].argmax())
            for role, j in zip(("open", "peak", "prior6", "return", "later45"),
                               (a, peak, b-6, b, b+45)):
                marks.append(dict(episode=i, event=k, role=role, frame=j, opening=float(g[j]),
                                  video=video, sheet=f"review/{i:03d}-{k}.jpg"))
    frames = [s["frame"] for s in samples]
    needed = {m["frame"] for m in marks}
    thumbs = {}
    images = []
    raw = (data / video).read_bytes()
    meta["video_sha256"] = _sha(raw)
    count = 0
    with av.open(io.BytesIO(raw)) as cap:
        stream = cap.streams.video[0]
        stream.thread_count = 1
        for j, frame in enumerate(cap.decode(stream)):
            require(j < n and not frame.is_corrupt and abs(float(frame.pts * frame.time_base)-j/30) < 1e-6,
                    f"腕图时基或解码错误 {i} {j}")
            if g[j] > 20 or j in needed:
                image = frame.to_image()
                if g[j] > 20:
                    require(frames[len(images)] == j, "样本索引不符")
                    images.append(_visual(image))
                if j in needed:
                    thumbs[j] = image.resize((448, 252), Image.Resampling.LANCZOS)
            count += 1
    require(count == n and len(images) == len(samples), f"腕图帧数不符 {i}")
    if marks:
        from PIL import ImageDraw
        for offset in range(0, len(marks), 5):
            strip = Image.new("RGB", (448*5, 274), (16, 33, 48))
            for x, m in enumerate(marks[offset:offset+5]):
                strip.paste(thumbs[m["frame"]], (448*x, 22))
                text = f"E{i} / {m['event']}   {m['role']}   F{m['frame']}   g={m['opening']:g}"
                ImageDraw.Draw(strip).text((448*x+8, 4), text, fill="white")
            strip.save(folder / marks[offset]["sheet"], quality=96)
    return meta, samples, marks, np.stack(images), state[frames, :8].copy()


def extract(folder, workers=6):
    """读 316 条训练原件。输出目录必须为新目录，避免覆盖既有核账记录。"""
    import av
    import PIL
    import pyarrow
    data, specs = _sources()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "review").mkdir()
    with ThreadPoolExecutor(workers) as pool:
        rows = []
        for k, row in enumerate(pool.map(lambda spec: _episode(data, spec, folder), specs), 1):
            rows.append(row)
            if k % 20 == 0:
                print(f"已核对 {k} 条", flush=True)
    meta, indexes, reviews, pixels, state = zip(*rows)
    samples = [s for part in indexes for s in part]
    _csv(folder / "episodes.csv", meta)
    _csv(folder / "samples.csv", samples)
    _csv(folder / "review.csv", [m for block in reviews for m in block])
    np.savez_compressed(folder / "inputs.npz", pixels=np.vstack(pixels), state=np.vstack(state))
    info = dict(dataset=str(data), manifest_sha256=_MANIFEST, windows_sha256=_WINDOWS,
                train_episodes=len(rows), excluded_validation=35, samples=len(samples),
                frames=sum(m["frames"] for m in meta), events=sum(m["events"] for m in meta),
                equal_action_rows=sum(m["equal_action_rows"] for m in meta),
                files={p: _sha((folder/p).read_bytes()) for p in
                       ("episodes.csv", "samples.csv", "review.csv", "inputs.npz")},
                environment=dict(pyarrow=pyarrow.__version__, av=av.__version__,
                                 numpy=np.__version__, pillow=PIL.__version__))
    _json(folder / "audit.json", info)
    print(json.dumps(info, ensure_ascii=False))


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def _fit(features, labels):
    """固定 L2 强度的逻辑回归。统计量、参数和截距只从拟合组获得。"""
    mean, scale = features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)
    x = np.column_stack([np.ones(len(features)), (features-mean)/scale])
    require(set(np.unique(labels)) == {0, 1}, "拟合组必须同时有正例与负例")
    reg = np.full(x.shape[1], .001)
    reg[0] = 0.
    w = np.zeros_like(reg)

    def loss(v):
        z = x @ v
        return np.mean(np.logaddexp(0., z) - labels*z) + .5*(v*reg) @ v

    for _ in range(40):
        p = _sigmoid(x @ w)
        grad = x.T @ (p-labels) / len(x) + w*reg
        if np.linalg.norm(grad, ord=np.inf) < 1e-8:
            break
        hessian = (x.T*(p*(1-p))) @ x / len(x) + np.diag(reg)
        step = np.linalg.solve(hessian, grad)
        alpha, cost = 1., loss(w)
        while alpha > 1e-8 and loss(w - alpha*step) > cost:
            alpha *= .5
        w -= alpha*step
    require(np.isfinite(w).all(), "训练出现非有限参数")
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=w[1:].tolist(), intercept=float(w[0]))


def _score(model, x):
    z = (x - np.asarray(model["mean"])) / np.asarray(model["scale"])
    return _sigmoid(z @ np.asarray(model["coef"]) + model["intercept"])


def _validate(model):
    require(model["schema"] == _SCHEMA and model["manifest_sha256"] == _MANIFEST
            and model["horizon_frames"] == _HORIZON and model["fps"] == 30
            and model["version"] == digest({k: v for k, v in model.items() if k != "version"}),
            "示范模型版本或校验值不符")
    for k in ("coef", "scale", "mean"):
        arr = np.asarray(model[k])
        require(arr.shape == (8+_SIZE[0]*_SIZE[1],) and arr.dtype.kind in "fiu"
                and np.isfinite(arr).all(), "模型参数形状或值错误")
    require((np.asarray(model["scale"]) > 0).all() and type(model["intercept"]) in (float, int)
            and np.isfinite(model["intercept"]), "非法标准化或截距")
    bounds = np.asarray(model["fit_bounds"])
    require(bounds.shape == (2, 8) and bounds.dtype.kind in "fiu" and np.isfinite(bounds).all()
            and (bounds[0] <= bounds[1]).all() and 20 < bounds[0, 7] <= bounds[1, 7] <= 1000,
            "示范状态范围错误")
    return model


def load_model(path):
    """加载带摘要的示范初始化模型，推理仅需要 numpy 和 Pillow。"""
    return _validate(load_json(path))


def predict(model, hand_rgb, state56):
    """使用当前原始 RGB 与同一观察的状态，返回示范时序分数。时效、同步与来源由调用端核验。

    in_scope 仅指开度大于 20。close20_score 为诊断分数。前段只读 timing_score，
    八个状态通道任一超出拟合范围时为 None。范围内也不证明目标、接触或动作有效。
    """
    _validate(model)
    rgb, state = np.asarray(hand_rgb), np.asarray(state56)
    require(rgb.ndim == 3 and rgb.shape[-1] == 3 and rgb.shape[0] >= _SIZE[1]
            and rgb.shape[1] >= _SIZE[0] and rgb.dtype == np.uint8, "需要原始 RGB uint8 三通道腕图")
    require(state.shape == (56,) and state.dtype.kind in "fiu" and np.isfinite(state).all()
            and 0 <= state[7] <= 1000, "需要有效完整的 56 维状态")
    score = None
    if state[7] > 20:
        x = np.concatenate([state[:8], _visual(Image.fromarray(rgb))]).astype(float)
        score = float(_score(model, x))
    low, high = np.asarray(model["fit_bounds"])
    inside = bool(((state[:8] >= low) & (state[:8] <= high)).all())
    return dict(close20_score=score, in_scope=score is not None, inside_fit_range=inside,
                timing_score=score if inside else None, version=model["version"])


def _metrics(y, scores, episodes):
    """按帧的 AUC 对相同分数计一半，另给每条示范等权的均方误差。"""
    pos = scores[y == 1]
    neg = np.sort(scores[y == 0])
    auc = None
    if len(pos) and len(neg):
        rank = np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")
        auc = float(rank.mean() / (2*len(neg)))
    loss = (y-scores)**2
    ids = np.unique(episodes)
    return dict(frames=len(y), positive=len(pos), episodes=len(ids), auc=auc,
                brier=float(loss.mean()) if len(y) else None,
                episode_macro_brier=float(np.mean([loss[episodes == i].mean() for i in ids]))
                if len(ids) else None)


def _load_inputs(folder):
    audit = load_json(folder / "audit.json")
    require(audit["manifest_sha256"] == _MANIFEST and audit["windows_sha256"] == _WINDOWS,
            "历史划分来源不符")
    for filename in ("inputs.npz", "episodes.csv", "samples.csv", "review.csv"):
        require(_sha((folder / filename).read_bytes()) == audit["files"][filename], "输入已变化")
    _, specs = _sources()
    with (folder / "samples.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with np.load(folder / "inputs.npz", allow_pickle=False) as z:
        pixels, state = z["pixels"], z["state"]
    require(state.shape == (len(rows), 8) and pixels.shape == (len(rows), 144)
            and pixels.dtype == np.uint8 and np.isfinite(state).all(), "特征尺寸错误")
    # 重新按底座训练清单及 323 个开合生成唯一样本键，不接受人为调换分组或标签。
    index = 0
    for i, group, _, windows in specs:
        for event, w in enumerate(windows, 1):
            a, b = int(w["open20"]), int(w["close20"])
            peak = 0.
            for j in range(a, b):
                row = rows[index]
                g = state[index, 7]
                peak = max(g, peak)
                require((int(row["episode"]), row["group"], int(row["event"]), int(row["frame"]),
                         int(row["open20"]), int(row["close20"]), int(row["label"]),
                         int(row["at_running_peak"]), float(row["opening"])) ==
                        (i, group, event, j, a, b, int(b-j <= _HORIZON), int(g == peak), g)
                        and g > 20, "样本时间、开度、分组或标签不符")
                index += 1
    require(index == len(rows) == audit["samples"], "样本条数不符")
    return rows, np.column_stack([state, pixels]), audit


def train(inputs, output):
    """保留训练集内部的整条示范，不按帧打散。模型不接收事件号、帧号或未来信息。"""
    rows, x, audit = _load_inputs(Path(inputs))
    group = np.array([r["group"] for r in rows])
    ep = np.array([int(r["episode"]) for r in rows])
    y = np.array([int(r["label"]) for r in rows])
    peak = np.array([r["at_running_peak"] == "1" for r in rows])
    fit, dev = group == "fit", group == "dev"
    require(not set(ep[fit]).intersection(ep[dev]), "整条示范被拆分")
    model = dict(schema=_SCHEMA, horizon_frames=_HORIZON, fps=30, manifest_sha256=_MANIFEST,
                 provenance=audit["files"], train_ids=sorted(set(ep[fit].tolist())),
                 fit_bounds=[x[fit, :8].min(axis=0).tolist(), x[fit, :8].max(axis=0).tolist()],
                 **_fit(x[fit], y[fit]))
    model["version"] = digest(model)
    _validate(model)
    results = dict(version=model["version"], fit_episodes=len(set(ep[fit])),
                   internal_dev_episodes=len(set(ep[dev])), fit_frames=int(fit.sum()),
                   dev_ids=sorted(set(ep[dev].tolist())), train_positive_rate=float(y[fit].mean()))
    scores = dict(constant=np.full(len(y), y[fit].mean()),
                  state_only=_score(_fit(x[fit, :8], y[fit]), x[:, :8]),
                  wrist_state=_score(model, x))
    low, high = np.asarray(model["fit_bounds"])
    inside = ((x[:, :8] >= low) & (x[:, :8] <= high)).all(axis=1)
    for label, mask in (("dev", dev), ("dev_running_peak", dev & peak),
                        ("dev_inside_fit_range", dev & inside)):
        results[label] = {k: _metrics(y[mask], v[mask], ep[mask]) for k, v in scores.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "model.json", model)
    _json(output / "metrics.json", results)
    _csv(output / "dev.csv", [
        {**rows[i], **{k: float(v[i]) for k, v in scores.items()}} for i in np.flatnonzero(dev)])
    print(json.dumps(results, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    ex = sub.add_parser("extract", help="解码底座训练集，核验并保存索引与特征")
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--workers", type=int, default=6)
    tr = sub.add_parser("train", help="只用拟合组训练，另报训练集内留组指标")
    tr.add_argument("--inputs", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "extract":
        extract(args.out, args.workers)
    else:
        train(args.inputs, args.out)


if __name__ == "__main__":
    main()
