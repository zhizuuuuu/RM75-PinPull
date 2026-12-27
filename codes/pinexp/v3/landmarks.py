"""三视图定向关键点的局部模板基线。只输出原始像素，不能代替标定、目标核验或动作许可。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..design import digest, keys, load_json, name, number, require
from .transition import CAMERAS, load_candidate

SCHEMA = "rm75-preclose-landmarks-1"
PIXELS = "raw_rgb_zero_based_pixel_center_xy"
FIELDS = ("centers", "axes")


def _identity(c):
    require(isinstance(c,dict) and {"record","episode_id","synthetic","cutoff_s","frames",
            "frame_times_s"} <= c.keys(), "缺少闭爪前冻结输入")
    r = c["record"]
    require(r["phase"] == "preclose" and r["stage"] == "captured"
            and type(c["synthetic"]) is bool and r["synthetic"] is c["synthetic"]
            and r["episode_id"] == c["episode_id"] and r["cutoff_s"] == c["cutoff_s"],
            "闭爪前输入来源不符")
    keys(c["frames"], CAMERAS)
    keys(c["frame_times_s"], CAMERAS)
    cutoff = number(c["cutoff_s"], "cutoff")
    for k in CAMERAS:
        img = c["frames"][k]
        require(isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[-1] == 3
                and img.dtype == np.uint8 and img.size > 0, "无有效腕图或侧图 " + k)
        require(0 <= cutoff-number(c["frame_times_s"][k], "frame") <= r["limits"]["max_frame_age_s"],
                "视图超龄或来自未来")
    return dict(schema="rm75-preclose-review-v1", source="manual_post_trial_offline",
                online=False, ground_truth=False, control_released=False, eligible_for_rl=False,
                synthetic=c["synthetic"], episode_id=name(c["episode_id"], "episode"),
                seq=r["feedback_seq"], cutoff_s=cutoff, frame_s=c["frame_times_s"],
                frame_seq={k:r["signals"][k]["last_index"] for k in CAMERAS},
                input_sha256=name(r["sha256"]["transition_input.npz"], "input checksum"),
                pixel_convention=PIXELS, size_wh={k:list(c["frames"][k].shape[1::-1]) for k in CAMERAS})


def _annotation(c, labels):
    """核对第 19 项 mark_preclose 记录。仅训练和事后评测调用。"""
    expected = _identity(c)
    keys(labels, (*expected, "status", "target", *FIELDS, "same_point_confirmed", "reason"))
    require(digest({k:labels[k] for k in expected}) == digest(expected), "标注与输入不对应")
    for field in FIELDS:
        keys(labels[field], CAMERAS)
    if labels["status"] == "abstained":
        require(labels["target"] is None and labels["same_point_confirmed"] is False
                and labels["reason"] in ("uncertain_target","occluded","uncertain_axis","other")
                and all(labels[f][k] is None for f in FIELDS for k in CAMERAS), "不完整的弃标")
        return False
    require(labels["status"] == "marked" and labels["target"] == "pull_out_lu"
            and labels["same_point_confirmed"] is True and labels["reason"] is None, "缺标或轴向未确认")
    for k, wh in expected["size_wh"].items():
        for f in FIELDS:
            xy = labels[f][k]
            require(type(xy) is list and len(xy) == 2 and all(type(v) is int and 0 <= v < lim
                    for v,lim in zip(xy,wh)), "原始像素越界")
        require(labels["centers"][k] != labels["axes"][k], "退化方向")
    return True


def _gray(image):
    return image @ np.array([.299, .587, .114])


def _unit(a):
    norm = np.linalg.norm(a)
    require(norm > 1e-8 and np.isfinite(norm), "关键点缺少纹理或模板抵消")
    return a/norm


def _patch(frame, xy, radius):
    x, y = xy
    r = radius
    require(r <= x < frame.shape[1]-r and r <= y < frame.shape[0]-r, "标注过于靠近边缘")
    patch = _gray(frame[y-r:y+r+1, x-r:x+r+1])
    return _unit(patch - patch.mean())


def _sum(a, w):
    integral = np.pad(a.cumsum(0).cumsum(1), ((1,0),(1,0)))
    return integral[w:,w:]-integral[:-w,w:]-integral[w:,:-w]+integral[:-w,:-w]


def _locate(frame, templates, r, minimum, gap):
    """利用积分图和 FFT 求归一化互相关，保留完整局部窗口，排除第二个相似峰。"""
    a = _gray(frame)
    w = 2*r + 1
    require(min(a.shape) >= w, "图像小于模板")
    var = _sum(a*a,w) - _sum(a,w)**2/(w*w)
    denom = np.sqrt(np.maximum(var, 0))
    valid = denom > 1e-3
    require(valid.any(), "视图没有可辨纹理")
    fft = np.fft.rfft2(a)
    found = {}
    for f in FIELDS:
        t = np.asarray(templates[f], dtype=float)
        require(t.shape == (w,w) and abs(t.mean()) < 1e-8 and abs(np.linalg.norm(t)-1) < 1e-8,
                "模板无效")
        product = fft * np.fft.rfft2(t, s=a.shape, axes=(0,1)).conj()
        corr = np.fft.irfft2(product, s=a.shape, axes=(0,1))[:var.shape[0], :var.shape[1]]
        score = np.divide(corr, denom, where=valid, out=np.full_like(corr, -np.inf))
        y,x = np.unravel_index(score.argmax(), score.shape)
        best = float(score[y,x])
        score[max(y-r,0):y+r+1, max(x-r,0):x+r+1] = -np.inf
        require(best >= minimum and best-score.max() >= gap, "匹配弱或存在相近峰，" + f)
        found[f] = [int(x+r), int(y+r)]
    require(found["centers"] != found["axes"], "预测方向退化")
    return found


def _verify(m):
    require(isinstance(m,dict) and {"schema","version","pixel_convention","synthetic","train_ids",
            "train_inputs","radius","min_ncc","min_gap","templates","size_wh"} <= m.keys(),
            "检测器缺失或格式错误")
    require(m["schema"] == SCHEMA and m["pixel_convention"] == PIXELS
            and type(m["synthetic"]) is bool and m["train_ids"]
            and m["version"] == digest({k:v for k,v in m.items() if k != "version"}),
            "检测器版本或来源错误")
    require(type(m["radius"]) is int and m["radius"] > 0, "模板半径无效")
    number(m["min_ncc"], "min_ncc", 1e-6, 1)
    number(m["min_gap"], "min_gap", 1e-6, 2)
    keys(m["templates"], CAMERAS)
    return m


def load_model(path):
    return _verify(load_json(path))


def predict(model, candidate):
    """只读取 load_candidate 的冻结图和来源。绝不接收当前试次事后标注。"""
    m = _verify(model)
    meta = _identity(candidate)
    require(meta["synthetic"] is m["synthetic"] and meta["size_wh"] == m["size_wh"]
            and meta["episode_id"] not in m["train_ids"] and meta["input_sha256"] not in m["train_inputs"],
            "来源或尺寸不符，或在训练样本上重复预测")
    out = dict(centers={}, axes={}, version=m["version"], pixel_convention=PIXELS,
               episode_id=meta["episode_id"], seq=meta["seq"], synthetic=m["synthetic"])
    for k in CAMERAS:
        try:
            found = _locate(candidate["frames"][k], m["templates"][k],
                            m["radius"], m["min_ncc"], m["min_gap"])
        except ValueError as exc:
            raise ValueError(k + " " + str(exc)) from exc
        for f in FIELDS:
            out[f][k] = found[f]
    return out


def _errors(pred, target):
    result = {}
    for k in CAMERAS:
        p, q = (np.asarray([obj[f][k] for f in FIELDS], dtype=float) for obj in (pred, target))
        a, b = p[1]-p[0], q[1]-q[0]
        result[k] = dict(center_px=float(np.linalg.norm(p[0]-q[0])),
                         axis_px=float(np.linalg.norm(p[1]-q[1])),
                         angle_deg=float(np.degrees(np.arctan2(abs(a[0]*b[1]-a[1]*b[0]), a@b))))
    return result


def _fit(items, *, synthetic, radius, min_ncc, min_gap):
    require(type(synthetic) is bool and type(radius) is int and radius > 0, "非法模型配置")
    number(min_ncc, "min_ncc", 1e-6, 1)
    number(min_gap, "min_gap", 1e-6, 2)
    batches, seen, inputs = {}, set(), set()
    train, dev, ledger = [], [], []
    bank = defaultdict(list)
    size = None
    for batch, split, c, labels in items:
        name(batch, "batch")
        require(split in ("train", "dev") and batches.setdefault(batch,split) == split, "批次跨组")
        meta = _identity(c)
        eid, source = meta["episode_id"], meta["input_sha256"]
        require(eid not in seen and source not in inputs, "重复试次或输入")
        seen.add(eid)
        inputs.add(source)
        require(meta["synthetic"] is synthetic, "合成与真实来源混用")
        marked = _annotation(c, labels)
        item = dict(episode_id=eid, batch=batch, split=split, input_sha256=source,
                    label_sha256=digest(labels), status=labels["status"], reason=labels["reason"])
        ledger.append(item)
        if not marked:
            continue
        if split == "dev":
            dev.append((c, labels, item))
            continue
        if size is None:
            size = meta["size_wh"]
        require(size == meta["size_wh"], "训练图尺寸不一致")
        train.append(item)
        for k in CAMERAS:
            for f in FIELDS:
                bank[k,f].append(_patch(c["frames"][k], labels[f][k], radius))
    require(train and dev, "至少各有一个有效的独立训练批次和开发批次")
    templates = {k:{f:_unit(np.mean(bank[k,f], axis=0)).tolist() for f in FIELDS} for k in CAMERAS}
    model = dict(schema=SCHEMA, pixel_convention=PIXELS, synthetic=synthetic, templates=templates,
                 size_wh=size, radius=radius, min_ncc=min_ncc, min_gap=min_gap,
                 train_ids=[v["episode_id"] for v in train], train_inputs=[v["input_sha256"] for v in train],
                 training_digest=digest(train))
    model["version"] = digest(model)
    _verify(model)
    success = 0
    errors = []
    for c, labels, item in dev:
        try:
            pred = predict(model,c)
        except ValueError as exc:
            item["rejection"] = str(exc)
            continue
        item["prediction"] = pred
        item["error"] = _errors(pred,labels)
        errors.extend(item["error"].values())
        success += 1
    return dict(model=model, ledger=ledger, training=len(train), dev=len(dev), dev_predicted=success,
                dev_rejected=len(dev)-success, abstained=len(ledger)-len(train)-len(dev),
                mean_error={k:float(np.mean([e[k] for e in errors])) for k in errors[0]} if errors else None,
                control_released=False, eligible_for_rl=False)


def fit_manifest(path):
    """路径相对于清单。真实输入一律先过第 19 项冻结原件校验。"""
    path = Path(path)
    config = load_json(path)
    keys(config, ("synthetic", "radius", "min_ncc", "min_gap", "samples"))
    def items():
        for row in config["samples"]:
            keys(row, ("batch","split","session","labels"))
            require((path.parent/row["labels"]).is_file(), "缺少第 19 项事后标注文件")
            yield (row["batch"], row["split"],
                   load_candidate(path.parent/row["session"], phase="preclose"),
                   load_json(path.parent/row["labels"]))
    return _fit(items(), **{k:v for k,v in config.items() if k != "samples"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = fit_manifest(args.manifest)
    model = report.pop("model")
    report["version"] = model["version"]
    report["synthetic"] = model["synthetic"]
    args.out.mkdir(parents=True, exist_ok=False)
    for key, data in (("model",model),("report",report)):
        with (args.out/(key+".json")).open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
