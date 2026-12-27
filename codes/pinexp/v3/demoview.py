"""Teleoperation review only. No control, transition records, fits or auto-labels."""
from bisect import bisect_right
import csv
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np

from .. import asof
from ..design import digest, keys, load_json, require
from ..rl_bridge.teleop_windows import scan_trial
from .transition import checksum

CODES = Path(__file__).resolve().parents[2]
OFF = CODES/"work/offline"
OUT = OFF/"20261225-23-v3-review"
MARK = OFF/"20261225-19-v3-transition/checks/mark_preclose.py"
ROLES = asof.CAMERAS
SCHEMA = "rm75-teleop-peak-review-v1"


def before(rows, cutoff, start):
    i = bisect_right([r["time_s"] for r in rows], cutoff)-1
    require(i >= 0 and rows[i]["time_s"] >= start and
            0 <= cutoff-rows[i]["time_s"] <= asof.AGE_S, "no causal reading within 50 ms")
    return rows[i]


def pick(rows, cameras, start, window):
    lo = window["open_cross"]["seq"]
    hi = window["close_cross"]["seq"]
    band = [r for r in rows if lo <= r["seq"] < hi]
    require(band and len(band)==hi-lo and all(asof.packet_ok(p) and p["dof_state"]!=3 for p in band),
            "gap or rejected feedback")
    peak = max(band, key=lambda r:r["state"][7])
    require(peak["state"][7] == window["last_peak"]["opening"], "unexpected peak")
    t = peak["time_s"]
    return before(rows,t,start), {k:before(cameras[k],t,start) for k in ROLES}


def decode(path, index, count):
    import av
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        require(s.frames == count and s.start_time == 0 and s.average_rate == 30,
                "unexpected video registration")
        step = 1/(s.average_rate*s.time_base)
        require(step.denominator == 1, "ambiguous video frame")
        # Verify the complete display timestamp index before seeking by PTS.
        stamps = sorted(p.pts for p in c.demux(s) if p.pts is not None)
        require(stamps == list(range(0, count*int(step), int(step))), "irregular frame order")
        pts = int(index*step)
        c.seek(pts, stream=s, backward=True)
        for f in c.decode(s):
            if f.pts == pts:
                return f.to_ndarray(format="rgb24"), pts
            if f.pts > pts:
                break
    raise ValueError("exact frame unavailable")


def collect(folder, csv_path, row):
    t = scan_trial(folder)
    require(t["status"] == "review" and t["kind"] == row["kind"] and t["target"] == row["target"]
            and t["trial_id"] == row["trial_id"] and row["attempt"] == "1", "wrong trial")
    w = t["windows"][0]
    require(w["close_cross"]["seq"] == int(row["close_seq"])
            and w["last_peak"]["opening"] == float(row["peak"])
            and w["open_cross"]["elapsed_s"] == float(row["open_cross_s"]), "wrong window")
    cameras = asof.read_cameras(folder)
    p, selected = pick(asof.packet_rows(folder), cameras, t["start_s"], w)
    frames = {}
    files = ["record.json","events.jsonl","feedback.jsonl","feedback_errors.jsonl"]
    for k,f in selected.items():
        require(all(j==v["frame"] for j,v in enumerate(cameras[k])), "non-contiguous frame CSV")
        stem = "video/"+k+"_camera"
        files.extend([stem+".mp4",stem+"_frames.csv",stem+"_recording.json"])
        rgb, pts = decode(folder/(stem+".mp4"), f["frame"],len(cameras[k]))
        frames[k] = rgb
        f.update(pts=pts, age_ms=round((p["time_s"]-f["time_s"])*1000,4),
                 rgb_sha256=sha256(rgb.tobytes()).hexdigest(), video=stem+".mp4")
    source = dict(folder=str(folder.relative_to(CODES)), windows=str(csv_path.relative_to(CODES)),
                  windows_sha256=checksum(csv_path), files={k:checksum(folder/k) for k in files},
                  attempt=1, selector="first_observed_maximum_before_first_cross_down",
                  registered_target=t["target"], reset_batch=load_json(folder/"record.json")["reset_batch"],
                  preview_rejected=t["preview_rejected"], formal_invalid=t["feedback"]["invalid"],
                  formal_start_s=t["start_s"], open_seq=w["open_cross"]["seq"],close_seq=w["close_cross"]["seq"],
                  feedback_seq=p["seq"], feedback_s=p["time_s"], state56=p["state"], frames=selected)
    meta = dict(schema=SCHEMA, source="independent_teleoperation_post_trial_manual",
                synthetic=False, autonomous=False, online=False, ground_truth=False, control_released=False,
                eligible_for_rl=False, transition=False, episode_id=folder.name, seq=p["seq"],
                cutoff_s=p["time_s"], frame_s={k:v["time_s"] for k,v in selected.items()},
                frame_seq={k:v["frame"] for k,v in selected.items()}, source_sha256=digest(source),
                size_wh={k:list(v.shape[1::-1]) for k,v in frames.items()},
                pixel_convention="raw_rgb_zero_based_pixel_center_xy")
    return dict(meta=meta, source=source), frames


def page(item,frames):
    spec = importlib.util.spec_from_file_location("offline_mark", MARK)
    maker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(maker)
    raw = json.dumps(dict(meta=item["meta"], images={k:maker.png_uri(frames[k]) for k in ROLES}),
                     ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    return (maker.PAGE.replace("闭爪前","遥操作首个峰值")
            .replace("preclose_", "teleop_peak_")
            .replace("冻结原图","录像帧")
            .replace("冻结时间","反馈时间")
            .replace("<main>",'<main><a href="../index.html">返回五条索引</a>'
                     '<p>遥操作试后复核 · 无控制权 · 无真值 · 不属于自主交接记录。'
                     '没有三路可辨认的同一实体标记时，请放弃方向点，导出空标注。</p>')
            .replace("@PAYLOAD@",raw))


def check(item,labels):
    m = item["meta"]
    require(m["schema"] == SCHEMA and m["transition"] is False and not m["eligible_for_rl"]
            and m["source_sha256"] == digest(item["source"]), "wrong review evidence")
    keys(labels, (*m,"status","target","centers","axes","same_point_confirmed","reason"))
    require(digest({k:labels[k] for k in m}) == digest(m), "wrong frame or source")
    for f in ("centers","axes"):
        keys(labels[f],ROLES)
    if labels["status"] == "abstained":
        require(labels["target"] is None and labels["same_point_confirmed"] is False
                and labels["reason"] in ("uncertain_target","occluded","uncertain_axis","other")
                and all(labels[f][k] is None for f in ("centers","axes") for k in ROLES), "bad abstention")
        return False
    require(labels["status"]=="marked" and labels["same_point_confirmed"] is True
            and labels["reason"] is None and labels["target"]=="pull_out_lu", "unconfirmed")
    for k in ROLES:
        for f in ("centers","axes"):
            xy = labels[f][k]
            require(isinstance(xy,list) and len(xy)==2 and all(type(v) is int and 0<=v<n
                    for v,n in zip(xy,m["size_wh"][k])), "invalid pixel")
        require(labels["centers"][k]!=labels["axes"][k], "coincident points")
    return True


def build(out):
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    items, links = [], []
    for part in ("history","110133"):
        path = OFF/"20261225-14-teleop-windows/results"/part/"windows.csv"
        with path.open(encoding="utf-8-sig",newline="") as fh:
            for row in csv.DictReader(fh):
                if (row["kind"],row["target"],row["attempt"]) != ("遥操作抓拔","左上","1"):
                    continue
                eid = row["trial_id"]
                folder = CODES/"work/bench"/(eid[:8]+"-teleop")/"raw"/eid
                item,frames = collect(folder,path,row)
                html = out/(eid+".html")
                html.write_text(page(item,frames), encoding="utf-8")
                item.update(page=html.name, page_sha256=checksum(html))
                s = item["source"]
                links.append(f'<li><a href="{out.name}/{html.name}">{eid}</a>'
                             f'　反馈 {s["feedback_seq"]}　开度 {s["state56"][7]:g}</li>')
                items.append(item)
    require(len({i["meta"]["episode_id"] for i in items})==len(items)==5,"unexpected trial set")
    (out/"manifest.json").write_text(json.dumps(items,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    return """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>五条遥操作录像 · 试后复核</title>
<style>body{max-width:850px;margin:4rem auto;padding:15px;font:17px/1.65 system-ui;background:#edf5f5;color:#143551}
li{padding:15px;border-bottom:1px solid #bfd6d8}a{color:#006057}h1{font-size:26px}</style>
<h1>遥操作首个开合窗口 · 三路图试后复核</h1>
<p>每条只取第一段张开的首个峰值。按腕部、左侧、右侧逐张点环心和同一处实体标记，再核对目标。
可用浏览器缩放。视角不同，不能把每张图的最上沿、反光点或视觉轮廓当作同一处标记。</p>
<ol>"""+''.join(links)+"""</ol>
<p>任一视角被遮挡、方向点无法对应、目标不确定时，请下载空标注。复位批次未知。
这些图没有自主控制、接触真值、交接证明或训练资格。</p>
<a href="results/manifest.json">查看帧号、原件路径、时间与摘要</a></html>"""


def verify(path):
    labels = load_json(path)
    found = [item for item in load_json(OUT/"results/manifest.json")
             if item["meta"]["episode_id"] == labels["episode_id"]]
    require(len(found)==1,"unknown or repeated trial")
    item = found[0]
    require(checksum(OUT/"results"/item["page"]) == item["page_sha256"],"changed page")
    marked = check(item,labels)
    return dict(episode_id=labels["episode_id"], status=labels["status"], marked=marked,
                ground_truth=False, eligible_for_rl=False, control_released=False)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",type=Path)
    cli.add_argument("--out",type=Path,default=OUT)
    args = cli.parse_args()
    if args.check:
        print(json.dumps(verify(args.check)))
    else:
        require(args.out.resolve().is_relative_to(OUT.resolve()),"outside review folder")
        index = build(args.out/"results")
        with (args.out/"index.html").open("x",encoding="utf-8") as f:
            f.write(index)
