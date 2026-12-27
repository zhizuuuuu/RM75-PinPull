"""Review a single closed pilot session. Never calculate success from file health."""
from __future__ import annotations

from html import escape
from os.path import relpath
from pathlib import Path
import sqlite3
from urllib.parse import quote

from .files import DEFAULT, audit, digest, inside, new_dir, read, require, write
from ..field.store import OPTIONS

CAMERA_ORDER = (("hand_camera", "腕部"), ("left_camera", "左侧"), ("right_camera", "右侧"))


def alignment(trial):
    entries = sorted(trial.alignments.glob("*/pairing.json"))
    if not entries:
        return None, None
    source = inside(trial.root, entries[-1])
    record = read(source)
    marker = inside(trial.root, source.with_name("markers.csv"))
    phone = trial.phone()
    cam = record["fit"]["camera"]
    video = trial.video(cam)
    require(record["episode"] == trial.episode and record["fit"]["clip_id"] == phone.stem,
            "对时记录与试次或手机不匹配")
    require(record["marker_hash"] == digest(marker), "对时表内容已变更，请重新核对")
    for p in (phone, video, video.with_name(cam + "_frames.csv"), trial.session/"config.json"):
        require(record["sources"][str(p.relative_to(trial.root))] == digest(p), "录像或时刻表已变更，请重新对时")
    return marker, phone


def inspect_trial(trial):
    issues, notes = [], []
    markers = phone = None
    try:
        markers, phone = alignment(trial)
    except (ValueError, OSError, TypeError, IndexError, KeyError) as exc:
        notes.append(str(exc))
    record = audit.audit(trial.session, markers, decode=True, phone_video=phone)
    # The standalone capture auditor assumes a separate phone track. For the
    # built-in cameras, each frame already carries the capture host's timestamp.
    record["warnings"] = [w for w in record["warnings"] if w != "no phone markers supplied"]
    issues.extend(record["errors"])
    messages = {
        "phone and reference elapsed times differ by over two median frame intervals":
            "手机和相机的首尾跨度差超过两个参考帧间隔，请核对是否选了同一事件",
        "only two phone markers, no independent residual check":"仅有两点，无法核实中间误差",
        "phone markers do not span all joint returns":"共同事件未覆盖全部动作，请复查首尾",
        "phone alignment residual exceeds a median reference frame interval":"对时中间偏差超过参考帧间隔，请核对事件",
        "long feedback intervals, inspect timestamps":"连续反馈存在较长间隔，请检查时间戳",
        "constant force channels":"力通道未变化，请检查采集",
    }
    notes.extend(messages.get(w,w) for w in record["warnings"])
    sync = record.get("phone_sync")
    if markers and not (sync and sync.get("phone_pts_verified")):
        issues.append("手机帧时间未通过核对")
    synthetic, mode = record["synthetic"], record["mode"]
    if synthetic and (trial.root == DEFAULT.resolve() or trial.episode.startswith("SFT_")):
        issues.append("模拟数据混入台架编号或目录，须隔离")
    if not synthetic and trial.episode.startswith("SIM_"):
        issues.append("实测与演练编号不匹配")
    if record["episode_id"] != trial.episode:
        issues.append("目录和采集编号不一致")
    if record.get("configured_step") != 135000:
        issues.append("采集使用的配置并非 135000 步")
    if mode in ("predict","run") and record["verified_server_step"] != 135000:
        issues.append("无法确认 135000 步服务身份")
    row = None
    if mode == "run":
        try:
            row = trial.ledger(synthetic)
        except (ValueError, OSError, KeyError, TypeError, sqlite3.Error) as exc:
            issues.append(str(exc))
        if row:
            if row["target"] != record["task"] or row["checkpoint_step"] != 135000:
                issues.append("目标或登记版本与采集不符")
            if row.get("outcome") in ("unused", None):
                issues.append("存在运行会话但未登记实际结果，需核对是否启动、中止或未执行")
            ref = (row.get("log_ref") or "").replace("\\", "/").rstrip("/")
            expected = str(trial.session.relative_to(trial.root))
            if not ref:
                notes.append("登记表中缺运行日志目录")
            elif not (ref == expected or ref.endswith("/"+expected)):
                issues.append("运行日志目录与本次试次不符，应为 "+expected)
            for k, label in (("elapsed_s","实测耗时"),("time_origin","计时起点"),("review_source","核验来源")):
                if row.get(k) in (None,""):
                    notes.append("缺少"+label+"，无法确认时保留未知")
            if row.get("assistance") == "unknown":
                notes.append("是否人工介入尚不确定")
            if row.get("outcome") == "unknown":
                notes.append("物理结果尚不确定，请保留本次启动")
            if row.get("review_source") == "self_phone" and not markers:
                notes.append("登记来源为手机录像，尚无可核对的手机对时表")
            if phone and (row.get("review_source") == "self_phone" or row.get("phone")):
                field = row.get("phone") or ""
                if phone.stem not in field:
                    notes.append("手机片段备注与同名录像需要人工核对")
            if row.get("skill") == "pi05" and row.get("outcome") == "pass":
                if any(row.get(k) != "yes" for k in ("target_correct","grasped","detached")) or row.get("dropped") != "no":
                    notes.append("已登记抓拔达标，请再查目标、夹持、完全脱离及掉落证据")
                if not row.get("hold_s"):
                    notes.append("持有时长待核对，尚未设正式持有窗口")
    elif trial.episode.startswith(("SFT_", "SIM_")):
        issues.append("静态或无运动预测使用了实操编号，请勿混入抓拔统计")
    return dict(episode=trial.episode, synthetic=synthetic, session=str(trial.session.relative_to(trial.root)),
                mode=mode, status="review" if issues or notes else "records_matched",
                issues=issues, notes=notes, capture=record, operator_record=row,
                markers=str(markers.relative_to(trial.root)) if markers else None,
                independent_rater=False, training_eligible=False, physical_result=None)


def render(r, video_dir=None):
    rec=r["capture"]
    row=r["operator_record"] or {}
    def e(x):
        return escape(str(x if x is not None else "未记录"))
    mode={"run":"抓拔记录","inspect":"静态试录","predict":"无运动预测"}.get(r["mode"],"待核对")
    origin={True:"模拟演练",False:"现场记录"}.get(r["synthetic"],"来源待查")
    title="请复核记录" if r["status"]=="review" else "记录已对上"
    status="｜".join([origin,mode, r["episode"]])
    items="".join(f"<li>{e(v)}</li>" for v in r["issues"]+r["notes"])
    fb=rec.get("feedback") or {}
    sync=rec.get("phone_sync") or {}
    residuals=sync.get("interior_residual_s",[])
    pairs=[("运行目录",r["session"]),("目标",OPTIONS["target"].get(rec.get("task"))),
           ("服务身份",rec.get("verified_server_step") if r["mode"]!="inspect" else "静态无推理"),
           ("观测数",rec.get("observation_count")),("已对齐动作块",rec.get("matched_chunks","无")),
           ("连续反馈条数",fb.get("samples"))]
    if sync:
        pairs.extend([("手机对时点",sync.get("marker_count")),
                      ("中间标记偏差（毫秒）","、".join(f"{1000*v:.2f}" for v in residuals) or "无法估计"),
                      ("首尾跨度差（手机减相机）",f'{1000*sync["elapsed_difference_s"]:.2f} 毫秒'),
                      ("时间映射斜率",f'{sync["slope"]:.6f}')])
    if fb:
        pairs.append(("反馈覆盖时长", f'{fb["end_s"]-fb["start_s"]:.2f} 秒，含准备和收尾'))
    links = []
    for cam, label in CAMERA_ORDER:
        info=rec["cameras"].get(cam,{})
        pairs.append((label+"相机", f'{info["recorded"]} 帧，丢失 {info["dropped"]} 帧' if info else "待查"))
        if video_dir and info:
            prefix = quote(video_dir + "/" + cam)
            links.append(f'<a href="{prefix}.mp4">{label}原片</a> · <a href="{prefix}_frames.csv">帧时刻表</a>')
    if row:
        pairs.extend([("登记修订版",row["revision"]),("实测耗时（秒）",row.get("elapsed_s")),
                      ("计时依据",row.get("time_origin") or None)])
        for key, label in (("outcome","本人登记"),("assistance","介入"),("failure","首个问题"),("review_source","复核来源")):
            pairs.append((label, OPTIONS[key].get(row.get(key))))
    table="".join(f"<tr><th>{e(a)}</th><td>{e(b)}</td></tr>" for a,b in pairs)
    guide = ("先看腕部相机，确认销钉是否完全脱离孔座、夹爪是否持续持有。"
             "再用左右画面核对目标、遮挡、掉落和介入。看不清就标未知。"
             if r["mode"] == "run" else
             "先看腕部画面，再检查左右相机视野和连续反馈。此阶段不评定抓拔结果。")
    timing = "三路录像起点可能不同。请按各自帧时刻表的主机时间复查同一事件。"
    if sync:
        timing += "手机对时偏差只辅助检查，仍需核实是否选中了同一事件。"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(status)}</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:820px;margin:3vh auto;padding:20px;color:#173a44;overflow-wrap:anywhere}}
header{{padding:20px;background:#103945;color:white;border-radius:14px}}h1{{margin:6px 0}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border-bottom:1px solid #cdd;text-align:left}}th{{width:32%}}li{{color:#93431c}}a{{color:teal}}</style>
<header>{e(status)}<h1>{title}</h1>记录完整性和抓拔效果分别判断。本人复看不计作独立评审。</header>
<ul>{items}</ul><p>{guide}首批摸底不直接进入训练。</p>
<nav>{"　".join(links)}</nav><p>{timing}</p>
<table>{table}</table><p><a href="review.json">查看完整记录</a></p></html>"""


def review(trial):
    r = inspect_trial(trial)
    folder = new_dir(inside(trial.root, trial.root/"results"/"review"/trial.episode))
    write(folder/"review.json", r)
    with (folder/"index.html").open("x", encoding="utf-8") as f:
        f.write(render(r, Path(relpath(trial.session / "video", folder)).as_posix()))
    return folder, r
