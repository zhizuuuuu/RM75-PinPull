"""只读核账。逐条检查原件、交接、派发、单条拟合条件和已有报告。只向标准输出写 JSON。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

from ..design import digest, load_json, name, number, require
from ..mbrl import replay
from ..sft_trace import joint_returns, trace_session
from . import closure, commands, journal, runtime, training

_BAD = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError,
        OverflowError, BadZipFile, EOFError)
_COUNTS = ("joint_attempts", "joint_returns", "joint_targets", "joint_input_matches",
           "joint_with_later_reading", "gripper_calls", "gripper_returns",
           "gripper_events_matched", "gripper_with_later_reading", "gripper_settled_matches")
_STAGES = ("transition_present", "handoff_present", "handoff_verified", "journal_present",
           "journal_verified", "dispatch_verified", "record_passed", "fit_verified")
_SIDECARS = ("transition.json", "handoff.json", "bridge.jsonl", "annotation.json", "snapshot.json")


def _events(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream]


def _sidecars(root, session, out):
    found = {}
    for filename in _SIDECARS:
        paths = [p / filename for p in (root, session) if (p / filename).is_file()]
        for path in paths:
            out["files"][str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
        if len(paths) == 1:
            found[filename] = paths[0]
        if len(paths) > 1:
            out["gaps"].append(f"{filename} 有多个来源，不能任选其一")
            out["ambiguous"].append(filename)
        if filename in _SIDECARS[:3]:
            stage = "journal" if filename == "bridge.jsonl" else filename.split(".")[0]
            out[stage + "_present"] = bool(paths)
    return found


def _bind_handoff(proof, episode, session, feedback, history, status, events):
    """交接证明逐包与原始轨迹对齐。SDK 返回、预测尾点和截断事件均不能补 ACK。"""
    import numpy as np

    point = closure.verify_handoff(proof)
    require(proof.get("origin") == {"episode_id": episode, "synthetic": False}
            and proof["origin"]["synthetic"] is False, "交接来源或试次不匹配")
    ready = point["ready_s"]
    require(status["columns_start_stop"]["joint_speed"] == [19, 26]
            and status["columns_start_stop"]["plus_speed"] == [32, 38],
            "未知速度列")
    require(not any(e["event"] in ("operator_stop", "arm_stop_requested", "arm_stop")
                    and e["monotonic_s"] <= ready for e in events), "交接前已停机")
    if status["invalid_callback_count"] or status.get("error"):
        first = status.get("first_invalid_callback")
        require(first and number(first["received_at_s"], "首次拒收时间") > ready,
                "无法排除交接前的反馈错误")
    packets = [e for e in proof["events"] if "seq" in e]
    acks = [(e["target"], e["ack_s"]) for e in proof["events"] if "ack_s" in e]
    calls = [g for g in history["grippers"] if g["entered_at_s"] <= ready]
    require(acks == [(g["sent"], g["ack_s"]) for g in calls]
            and all(g["event_s"] is not None and g["settled_seq"] is not None
                    and g["settled_seq"] <= packets[-1]["seq"] for g in calls),
            "闭爪请求、ACK 或稳定反馈无法与原件逐次配对")
    with np.load(session / "feedback.npz", allow_pickle=False) as f:
        velocities = f["state"][:, 19:26]
    require(len(velocities) == len(feedback), "反馈条数不匹配")
    timeline = [(r, v) for r, v in zip(feedback, velocities)
                if r["seq"] >= packets[0]["seq"] and r["time_s"] <= ready]
    require(len(timeline) == len(packets), "交接反馈区间不完整")
    for p, (r, v) in zip(packets, timeline):
        require(np.isfinite(v).all() and p["joint_still"] is bool((v == 0).all())
                and all(p[k] == r[k] for k in p if k != "joint_still"),
                f"交接反馈与原件不符，序号 {p['seq']}")
    return point


def _dispatch_windows(row, history, events):
    """技能名称只取自验过的事务。每段另查同钟、同一动作时窗内的低层返回和后续读数。"""
    legs = []
    stop = min((e["monotonic_s"] for e in events if e["event"] in
                ("operator_stop", "arm_stop_requested", "arm_stop")), default=float("inf"))
    for leg in row["trace"]["legs"]:
        receipt, result = leg["receipt"], leg["result"]
        start, end = receipt["dispatch_s"], result["end_s"]
        require(end < stop, "技能时窗包含停机")
        matched = [c for c in history["joints"] + history["grippers"]
                   if start <= c["entered_at_s"] < end and c["returned_at_s"] is not None
                   and (c.get("input_seq") is not None or c.get("event_s") is not None)
                   and c["after"] and c["after"]["first_s"] <= end]
        require(matched, "技能回执后无法核对底层返回和后续反馈")
        legs.append(dict(request_id=receipt["request_id"], actual=receipt["actual"],
                         dispatch_s=start, dispatch_ref=receipt["dispatch_ref"],
                         start_s=result["start_s"], end_s=end, matched_calls=len(matched)))
    return legs


def _fit_evidence(report, record, fit_row):
    """只认接纳本条的当轮报告。已拟合的历史前缀不能为本次新提交作证。"""
    require(record["synthetic"] is False and record["source"] == "autonomous"
            and record["condition"] == "natural", "非真实自然自主记录")
    policy, rows, episodes, batches = training._previous(record["trace"]["config"], report)
    episode = record["episode_id"]
    entries = [e for e in report["audit"] if e["episode_id"] == episode]
    accepted = report["accepted"]
    require(type(accepted) is int and 0 < accepted <= len(rows)
            and sum(not e["reasons"] for e in report["audit"]) == accepted
            and len(entries) == 1 and not entries[0]["reasons"]
            and entries[0]["record_sha256"] == digest(record)
            and episode in episodes and record["batch"] in batches
            and [r for r in rows if r["episode_id"] == episode] == [fit_row]
            and fit_row in rows[-accepted:] and policy["round"] == record["round"]
            and policy["bridge_release"] == digest(record["trace"]["release"])
            and report["calibrated_by"] == record["decision"]["calibrated_by"],
            "拟合报告未能核准本次提交")
    return policy["version"]


def _record_input(root, path, reviewed, inventory):
    """后段录入与拟合后复核都须登记同一份已验输入，保留试次相对路径。"""
    ref = reviewed["decision"]["signals"]["hand"]["ref"]
    filename = ref.partition("#sha256=")[0]
    require(filename == Path(filename).name and "\\" not in filename and filename.endswith(".npz"),
            "决策输入文件名无效")
    archive = path.parent / filename
    require(archive.resolve().parent == path.parent.resolve() and
            archive.resolve().is_relative_to(root.resolve()), "决策输入不在试次日志目录")
    key = str(archive.relative_to(root))
    checksum = sha256(archive.read_bytes()).hexdigest()
    require(ref == f"{filename}#sha256={checksum}/hand" and inventory.get(key, checksum) == checksum,
            "决策输入摘要不一致")
    inventory[key] = checksum


def _bridge(out, files, context, history, events, report, *, root):
    path = files["bridge.jsonl"]
    out["journal_events"] = dict(Counter(e["event"] for e in _events(path)))
    snapshot = load_json(files["snapshot.json"]) if "snapshot.json" in files else None
    row = journal.read(path, snapshot=snapshot)
    require(row["synthetic"] is False and row["source"] == "autonomous"
            and row["condition"] == "natural" and row["episode_id"] == out["episode_id"]
            and row["batch"] == out["batch"], "事务来源、条件、试次或批次不符")
    out["journal_verified"] = True
    out["split"] = row["split"]
    require(out["handoff_verified"] and not out["ambiguous"]
            and digest(row["trace"]["input"]["proof"]) == out["proof_sha256"],
            "未绑定唯一已验交接")
    require(context["source"] == "autonomous" and out["rl_enabled"] is True
            and history["synthetic"] is False, "缺少明确的真机自主 RL 采集声明")
    number(context["control_source_switch_s"], "控制源切换时间",
           low=out["handoff"]["ready_s"], high=row["execution"]["dispatch_s"])
    require(not history["issues"] and history["invalid_callback_count"] == 0
            and not history["feedback_error"] and out["complete"], "执行记录异常或中断")
    out["legs"] = _dispatch_windows(row, history, events)
    out["dispatch_verified"] = True
    require(context["training_eligible"] is True and row["split"] == "train",
            "采集声明不允许训练或属于评估集")
    require(out.get("field_notes", {}).get("assisted") != "yes"
            and out.get("field_notes", {}).get("closed") != "no", "现场记录与训练前提冲突")
    require("annotation.json" in files, "缺少独立复核文件")
    reviewed = journal.reviewed(path, load_json(files["annotation.json"]), snapshot=snapshot)
    require(reviewed["trace"]["seal"] == row["trace"]["seal"], "复核时事务发生变化")
    reasons = replay.audit({k: v for k, v in reviewed.items() if k != "trace"})
    require(not reasons, "单条审核未通过 " + ", ".join(reasons))
    fit_row = training._fit_row(row["trace"]["config"], reviewed, snapshot)
    _record_input(root, path, reviewed, out["files"])
    out["record_passed"] = True
    require(report is not None, "未提供已拟合的当轮报告")
    out["policy_version"] = _fit_evidence(report, reviewed, fit_row)
    out["fit_verified"] = True


def _inspect(root, out, report):
    if (root / "record.json").is_file() or list(root.glob("raw/*/record.json")):
        records = [root / "record.json"] if (root / "record.json").is_file() else sorted(
            root.glob("raw/*/record.json"))
        out["record_kinds"] = dict(Counter(load_json(p).get("kind", "未知") for p in records))
        out["state"] = "excluded"
        out["gaps"].append("遥操作、空载或非自主记录，不能替代已验真机派发")
        return
    sessions = list(root.glob("raw/*/*_run_*"))
    require(len(sessions) == 1, "必须指定只含一份原始运行记录的试次目录")
    session = sessions[0]
    out["session"] = str(session.relative_to(root))
    files = _sidecars(root, session, out)
    reg = load_json(root / "registration.json")
    ctx = load_json(root / "field_context.json")
    plan = load_json(root / "checks/planned_run.json")
    status = load_json(session / "feedback_status.json")
    episode = name(reg["episode_id"], "试次")
    out.update(episode_id=episode, batch=name(reg["batch"], "批次"), source=ctx["source"],
               rl_enabled=plan["rl_enabled"])
    require(episode == ctx["episode_id"] == session.parent.name == status["episode_id"]
            and ctx["reset_batch"] == reg["batch"]
            and reg["target"] == ctx["target"] == plan["task"] == status["task"]
            and status["mode"] == "run", "登记、来源、目标或原件不匹配")
    for path in [root / p for p in ("registration.json", "field_context.json",
                 "checks/planned_run.json", "results/field-review.csv", "results/finished.json")] + [
                 session / p for p in ("feedback_status.json", "events.jsonl", "feedback.npz",
                 "joint_commands.npz", "control_timing.json", "plus_status.npz", "arm_modes.npz",
                 "completion.json", "logging_status.json")]:
        if path.is_file():
            out["files"][str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
    review = root / "results/field-review.csv"
    if review.is_file():
        with review.open(encoding="utf-8-sig", newline="") as f:
            annotations = list(csv.DictReader(f))
        if (len(annotations) == 1 and annotations[0].get("trial_id") == episode
                and annotations[0].get("reset_batch") == reg["batch"]):
            out["field_notes"] = {k: annotations[0].get(k) for k in ("opened", "closed", "assisted")}
        else:
            out["gaps"].append("现场记录与试次不符，未引用")
    events = _events(session / "events.jsonl")
    trace = trace_session(session)
    info = trace["summary"]
    out.update({k: info[k] for k in ("visited_points", "feedback_count", "feedback_peak",
               "largest_drop_after_peak", "feedback_invalid_count", "feedback_error",
               "complete", "stop_reason", "failure", "log_complete")})
    out["issues"] = trace["issues"]
    out["merges"] = dict(Counter(e["gripper_merge_reason"] for e in events if
        e["event"] == "model_action" and e.get("gripper_merge_reason")
        and e.get("gripper_planned") is False))
    first = status.get("first_invalid_callback")
    stop = next((e["monotonic_s"] for e in events if e["event"] == "arm_stop"), None)
    out["first_invalid_relative_to_stop_event_ms"] = (
        round(1000 * (first["received_at_s"] - stop), 4) if first and stop is not None else None)
    gaps = out["gaps"]
    if ctx["source"] != "autonomous" or plan["rl_enabled"] is not True:
        gaps.append("非自主 RL 采集或计划未启用 RL")
    if ctx.get("training_eligible") is not True:
        gaps.append("未登记为训练用途")
    if "handoff.json" not in files:
        gaps.append("缺少唯一交接证明，截断、开度和本人复看均不能补证")
    if "bridge.jsonl" not in files:
        gaps.append("无唯一派发事务，缺少可回放的决策、技能回执和结果")
    if not runtime.FIELD_RELEASES:
        gaps.append("尚无验收放行的真机 RL 发布版本")
    if not (session / "control_timing.json").exists():
        issues = []
        returns = joint_returns(session, trace["feedback"], issues)
        finished = load_json(root / "results/finished.json")
        require(finished["episode_id"] == episode and finished["outcome"] == "unused"
                and not issues and returns == [] and info["log_complete"]
                and not info["feedback_count"] and status["valid_callback_count"] == 0
                and not info["model_action_count"] and not info["sent_count"]
                and not any(e["event"] == "gripper_command" for e in events),
                "控制时序缺失，不能判定未执行")
        out.update(state="unused", archived_joint_returns=0)
        gaps.append("初始化退出，未进入实动统计")
        return
    history = commands.replay_command_history(session, detail=True)
    history["gripper_with_later_reading"] = sum(
        bool(g["after"] and g["after"]["valid"]) for g in history["grippers"])
    out["commands"] = {k: history[k] for k in (*_COUNTS, "last_gripper", "synthetic")}
    out["issues"] = history["issues"]
    require(history["episode_id"] == episode
            and (history["synthetic"] is False or history["synthetic"] is None)
            and ctx["source"] in ("frozen_sft", "autonomous"),
            "合成、遥操作或未识别来源，不能计入实动")
    require((history["joint_targets"] or history["gripper_events_matched"])
            and info["feedback_count"], "未核对到低层实发与反馈")
    out["state"] = "commanded"
    if history["gripper_settled_matches"] < history["gripper_calls"]:
        gaps.append("部分夹爪调用缺少配对的稳定反馈")
    if info["feedback_invalid_count"] and not first:
        gaps.append("仅有拒收累计条数，首次异常时刻未知")
    if "handoff.json" in files:
        try:
            require(not out["ambiguous"] and info["log_complete"], "交接原件不唯一或事件不全")
            proof = load_json(files["handoff.json"])
            out["handoff"] = _bind_handoff(proof, episode, session, trace["feedback"],
                                            history, status, events)
            out["proof_sha256"] = digest(proof)
            out["handoff_verified"] = True
        except _BAD as exc:
            gaps.append(f"交接未通过核验，{exc}")
    if "bridge.jsonl" in files:
        _bridge(out, files, ctx, history, events, report, root=root)


def inspect_trial(path, *, report=None):
    """单条检查。record_passed 只表示单条条件通过，批次、去重和轮次仍以训练端为准。"""
    root = Path(path)
    out = dict(trial=root.name, episode_id=None, state="unknown", files={}, gaps=[],
               ambiguous=[], **dict.fromkeys(_STAGES, False))
    try:
        _inspect(root, out, report)
    except _BAD as exc:
        out["gaps"].append(f"核账中断，{exc}")
    return out


def summarize(paths, *, report=None):
    rows = [inspect_trial(path, report=report) for path in paths]
    require(rows, "未提供试次")
    ids = Counter(r["episode_id"] for r in rows if r["episode_id"])
    for row in rows:
        if ids[row["episode_id"]] > 1:
            row["state"] = "duplicate"
            row["record_passed"] = row["fit_verified"] = False
            row.pop("policy_version", None)
            row["gaps"].append("试次编号重复，整组不计数")
    unique = [r for r in rows if r["state"] != "duplicate"]
    commanded = [r for r in unique if r["state"] == "commanded"]
    return dict(schema="pinexp-intake-1", inputs=len(rows), field_release_count=len(runtime.FIELD_RELEASES),
                states=dict(Counter(r["state"] for r in rows)),
                commands={k: sum(r["commands"][k] for r in commanded) for k in _COUNTS},
                feedback_count=sum(r["feedback_count"] for r in commanded),
                stages={k: sum(r[k] for r in unique) for k in _STAGES}, trials=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="试次目录，可用通配符")
    parser.add_argument("--fit-report", type=Path, help="可选，当轮完整拟合报告")
    args = parser.parse_args()
    report = load_json(args.fit_report) if args.fit_report else None
    print(json.dumps(summarize(args.trials, report=report), ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
