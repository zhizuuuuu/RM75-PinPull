"""Read one saved SFT session, without controller imports or any dispatch API.

Times are host monotonic seconds. Model points, driver calls, position reports
and measured feedback are separate evidence. Nothing here labels grasp success,
the end of a physical closure or the beginning of a subsequent skill.
"""
from __future__ import annotations

import json
import math
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


WRENCH = ("fx", "fy", "fz", "mx", "my", "mz")
_FILE_ERRORS = (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile, OverflowError)


def _num(x):
    if isinstance(x, (float, int, np.integer, np.floating)) and not isinstance(x, bool):
        try:
            if math.isfinite(x):
                return float(x)
        except OverflowError:
            pass
    return None


def _int(x):
    n = _num(x)
    return int(n) if n is not None and n.is_integer() else None


def _read(folder, name, issues):
    try:
        value = json.loads((folder / name).read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError
        return value
    except _FILE_ERRORS:
        issues.append(f"{name} 缺失或格式异常")
        return {}


def _events(folder, issues):
    rows, complete = [], True
    try:
        with (folder / "events.jsonl").open(encoding="utf-8-sig") as f:
            for i, line in enumerate(f, 1):
                try:
                    r = json.loads(line)
                    if not isinstance(r, dict) or not isinstance(r.get("event"), str):
                        raise ValueError
                    rows.append(r)
                except (TypeError, ValueError):
                    complete = False
                    issues.append(f"事件第 {i} 行无法读取")
    except _FILE_ERRORS:
        issues.append("events.jsonl 缺失或未完整读取")
        complete = False
    return rows, complete


def _blocks(folder, events, log_complete, issues):
    """Completed chunk indices, not concatenated prefix lengths, delimit blocks."""
    blocks = {}
    for path in sorted(folder.glob("*_actions.npz")):
        m = re.fullmatch(r"(\d{5,})_actions\.npz", path.name)
        if not m:
            issues.append(f"无法识别动作文件编号 {path.name}")
            continue
        idx = int(m[1])
        try:
            with np.load(path, allow_pickle=False) as z:
                a = z["actions"]
            if (a.ndim != 2 or len(a) == 0 or a.shape[1] < 8 or a.dtype.kind not in "iuf"
                    or not np.isfinite(a).all() or idx in blocks):
                raise ValueError
            blocks[idx] = a
        except _FILE_ERRORS:
            issues.append(f"{path.name} 无有效动作矩阵")
    if not blocks:
        issues.append("未找到有效预测块")
    elif sorted(blocks) != list(range(len(blocks))):
        issues.append("预测文件编号不连续，缺失块不计入点数")
    # A dropped chunk_complete could shift every following index. Only a
    # complete event log can support labels for never-visited points.
    seen = {}
    block, n = 0, 0
    bad = set()
    for e in events:
        if e["event"] == "chunk_complete":
            idx = _int(e.get("index"))
            if idx != block or _int(e.get("executed_steps")) != n:
                issues.append(f"第 {block+1} 块完成事件与模型点不一致")
                bad.add(block)
                if idx is not None:
                    bad.add(idx)
            block, n = (block if idx is None else idx)+1, 0
        elif e["event"] == "model_action":
            j = _int(e.get("model_step"))
            if j != n or block not in blocks or not 0 <= j < len(blocks[block]):
                if block not in bad:
                    issues.append(f"第 {block+1} 块动作序号或预测文件缺失")
                bad.add(block)
            else:
                raw = blocks[block][j]
                joints = e.get("target_joints_deg")
                if (_num(e.get("gripper_target")) != float(raw[7]) or
                        (joints is not None and not np.array_equal(joints, raw[:7]))):
                    bad.add(block)
                    issues.append(f"第 {block+1} 块第 {j+1} 点目标不符")
                else:
                    seen[block, j] = e
            n += 1
    steps = []
    for idx, a in sorted(blocks.items()):
        for j, point in enumerate(a):
            e = seen.get((idx, j))
            known = idx not in bad and log_complete
            visited = (e is not None) if known else None
            stamp = _num(e.get("monotonic_s")) if visited else None
            if visited and stamp is None:
                issues.append("已到达模型点缺少时间戳")
            planned = e.get("gripper_planned") if visited else None
            steps.append(dict(block=idx+1, step=j+1, predicted=float(point[7]),
                              visited=visited, visited_at_s=stamp,
                              gripper_planned=planned if type(planned) is bool else None,
                              **{f'predicted_j{k+1}_deg':float(v) for k,v in enumerate(point[:7])}))
    return steps


def _status(folder, name, fields, ts, seq, issues):
    """Auxiliary streams must refer to the very same feedback packets."""
    try:
        with np.load(folder / name, allow_pickle=False) as z:
            if not (np.array_equal(z["sequence"], seq) and np.array_equal(z["received_at_s"], ts)):
                raise ValueError
            result = {}
            for k in fields:
                values = z[k]
                mask = z[k+"_present"] if k+"_present" in z else np.ones(len(ts), dtype=bool)
                if values.shape != ts.shape or mask.shape != ts.shape or mask.dtype.kind != "b":
                    raise ValueError
                result[k] = [_int(v) if valid else None for valid, v in zip(mask, values)]
                if None in result[k]:
                    issues.append(f"{name} 的 {k} 有缺失，保持空值")
            return result
    except _FILE_ERRORS:
        issues.append(f"{name} 缺失或未能按序号和时间配对，状态保留未知")
        return {k: [None] * len(ts) for k in fields}


def _feedback(folder, issues):
    try:
        with np.load(folder / "feedback.npz", allow_pickle=False) as z:
            ts, seq, state = z["received_at_s"], z["sequence"], z["state"]
        if (ts.ndim != 1 or len(ts) == 0 or seq.shape != ts.shape or state.shape != (len(ts),56)
                or seq.dtype.kind not in "iu" or ts.dtype.kind not in "fiu" or state.dtype.kind not in "fiu"
                or not np.isfinite(ts).all() or not (ts[1:] > ts[:-1]).all()
                or not (seq[1:] > seq[:-1]).all() or seq[0] < 0):
            raise ValueError
    except _FILE_ERRORS:
        issues.append("feedback.npz 缺失、为空、维度不正确或时间序号异常，未关联实测")
        return []
    if (np.diff(seq) != 1).any():
        issues.append("反馈序号有缺口，未插值")
    modes = _status(folder, "arm_modes.npz", ["arm_mode"], ts, seq, issues)
    plus = _status(folder, "plus_status.npz", ["dof_state", "system", "dof_error", "online_code"],
                   ts, seq, issues)
    rows = []
    for i, x in enumerate(state):
        pos = _num(x[7])
        if pos is None or not 0 <= pos <= 1000:
            issues.append("开度无效，未填补")
            pos = None
        force = [_num(v) for v in x[13:19]]
        valid = None not in force and any(force)
        row = dict(seq=int(seq[i]), time_s=float(ts[i]), opening=pos, speed=_num(x[32]),
                   arm_mode=modes["arm_mode"][i], wrench_valid=valid)
        row.update((k,v[i]) for k,v in plus.items())
        row.update(zip(WRENCH,force))
        row.update({f'actual_j{k+1}_deg':_num(v) for k,v in enumerate(x[:7])})
        if any(row[f'actual_j{k+1}_deg'] is None for k in range(7)):
            issues.append('部分关节读数缺失，保留空值')
        rows.append(row)
    return rows


def _call(rec):
    """Keep the controller's ACK timestamp distinct from a Python return."""
    end = _num(rec.get("returned_at_s"))
    start = _num(rec.get("entered_at_s"))
    sent = _int(rec.get("sent"))
    ok = rec.get("succeeded")
    if rec.get("cancelled_before_call"):
        status = "cancelled"
    elif rec.get("event") == "gripper_command":
        status = "event_only"
    elif end is None:
        status = "no_return"
    elif start is None or end < start:
        status = "invalid_timing"
    elif ok is False:
        status = "error"
    elif ok is True and sent is not None:
        status = "returned"
    else:
        status = "unknown"
    return dict(call_id=_int(rec.get("call_id")), entered_at_s=start, returned_at_s=end,
                requested=_num(rec.get("requested")), mapped_target=_int(rec.get("mapped_target")),
                sent=sent if status in ("returned","event_only") else None,
                succeeded=ok if type(ok) is bool else None, ack_status=status, event_s=None,
                ack_s=None, settled_s=None, actual=None, settled_seq=None, block=None, step=None,
                prior_readout=None, prior_seq=None, prior_age_ms=None,
                after_count=None, after_min=None, after_max=None, after_last=None,
                after_first_seq=None, after_last_seq=None,
                error=str(rec["error"]) if rec.get("error") else None)


def _items(obj, key, issues):
    array = obj.get(key, [])
    if isinstance(array, list) and all(isinstance(e,dict) for e in array):
        return array
    issues.append(f"{key} 列表异常")
    return []


def _calls(timing, events, feedback, issues):
    times = [r["time_s"] for r in feedback]
    records = _items(timing,"calls",issues) + _items(timing,"active_calls",issues)
    calls = [_call(c) for c in records if c.get("operation")=="command_gripper"]
    calls.sort(key=lambda c: c["entered_at_s"] if c["entered_at_s"] is not None else math.inf)
    stops = sorted(t for e in events if e["event"] in ("arm_stop_requested", "operator_stop")
                   and (t := _num(e.get("monotonic_s"))) is not None)
    for i, c in enumerate(calls):
        if c["ack_status"] != "returned":
            issues.append(f"夹爪调用 {c['call_id']} 未确认正常返回，{c['ack_status']}")
        if c["entered_at_s"] is not None:
            j = bisect_right(times,c["entered_at_s"])-1
            if j >= 0:
                age = c["entered_at_s"] - times[j]
                c["prior_age_ms"] = round(age*1000,4)
                if age <= .05:
                    c.update(prior_readout=feedback[j]["opening"], prior_seq=feedback[j]["seq"])
                else:
                    issues.append("夹爪调用前反馈早于 50 毫秒，留空")
        if c["ack_status"] == "returned" and feedback:
            # A host call can straddle a stop. Only show subsequent readings
            # before either a later command or stop. This is not a grasp label.
            k = bisect_left(stops, c["entered_at_s"])
            upper = stops[k] if k < len(stops) else math.inf
            if i+1 < len(calls):
                nxt = calls[i+1]["entered_at_s"]
                if nxt is None:
                    continue
                upper = min(upper, nxt)
            start = bisect_right(times, c["returned_at_s"])
            segment = feedback[start:bisect_left(times, upper)]
            values = [row["opening"] for row in segment if row["opening"] is not None]
            c["after_count"] = len(values)
            if values:
                c.update(after_min=min(values), after_max=max(values),
                         after_last=segment[-1]["opening"],
                         after_first_seq=segment[0]["seq"], after_last_seq=segment[-1]["seq"])
    # A single worker serializes the SDK calls. Keep a return-only log event
    # unpaired when actual call intervals are missing or contradictory.
    def before_next(i, stamp):
        return (i+1 == len(calls) or calls[i+1]["entered_at_s"] is None
                or stamp < calls[i+1]["entered_at_s"])
    extra = []
    for e in events:
        if e["event"] != "gripper_command":
            continue
        t = _num(e.get("monotonic_s"))
        found = [c for i,c in enumerate(calls)
                 if c["ack_status"]=="returned" and c["event_s"] is None and t is not None
                 and c["returned_at_s"] <= t and before_next(i,t) and c["sent"] == _int(e.get("sent"))
                 and c["requested"] == _num(e.get("requested"))]
        if len(found)==1:
            found[0]["event_s"] = t
        else:
            issues.append("存在不能与计时文件配对的夹爪事件，保留为单独记录")
            extra.append(dict(_call(e), event_s=t))
    if any(c["event_s"] is None and c["ack_status"]=="returned" for c in calls):
        issues.append("有夹爪调用返回记录未匹配到事件")
    for e in events:
        co = e.get("coordination")
        if e["event"] != "chunk_complete" or not isinstance(co,dict):
            continue
        for r in _items(co, "gripper_results", issues):
            ack, at = _num(r.get("ack_s")), _num(r.get("settled_s"))
            actual = _num(r.get("actual"))
            idx, j = _int(e.get("index")), _int(r.get("model_step"))
            if None in (ack, at, actual, idx, j) or at < ack:
                issues.append("到位回报字段缺失或时序错误")
                continue
            matched = [c for i,c in enumerate(calls)
                       if c["ack_status"]=="returned" and c["settled_s"] is None
                       and c["sent"] == _int(r.get("target")) and c["returned_at_s"] <= ack
                       and before_next(i,at)]
            if len(matched) != 1:
                issues.append("到位回报无法唯一对应夹爪调用")
                continue
            c = matched[0]
            c.update(ack_s=ack,settled_s=at,actual=actual,block=idx+1,step=j+1)
            k = bisect_right(times,at)-1
            if k >= 0 and times[k]==at and feedback[k]["opening"]==actual:
                c["settled_seq"] = feedback[k]["seq"]
            else:
                issues.append("到位回报无法用同一时刻的实测开度复核")
    return calls + extra


def trace_session(folder: Path) -> dict:
    """Return JSON-ready evidence for an archived single-session directory.

    Block/step are one-based. 'visited' means the executor logged this model
    waypoint, not that the gripper reached its target. 'complete' describes the
    program's exit only. Missing records are never findings of task failure.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)
    issues = []
    events, parsable = _events(folder, issues)
    log = _read(folder, "logging_status.json", issues)
    end = _read(folder, "completion.json", issues)
    status = _read(folder, "feedback_status.json", issues)
    timing = _read(folder, "control_timing.json", issues)
    counts = timing.get("counters") or {}
    if not isinstance(counts,dict) or counts.get("calls_evicted") or counts.get("diagnostic_errors"):
        issues.append("控制计时记录存在覆盖或内部错误")
    if timing.get("complete") is False:
        issues.append("控制计时记录未完整收尾")
    finalized = "failure" in end
    intact = (parsable and finalized and log.get("writer_stopped") is True
              and log.get("dropped_events")==0 and "writer_error" in log and not log["writer_error"])
    if not intact:
        issues.append("日志完整性未确认，未标注各模型点是否走到")
    operator = [e for e in events if e["event"]=="operator_stop"]
    fail = end.get("failure") or timing.get("execution_fault")
    cleanup = end.get("cleanup_errors")
    if operator:
        reason = "现场停止"
    elif fail:
        reason = str(fail)
    elif cleanup:
        reason = f"收尾异常 {cleanup}"
    elif not finalized:
        reason = "无结束记录"
    elif end.get("sdk_workers_stopped") is False:
        reason = "控制进程收尾未确认"
    else:
        reason = "程序正常结束"
    steps = _blocks(folder, events, intact, issues)
    feedback = _feedback(folder, issues)
    calls = _calls(timing, events, feedback, issues)
    if status.get("invalid_callback_count") or status.get("error"):
        issues.append("有被拒反馈或末尾异常，首个异常时刻不可仅凭累计条数确定")
    if status.get("overwritten") or _int(status.get("retained",len(feedback))) != len(feedback):
        issues.append("反馈条数不符或发生覆盖")
    if any(r["dof_state"] == 3 or any(r[k] not in (None,0) for k in
                                      ("system","dof_error","online_code")) for r in feedback):
        issues.append("夹爪状态需复核")
    zero = sum(all(r[k]==0 for k in WRENCH) for r in feedback)
    invalid = sum(not r["wrench_valid"] for r in feedback)
    if invalid:
        issues.append("六维力有全零或非有限读数，禁止用于力特征")
    positions = [r["opening"] for r in feedback if r["opening"] is not None]
    drop = None
    if positions:
        high = positions[0]
        drop = 0.
        for x in positions:
            high = max(high, x)
            drop = max(drop,high-x)
    visited = [s for s in steps if s["visited"] is True]
    unvisited = [s for s in steps if s["visited"] is False]
    sent = [c["sent"] for c in calls if c["sent"] is not None]
    def status_text(key):
        value = status.get(key)
        return str(value) if value is not None else None

    summary = dict(
        session=folder.name, episode_id=status_text("episode_id"), mode=status_text("mode"),
        complete=bool(finalized and not fail and not cleanup and not operator
                      and end.get("sdk_workers_stopped") is not False),
        stop_reason=reason, failure=str(fail) if fail else None, log_complete=intact,
        operator_stop=bool(operator),
        operator_stop_s=_num(operator[0].get("monotonic_s")) if operator else None,
        predicted_points=len(steps), visited_points=len(visited), unvisited_points=len(unvisited),
        unknown_points=len(steps)-len(visited)-len(unvisited),
        pred_peak=max((s["predicted"] for s in steps),default=None),
        visited_peak=max((s["predicted"] for s in visited),default=None),
        unvisited_peak=max((s["predicted"] for s in unvisited),default=None),
        model_action_count=sum(r["event"]=="model_action" for r in events),
        call_count=sum(c["ack_status"]!="event_only" for c in calls),
        sent_count=len(sent), sent_peak=max(sent, default=None),
        pending_count=sum(c["ack_status"]=="no_return" for c in calls),
        settled_count=sum(c["settled_s"] is not None for c in calls),
        feedback_count=len(feedback), feedback_min=min(positions, default=None),
        feedback_peak=max(positions, default=None), largest_drop_after_peak=drop,
        last_readout=feedback[-1]["opening"] if feedback else None,
        first_feedback_s=feedback[0]["time_s"] if feedback else None,
        last_feedback_s=feedback[-1]["time_s"] if feedback else None,
        max_feedback_gap_s=max((b["time_s"]-a["time_s"] for a,b in zip(feedback,feedback[1:])),default=None),
        feedback_invalid_count=_int(status.get("invalid_callback_count")),
        feedback_error=status_text("error"), force_zero_count=zero, force_invalid_count=invalid,
        last_dof_state=feedback[-1]["dof_state"] if feedback else None,
        last_arm_mode=feedback[-1]["arm_mode"] if feedback else None,
    )
    for k in WRENCH:
        vals = [r[k] for r in feedback if r["wrench_valid"]]
        summary[k+"_min"] = min(vals, default=None)
        summary[k+"_max"] = max(vals, default=None)
    return dict(summary=summary,steps=steps,calls=calls,feedback=feedback,
                issues=list(dict.fromkeys(issues)))


def joint_returns(folder, feedback, issues):
    """Join by the exact recorded state sequence. Never infer completion or use a later reading."""
    try:
        with np.load(Path(folder)/"joint_commands.npz",allow_pickle=False) as f:
            t,seq,targets=(f[k] for k in ('returned_at_s','state_sequence','target_joints_deg'))
            loss,errors=_int(f["overwritten"].item()),_int(f["errors"].item())
        if (t.ndim!=1 or t.shape!=seq.shape or targets.shape!=(len(t),7)
                or seq.dtype.kind not in "iu" or t.dtype.kind not in "fiu" or targets.dtype.kind not in "fiu"
                or not np.isfinite(t).all() or not (t[1:]>=t[:-1]).all() or not np.isfinite(targets).all()):
            raise ValueError()
    except _FILE_ERRORS:
        issues.append("缺少有效关节指令返回记录，保留未知")
        return None
    if loss!=0 or errors!=0:
        issues.append("关节指令日志有覆盖、错误或计数缺失，只显示已保存部分")
    states={r['seq']:r for r in feedback}
    rows=[]
    for i,(stamp,s,q) in enumerate(zip(t,seq,targets)):
        sample=states.get(int(s))
        if not sample or sample['time_s']>stamp:
            sample=None
            issues.append("部分关节指令的状态序号或时刻无法对应，未用其他反馈代替")
        row=dict(order=i+1,returned_at_s=float(stamp),state_sequence=int(s),
                 referenced_feedback_s=sample['time_s'] if sample else None,
                 age_ms=1000*(float(stamp)-sample['time_s']) if sample else None)
        row.update({f'target_j{k+1}_deg':float(v) for k,v in enumerate(q)})
        rows.append(row)
    return rows
