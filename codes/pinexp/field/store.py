"""One append-only snapshot per operator action. No inferred physical labels."""
from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from math import isfinite
from pathlib import Path
import secrets
import sqlite3

SCHEMA = "pinexp-field-1"
MODES = {"demo": "模拟演练", "bench": "台架摸底"}
OBSERVATIONS = ("target_correct", "grasped", "detached", "dropped")
EVENTS = {"contact_s": "首次接触", "detached_s": "完全脱离", "hold_s": "连续持有时长",
          "failure_s": "首个问题", "assistance_s": "首次介入"}
DETAILS = ("time_origin", *EVENTS, *OBSERVATIONS, "review_source")
OPTIONS = {
    "target": {"pull_out_lu": "左上", "pull_out_ru": "右上", "pull_out_ld": "左下", "pull_out_rd": "右下"},
    "skill": {"pi05": "抓取并拔出", "advance": "继续拔取", "regrasp": "重新抓取",
              "check": "主动检查", "realign": "重新对准"},
    "initial": {"approach": "未接触", "held": "夹住且仍在孔中", "unheld": "未夹住且仍在孔中",
                "misaligned": "未对准", "unknown": "尚不确定"},
    "outcome": {"pass": "达标", "fail": "未达标", "unknown": "无法确认", "unused": "未执行"},
    "assistance": {"no": "无介入", "yes": "有介入", "unknown": "不确定"},
    "failure": {"none": "未观察到失败", "reach": "未到达", "misaligned": "未对准",
                "empty": "未夹住", "slip": "滑脱", "stall": "卡滞", "drop": "掉落", "wrong": "错目标",
                "timeout": "超时", "stop": "中止", "equipment": "设备异常", "other": "其他", "unknown": "不明"},
    **{k: {"yes": "是", "no": "否", "unknown": "无法确认", "unreached": "未到达"} for k in OBSERVATIONS},
    "review_source": {"self_wrist": "本人复看腕部相机录像", "self_logs": "本人复看三路录像或日志",
                      "self_phone": "本人复看固定机位手机录像",
                      "live": "仅现场观察", "other": "其他，见备注"},
}
SETUP = ("operator", "batch", "site", "target", "skill", "initial", "criterion")
RESULT = ("outcome", "assistance", "failure", "elapsed_s", "phone", "log_ref", "notes")
COLUMNS = ("mode", "checkpoint_step", "episode_id", "revision", "registered", "finished", *SETUP, *RESULT,
           "action", "editor", "reason", "saved_at", *DETAILS)
TZ = timezone(timedelta(hours=8))
LIMITS = {"operator": 80, "editor": 80, "batch": 80, "site": 80, "criterion": 240,
          "reason": 240, "notes": 2000, "phone": 500, "log_ref": 500, "time_origin": 240}


class Conflict(ValueError):
    """Another tab or operator changed the active entry."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked(data, keys):
    optional = set(DETAILS) if "outcome" in keys else set()
    # New forms omit the legacy phone reference. A revision that omits it preserves the old value.
    require(isinstance(data, dict) and set(keys) - {"phone"} <= set(data) <= set(keys) | optional,
            "请核对记录字段，必要时刷新页面。")
    result = {}
    for key, value in data.items():
        if key == "elapsed_s" or key in EVENTS:
            require(value is None or (type(value) in (int, float) and 0 <= value <= 86400 and isfinite(value)),
                    f"{EVENTS.get(key, '实测耗时')}应为 0 到 86400 秒，无法确认时请留空。")
        else:
            require(isinstance(value, str) and "\x00" not in value, "记录字段类型错误。")
            value = value.strip()
            if key in OPTIONS:
                require(value in OPTIONS[key] or (key in DETAILS and not value), "请选择所有必填选项。")
            else:
                require(len(value) <= LIMITS[key], "文字过长，请精简后保存。")
                require(value or key in ("phone", "log_ref", "notes", "time_origin"), "请填写所有必填信息。")
        result[key] = value
    if "outcome" in result:
        require(not (result["outcome"] == "fail" and result["failure"] == "none"), "未达标时请选择首个问题，可选不明。")
        require(result["outcome"] != "unused" or result["notes"], "未执行时请写明原因。")
    return result


def check_details(row):
    """Validate the merged snapshot so partial revisions cannot hide contradictions."""
    times = {key: row[key] for key in EVENTS if row.get(key) is not None}
    if row["outcome"] == "unused":
        require(not times and not any(row.get(k) for k in OBSERVATIONS),
                "未执行的试次请留空过程观察和分段时间。")
    if "failure_s" in times:
        require(row["failure"] != "none", "填写了问题时刻，请核对首个问题。")
    if "assistance_s" in times:
        require(row["assistance"] == "yes", "填写了介入时刻，请核对人工介入选项。")
    if "detached_s" in times or "hold_s" in times:
        require(row.get("detached") in (None, "", "yes"),
                "请核对完全脱离的观察与时间。无法确认脱离时请留空脱离与持有时间。")
    if "contact_s" in times and "detached_s" in times:
        require(times["contact_s"] <= times["detached_s"], "首次接触不能晚于完全脱离。")
    end = row["elapsed_s"]
    if end is not None:
        for key, seconds in times.items():
            require(seconds <= end, f"{EVENTS[key]}超出实测耗时，请核对统一计时起点。")
        if "hold_s" in times and "detached_s" in times:
            require(times["detached_s"] + times["hold_s"] <= end + 1e-9,
                    "完全脱离后连续持有的时段超出实测耗时。")


def current(history):
    latest = {}
    for row in history:
        latest[row["episode_id"]] = row
    return list(reversed(latest.values()))


def summarize(rows):
    # A registration alone is not a physical attempt. Unknown attempts remain in the denominator.
    result = {"registered": 0, "open": 0, "attempts": 0, "unassisted_pass": 0, "unknown": 0,
              "assisted": 0, "unused": 0, "failed": 0, "assistance_unknown": 0}
    for row in rows:
        result["registered"] += 1
        outcome = row.get("outcome")
        if outcome in (None, "unused"):
            result["open" if outcome is None else "unused"] += 1
            continue
        result["attempts"] += 1
        result["unassisted_pass"] += int(outcome == "pass" and row["assistance"] == "no")
        result["unknown"] += int(outcome == "unknown")
        result["failed"] += int(outcome == "fail")
        result["assisted"] += int(row["assistance"] == "yes")
        result["assistance_unknown"] += int(row["assistance"] == "unknown")
    return result


class Ledger:
    def __init__(self, directory, mode):
        require(mode in MODES, "工作区类型必须是 demo 或 bench。")
        self.root = Path(directory).resolve()
        self.mode = mode
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "field.sqlite"
        with self.connect(write=True) as db:
            db.execute("CREATE TABLE IF NOT EXISTS meta(schema TEXT NOT NULL, mode TEXT NOT NULL)")
            existing = db.execute("SELECT schema,mode FROM meta").fetchone()
            if existing is None:
                db.execute("INSERT INTO meta VALUES (?,?)", (SCHEMA, mode))
            else:
                require(existing == (SCHEMA, mode), "数据格式或模式不符，请分开保管演练和实测。")
            db.execute("""CREATE TABLE IF NOT EXISTS snapshots(
                         seq INTEGER PRIMARY KEY, episode TEXT NOT NULL, revision INTEGER NOT NULL,
                         payload TEXT NOT NULL, UNIQUE(episode, revision))""")

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    @staticmethod
    def history(db):
        return [json.loads(r[0]) for r in db.execute("SELECT payload FROM snapshots ORDER BY seq")]

    def export(self):
        with self.connect() as db:
            history = self.history(db)
        rows = current(history)
        return {"schema": SCHEMA, "mode": self.mode, "mode_label": MODES[self.mode], "options": OPTIONS,
                "records": rows, "revisions": history, "summary": summarize(rows),
                "by_skill": {key: summarize([r for r in rows if r["skill"] == key]) for key in OPTIONS["skill"]}}

    def append(self, request):
        require(isinstance(request, dict), "请提交单条记录。")
        action = request.get("action")
        require(action in ("register", "finish", "revise"), "未知操作。")
        require(request.get("mode") == self.mode, "当前页面与工作区模式不一致，请刷新。")
        expected = {"mode", "action", "data"}
        if action != "register":
            expected |= {"episode_id", "revision", "editor"}
        if action == "revise":
            expected.add("reason")
        require(set(request) == expected, "提交字段不匹配。")
        with self.connect(write=True) as db:
            now = datetime.now(TZ)
            saved = now.isoformat(timespec="seconds")
            if action == "register":
                data = checked(request["data"], SETUP)
                if any(not row["finished"] for row in current(self.history(db))):
                    raise Conflict("已有待补结果的试次，请先完成登记或标明未执行。")
                prefix = "SIM" if self.mode == "demo" else "SFT"
                episode = f"{prefix}_{now:%Y%m%d_%H%M%S}_{secrets.token_hex(3).upper()}"
                row = dict(data, episode_id=episode, mode=self.mode, checkpoint_step=135000,
                           registered=saved, finished=None, revision=1, editor=data["operator"], reason="")
            else:
                episode = request["episode_id"]
                require(isinstance(episode, str) and type(request["revision"]) is int, "试次编号或版本错误。")
                record = db.execute("SELECT payload FROM snapshots WHERE episode=? ORDER BY revision DESC LIMIT 1",
                                    (episode,)).fetchone()
                require(record is not None, "找不到该试次。")
                row = json.loads(record[0])
                if row["revision"] != request["revision"]:
                    raise Conflict("记录已有更新。请刷新后核对版本再修改。")
                require((action == "finish") == (row["finished"] is None), "试次状态已变更，请刷新。")
                fields = RESULT if action == "finish" else SETUP + RESULT
                fields_editor = ("editor",) if action == "finish" else ("editor", "reason")
                row.update(checked(request["data"], fields))
                row.setdefault("phone", "")
                check_details(row)
                row.update(checked({k: request[k] for k in fields_editor}, fields_editor))
                row.update(revision=row["revision"] + 1, finished=row["finished"] or saved)
            row.update(saved_at=saved, action=action)
            db.execute("INSERT INTO snapshots(episode,revision,payload) VALUES(?,?,?)",
                       (episode, row["revision"], json.dumps(row, ensure_ascii=False, allow_nan=False)))
            return row


def csv_export(rows):
    def cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([cell(row.get(key)) for key in COLUMNS])
    return output.getvalue().encode("utf-8-sig")
