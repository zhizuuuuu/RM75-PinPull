"""Read a single field ledger and export a local snapshot of the day's pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from html import escape
import json
from pathlib import Path
import sqlite3
from statistics import median

from .field.store import (DETAILS, MODES, OPTIONS, RESULT, SCHEMA, SETUP, TZ,
                          check_details, checked, csv_export, current, require, summarize)

DEFAULT = Path(__file__).resolve().parents[1] / "work/bench/20261218-01-sft-check"
CONDITIONS = ("target", "skill", "site", "initial", "criterion", "batch", "checkpoint_step")


def snapshot(root: Path) -> dict:
    """One read transaction. Do not instantiate Ledger, which would create missing tables."""
    path = root / "field.sqlite"
    require(path.is_file() and not path.is_symlink(), "没有找到本批 field.sqlite，请先核对登记目录。")
    history, versions = [], {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only = ON")
        db.execute("PRAGMA trusted_schema = OFF")
        db.execute("BEGIN")
        meta = db.execute("SELECT schema, mode FROM meta").fetchall()
        require(len(meta) == 1 and meta[0][0] == SCHEMA and meta[0][1] in MODES, "现场库格式或模式不符。")
        mode = meta[0][1]
        disallowed = "bench" if mode == "demo" else "sim"
        require(("work", disallowed) not in zip(root.parts, root.parts[1:]), "请分开保存台架与演练资料。")
        for episode, version, raw in db.execute("SELECT episode,revision,payload FROM snapshots ORDER BY seq"):
            row = json.loads(raw)
            require(isinstance(row, dict) and row.get("mode") == mode and row.get("episode_id") == episode
                    and row.get("revision") == version == versions.get(episode, 0) + 1,
                    "试次编号、模式或修订顺序不符。")
            action = "register" if version == 1 else "finish" if version == 2 else "revise"
            require(row.get("action") == action and (row.get("finished") is None) == (version == 1),
                    "试次状态与版本不符。")
            require(type(row.get("checkpoint_step")) is int, "缺少计划模型步数。")
            checked({k: row.get(k) for k in SETUP}, SETUP)
            if version > 1:
                checked({k: row[k] for k in RESULT + DETAILS if k in row}, RESULT)
                check_details(row)
            versions[episode] = version
            history.append(row)
    require(history, "本批还没有登记试次，未写汇总。")
    rows = current(history)
    return dict(schema=SCHEMA, mode=mode, mode_label=MODES[mode], options=OPTIONS,
                records=rows, revisions=history, summary=summarize(rows),
                by_skill={k: summarize(r for r in rows if r["skill"] == k) for k in OPTIONS["skill"]})


def h(value):
    return escape(str(value), quote=True)


def label(row, key):
    value = row.get(key)
    return h(OPTIONS[key].get(value, "未记录"))


def attempted(row):
    return row.get("outcome") not in (None, "unused")


def missing(row):
    if not row.get("finished"):
        return ["待补结果"]
    if not attempted(row):
        return []
    gaps = []
    for key, title in (("log_ref", "日志目录"), ("review_source", "核验依据"), ("time_origin", "计时起点"),
                       ("elapsed_s", "实测耗时"), ("dropped", "掉落观察")):
        if row.get(key) in (None, ""):
            gaps.append(title)
    if row.get("review_source") == "self_phone" and not row.get("phone"):
        gaps.append("手机片段")
    if row["assistance"] == "yes" and row.get("assistance_s") is None:
        gaps.append("介入时刻")
    if row.get("detached") == "yes" and row.get("hold_s") is None:
        gaps.append("持有时长")
    return gaps


def brief(rows):
    totals = summarize(rows)
    drops = sum(r.get("dropped") == "yes" for r in rows if attempted(r))
    values = [("登记", totals["registered"]), ("已执行", totals["attempts"]), ("待补", totals["open"]),
              ("未执行", totals["unused"]), ("结果未知", totals["unknown"]), ("有介入", totals["assisted"]),
              ("介入未知", totals["assistance_unknown"]), ("掉落", drops)]
    return "".join(f"<div><span>{name}</span><b>{n}</b></div>" for name, n in values)


def advice(rows):
    attempts = [r for r in rows if attempted(r)]
    problems = {r["failure"] for r in attempts}
    steps = []
    if any(not r.get("finished") for r in rows):
        steps.append("先补待处理的编号。确实没有启动的标为未执行，并写清原因。")
    if not attempts:
        steps.append("尚无已执行的试次。先核对腕部与左右相机试录、记录和模型验收条件。")
    if any(missing(r) for r in attempts) or any(r["outcome"] == "unknown" for r in attempts):
        steps.append("按编号回查表中的缺项和未知结果。无法核实的继续保留未知，不补猜测值。")
    if problems & {"drop", "wrong", "stop", "equipment"} or any(
            r.get("dropped") == "yes" or r["assistance"] != "no" for r in attempts):
        steps.append("优先复核错目标、掉落、中止、设备异常或介入记录，区分自主完成和人工协助。")
    if problems & {"reach", "misaligned"}:
        steps.append("对照静态起点和录像，区分未到达与到达后未对准。")
    if problems & {"empty", "slip"}:
        steps.append("逐条分清初次空抓与夹住后滑脱，再看是否有条件单独验证重抓。")
    if problems & {"stall", "timeout"}:
        steps.append("对齐接触、脱离、力反馈和实际用时，检查时间花在接触前还是接触后。")
    if attempts:
        steps.append("同一条件下每次复位单独登记。先核实技能能否调用，再设计后续对照，保留全部已启动试次。")
    return "".join(f"<li>{h(step)}</li>" for step in steps)


def timing(attempts):
    origins = defaultdict(list)
    for row in attempts:
        origins[row.get("time_origin") or ""].append(row)
    parts = []
    for name, rows in origins.items():
        measured = [r["elapsed_s"] for r in rows if r.get("elapsed_s") is not None]
        if not name:
            parts.append(f"未写计时起点的 {len(rows)} 次单列，耗时见明细。")
        elif not measured:
            parts.append(f"从 {h(name)} 起算的 {len(rows)} 次均缺实测耗时。")
        else:
            parts.append(f"从 {h(name)} 起算，{len(measured)} / {len(rows)} 次有耗时。"
                         f"最短 {min(measured):g} 秒，中位 {median(measured):g} 秒，最长 {max(measured):g} 秒。")
    return "".join(f"<p>{part}</p>" for part in parts)


def detail(row):
    gaps = missing(row)
    issue = "、".join(gaps) if gaps else "—"
    if not attempted(row):
        result = "未执行" if row.get("finished") else "待补结果"
        cells = [result, "—", "—", "—", "—", "—", "—", "—", issue]
    else:
        cells = [label(row, k) for k in ("outcome", "failure", "assistance", "dropped")]
        cells.extend(h(row[k]) if row.get(k) is not None else "—" for k in ("elapsed_s", "contact_s", "hold_s"))
        cells.extend((label(row, "review_source"), issue))
    return (f"<tr><th scope='row'>{h(row['episode_id'])} · v{row['revision']}</th>"
            + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")


def group(rows, number):
    row = rows[0]
    attempts = [r for r in rows if attempted(r)]
    stats = summarize(rows)
    issues = Counter(r["failure"] for r in attempts if r["failure"] not in ("none", "unknown"))
    kinds = "、".join(f"{h(OPTIONS['failure'][k])} {n} 次" for k, n in issues.most_common())
    unclear = sum(r["failure"] == "unknown" for r in attempts)
    issue_line = f"首个问题　{kinds or '没有已明确的问题记录'}。另有 {unclear} 次问题不明。" if attempts else ""
    no_drop_info = sum(r.get("dropped") in (None, "", "unknown") for r in attempts)
    return f"""<article>
<h2>{number:02d}　{label(row,'target')} · {label(row,'skill')} · {h(row['site'])}</h2>
<p>复位批次 {h(row['batch'])}　起始状态 {label(row,'initial')}　计划步数 {row['checkpoint_step']}</p>
<p>技能判据　{h(row['criterion'])}</p>
<div class="mini">{brief(rows)}</div>
<p>单项无介入达标 {stats['unassisted_pass']} 次，未达标 {stats['failed']} 次。掉落观察未知或缺记 {no_drop_info} 次。</p>
<p>{issue_line}</p>
{timing(attempts)}
<p class="note">以下时长与时刻均以秒计。横向滚动可查看全部明细。</p>
<div class="scroll" tabindex="0"><table><thead><tr><th>试次及版本</th><th>技能结果</th><th>首个问题</th>
<th>介入</th><th>掉落</th><th>整次耗时</th><th>首次接触</th><th>持续持有</th><th>主要核验依据</th><th>待核对的空项</th></tr></thead>
<tbody>{''.join(detail(r) for r in rows)}</tbody></table></div></article>"""


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#edf3f6;color:#19394b;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(1160px,95%);margin:22px auto;overflow-wrap:anywhere}
header,section,article{padding:clamp(16px,2.8vw,30px);background:white;border:1px solid #d5e3ea;border-radius:16px;margin-bottom:16px}
header{background:#11374a;color:white}header b{color:#9ae5d5}nav{display:flex;gap:10px;flex-wrap:wrap;margin-top:14px}
a{color:inherit;border:1px solid #8ab5bc;border-radius:8px;padding:6px 12px;text-decoration:none}
a:hover,a:focus-visible{background:#255569}h1,h2,p,ol{margin:0 0 8px}h1{font-size:clamp(22px,3vw,35px)}
h2{font-size:21px;color:#075f59}ol{padding-left:22px}li+li{margin-top:6px}
.totals,.mini{display:grid;grid-template-columns:repeat(8,1fr);gap:8px;margin:14px 0}
.totals div,.mini div{border-radius:8px;padding:10px 12px;background:#edf7f5;color:#154946;font-size:14px}
.totals b{display:block;color:#075b53;font-size:24px}.mini b{margin-left:7px}.note{font-size:14px;color:#50677c}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
th,td{text-align:left;padding:9px;border-bottom:1px solid #d5e3ea}thead{background:#edf3f6}
td:last-child{white-space:normal;min-width:160px}
@media(max-width:1000px){.totals,.mini{grid-template-columns:repeat(4,1fr)}}
@media(max-width:540px){.totals,.mini{grid-template-columns:repeat(2,1fr)}.totals b{display:inline;margin-left:10px}}
"""


def render(report, stamp):
    groups = defaultdict(list)
    rows = report["records"]
    for row in rows:
        groups[tuple(row[key] for key in CONDITIONS)].append(row)
    title = "模拟演练 · 仅供流程核对" if report["mode"] == "demo" else "台架摸底 · 单人记录"
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
<title>{title} · 收工汇总</title><style>{STYLE}</style></head><body><main>
<header><b>{title}</b><h1>抓拔摸底 · 收工汇总</h1>
<p>本目录累计 · 北京时间 {stamp:%Y-%m-%d %H:%M:%S} 导出 · {len(groups)} 组条件 · {len(report['revisions'])} 条历史记录</p>
<p>本页只汇总现场登记，实际模型版本需另行核对。本人复看录像属于自评。此表不计算正式成功率，也不会启动训练。</p>
<nav><a href="records.csv" target="_blank" rel="noopener" download>最新 CSV</a><a href="revisions.csv" target="_blank" rel="noopener" download>全部版本 CSV</a>
<a href="records.json" target="_blank" rel="noopener">完整 JSON</a></nav></header>
<section><h2>先看本批</h2><div class="totals">{brief(rows)}</div>
<p class="note">按每个编号的最新版本计数。已执行包括中止、介入和结果未知，不含待补与未执行。介入、未知和掉落可重叠。掉落仅统计明确记录为“是”的试次。</p>
<h2>收工前可做的事</h2><p>先看腕部录像确认完全脱离和连续持有，再用左右相机辅助核对。看不清的环节保留未知。</p><ol>{advice(rows)}</ol>
<p class="note">明细只提示字段空缺，未核对证据质量。各组按目标、技能、起点、初始状态、判据、复位批次与计划步数分开。同一组按计时起点分别汇总已记录的耗时，包含未达标和介入试次。</p></section>
{''.join(group(items, i) for i, items in enumerate(groups.values(), 1))}
</main></body></html>"""


def export(root=DEFAULT, out=None):
    root = Path(root).resolve(strict=True)
    report = snapshot(root)
    stamp = datetime.now(TZ)
    results = root / "results"
    require(not results.is_symlink(), "results 请使用本批内的普通目录。")
    folder = results / stamp.strftime("summary-%Y%m%d-%H%M%S-%f") if out is None else Path(out).absolute()
    require(folder.parent.resolve() == results and folder.name not in ("", ".", "..") and not folder.is_symlink(),
            "汇总请保存到本批 results 下的新子目录。")
    folder = results / folder.name
    files = {"records.json": (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode(),
             "records.csv": csv_export(report["records"]),
             "revisions.csv": csv_export(report["revisions"]),
             "summary.html": render(report, stamp).encode()}
    folder.mkdir(parents=True, exist_ok=False)
    for name, content in files.items():
        with (folder / name).open("xb") as stream:
            stream.write(content)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description="只读汇总现场登记，按批次保存 HTML、CSV 与完整 JSON。")
    parser.add_argument("--root", type=Path, default=DEFAULT, help="含 field.sqlite 的实验目录")
    parser.add_argument("--out", type=Path, help="指定本批 results 下尚不存在的子目录")
    args = parser.parse_args(argv)
    try:
        folder = export(args.root, args.out)
    except (OSError, ValueError, sqlite3.Error, TypeError) as exc:
        parser.error(f"未完成汇总，请核对路径、库和可用空间。{exc}")
    print(folder)
    print(folder / "summary.html")


if __name__ == "__main__":
    main()
