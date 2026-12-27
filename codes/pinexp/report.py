"""Blind material and auditable exports for complete and interrupted studies."""
import csv
import json
from collections import Counter
from pathlib import Path
from .design import canonical
from .trials import score
from .stats import analyze


def ballots(book):
    """Only anonymous requests. Supply separately redacted video offline."""
    requests = []
    for rec in book.records():
        if "witness" in rec or "finish" not in rec:
            continue
        s = rec["start"]
        requests.append({"blind_id": s["blind_id"], "target": s["target"],
                         "hold_s": book.config["hold_s"]})
    return sorted(requests, key=lambda x: x["blind_id"])


def _csv(path, rows):
    def safe(v):
        if isinstance(v, str) and v.lstrip().startswith(("=", "@", "+", "-")):
            return "'" + v
        return v
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: safe(v) for k, v in row.items()})


def summarize(book, *, draws=2000, out=None):
    records = list(book.records())
    rows = [score(book.config, r) for r in records]
    plan = list(book.progress())
    counts = Counter(row["status"] for row in rows)
    report = analyze(rows, seed=book.config["seed"], draws=draws)
    # Only compare a within-condition forecast to a matched A/C contrast.
    for panel in report["experiments"].get("E7", {}).get("forecast", {}).values():
        estimate = panel["contrasts"]["C-A"]["estimate"]
        predicted = panel["forecast"]["mean"]
        panel["observed_minus_predicted"] = (None if estimate is None or predicted is None
                                             else estimate - predicted)
    report.update(study_id=book.config["study_id"], protocol_sha256=book.sha256,
                  synthetic=book.config["synthetic"], planned=sum(b["planned"] for b in plan),
                  started=len(rows),
                  unknown=sum(r["unknown"] for r in rows), status=dict(counts),
                  unfilled_blocks=sum(b["started"] != b["planned"] for b in plan),
                  deviations=sum(bool(r["deviations"]) for r in rows))
    report["incomplete"] = bool(report["unfilled_blocks"] or counts["open"] or counts["unreviewed"])
    if out is not None:
        folder = Path(out)
        folder.mkdir(parents=True, exist_ok=False)
        (folder/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                      allow_nan=False)+"\n", encoding="utf8")
        (folder/"records.jsonl").write_text("".join(canonical(r)+"\n" for r in records),
                                            encoding="utf8")
        (folder/"history.jsonl").write_text("".join(canonical(r)+"\n" for r in book.history()),
                                            encoding="utf8")
        (folder/"design.json").write_text(canonical(book.config)+"\n", encoding="utf8")
        _csv(folder/"trials.csv", rows)
        _csv(folder/"blocks.csv", plan)
    return report
