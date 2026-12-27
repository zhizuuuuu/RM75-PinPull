"""Publish an offline interactive review to a new directory."""
import argparse
import csv
import json
from pathlib import Path
from .media import build, sessions, VIEWS
from .data import extract, audit


def publish(root, out, existing_media=False):
    if not existing_media:
        out.mkdir(parents=True, exist_ok=False)
        build(root, out)
    rows = []
    for folder in sessions(root):
        if not all((out/"media"/folder.name/(v+".webm")).is_file() for v in VIEWS):
            raise ValueError(f"No complete preview for {folder}")
        rows.append(extract(folder))
    by_run, points, summary = audit(rows)
    for name, table in (("sessions", by_run), ("observations", points)):
        with (out/(name+".csv")).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    with (out/"audit.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, allow_nan=False, indent=2)
    data = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(',',':')).replace('<', r'\u003c')
    html = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    with (out/"index.html").open("x", encoding="utf-8") as f:
        f.write(html.replace("/*DATA*/", data))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--existing-media", action="store_true",
                        help="Only when media.py has just generated the previews from this same source")
    args = parser.parse_args()
    publish(args.logs, args.out, args.existing_media)
