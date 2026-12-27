"""Locations and identity checks shared by solo review and phone pairing."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sqlite3
from contextlib import closing

from ..field.store import SCHEMA

CODES = Path(__file__).resolve().parents[2]
DEFAULT = CODES / "work/bench/20261218-01-sft-check"
SPEC = importlib.util.spec_from_file_location("pilot_audit", CODES.parent / "pi05_deploy/scripts/audit_capture.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, indent=2, ensure_ascii=False)
        f.write("\n")


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as stream:
        for data in iter(lambda: stream.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def new_dir(parent):
    out = parent / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out.mkdir(exist_ok=False, parents=True)
    return out


def inside(root, path):
    require(path.resolve().is_relative_to(root.resolve()), "路径超出本批目录")
    return path


class Trial:
    def __init__(self, root, episode):
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", episode), "请核对试次编号")
        self.root = Path(root).resolve(strict=True)
        self.episode = episode
        folder = inside(self.root, self.root / "raw" / episode)
        require(folder.is_dir(), f"未找到 raw/{episode}，请核对编号和采集位置")
        sessions = [file for file in folder.iterdir() if file.is_dir()]
        require(len(sessions) == 1, f"raw/{episode} 里应恰有一个完整会话，实际 {len(sessions)} 个")
        self.session = inside(folder, sessions[0])
        self.witness = inside(self.root, self.root / "witness")
        self.alignments = inside(self.root, self.witness / "alignment" / episode)

    def phone(self):
        found = [p for p in self.witness.glob(self.episode + ".*")
                 if p.is_file() and p.suffix.lower() in (".mp4", ".mov", ".m4v")]
        require(len(found) == 1, f"请保留一份 witness/{self.episode}.mp4 或同名 MOV，找到 {len(found)} 份")
        return inside(self.witness, found[0])

    def video(self, camera):
        require(camera in audit.CAMERAS, "请选择日志中的参考相机")
        return inside(self.session, self.session / "video" / (camera + ".mp4"))

    def ledger(self, synthetic):
        path = inside(self.root, self.root / "field.sqlite")
        require(path.is_file(), "没有现场登记库，请核对批次")
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro", uri=True)) as db:
            db.execute("BEGIN")
            require(db.execute("SELECT schema,mode FROM meta").fetchall() ==
                    [(SCHEMA, "demo" if synthetic else "bench")], "台架与演练模式或库版本不匹配")
            saved = db.execute("SELECT revision,payload FROM snapshots WHERE episode=? "
                               "ORDER BY revision DESC LIMIT 1", (self.episode,)).fetchone()
            require(saved is not None, "未找到同编号的登记记录")
            row = json.loads(saved[1])
            require(row["episode_id"] == self.episode and row["revision"] == saved[0]
                    and row["mode"] == ("demo" if synthetic else "bench"), "记录身份或修订号不符")
            return row
