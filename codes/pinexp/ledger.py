"""Single-study transactional ledger. No actions, no labeling or inference here."""
import json
import secrets
import sqlite3
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .design import canonical, digest, require, schedule, validate


def register(path, config, model=None, *, previous=(), network=None):
    # Merge exclusion manifests before freezing, without modifying the supplied draft.
    config = deepcopy(config)
    prior = []
    episodes, batches = set(), set()
    for earlier in previous:
        with study(earlier) as source:
            require(source.config["synthetic"] is config["synthetic"], "Incompatible previous run")
            require(source.config["study_id"] != config["study_id"], "Study ID reused")
            prior.append(source.sha256)
            episodes.update(source.config["development_episodes"])
            episodes.update(rec["start"]["episode_id"] for rec in source.records())
            for k in ("development_batches", "batches", "replication_batches"):
                batches.update(source.config[k])
    if network is not None:
        config["versions"]["perception"] = network.model_id
        episodes.update(network.development_episodes)
        batches.update(network.development_batches)
    if model is not None:
        episodes.update(model["development_episodes"])
        batches.update(model["development_batches"])
    for k, exclusions in (("development_batches", batches), ("development_episodes", episodes)):
        config[k].extend(sorted(exclusions - set(config[k])))
    validate(config, model)
    root = Path(path)
    blocks = schedule(config)
    lock = dict(config=config, model=model, blocks=blocks, previous=prior)
    root.mkdir(parents=True, exist_ok=False)
    with connect(root, create=True) as db:
        db.executescript("""
            CREATE TABLE protocol (payload TEXT NOT NULL, checksum TEXT NOT NULL);
            CREATE TABLE trial (
                id TEXT PRIMARY KEY, episode TEXT UNIQUE NOT NULL, block TEXT NOT NULL,
                slot INTEGER NOT NULL, blind TEXT UNIQUE NOT NULL, UNIQUE(block,slot)
            );
            CREATE TABLE event (
                seq INTEGER PRIMARY KEY, id TEXT NOT NULL REFERENCES trial(id),
                kind TEXT NOT NULL, recorded_utc TEXT NOT NULL,
                payload TEXT NOT NULL, checksum TEXT NOT NULL, UNIQUE(id,kind)
            );
            CREATE TRIGGER frozen_update BEFORE UPDATE ON event
              BEGIN SELECT RAISE(ABORT,'Append only'); END;
            CREATE TRIGGER frozen_delete BEFORE DELETE ON event
              BEGIN SELECT RAISE(ABORT,'Append only'); END;
        """)
        db.execute("INSERT INTO protocol VALUES(?,?)", (canonical(lock), digest(lock)))
        (root / "lock.sha256").write_text(digest(lock) + "\n", encoding="ascii")
        (root / "design.json").write_text(canonical(config) + "\n", encoding="utf8")
    return {"study_id": config["study_id"], "synthetic": config["synthetic"],
            "blocks": len(blocks), "planned": sum(len(b["arms"]) for b in blocks),
            "protocol_sha256": digest(lock)}


@contextmanager
def connect(path, create=False, write=False):
    file = Path(path) / "trials.sqlite"
    mode = "rwc" if create else ("rw" if write else "ro")
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=" + mode, uri=True, timeout=15)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        with db:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
    finally:
        db.close()


@contextmanager
def study(path, *, write=False):
    with connect(path, write=write) as db:
        doc, checksum = db.execute("SELECT * FROM protocol").fetchone()
        locked = json.loads(doc)
        require(digest(locked) == checksum == (Path(path)/"lock.sha256").read_text().strip(),
                "Frozen study checksum mismatch")
        require((Path(path)/"design.json").read_text(encoding="utf8").strip() ==
                canonical(locked["config"]), "Edited design.json; restore registered design")
        yield Ledger(db, locked, checksum)


class Ledger:
    def __init__(self, db, locked, checksum):
        self.db = db
        self.config = locked["config"]
        self.model = locked["model"]
        self.blocks = locked["blocks"]
        self.sha256 = checksum

    def progress(self):
        counts = dict(self.db.execute("SELECT block, count(*) FROM trial GROUP BY block"))
        for b in self.blocks:
            used = counts.get(b["block"], 0)
            yield {k: v for k, v in b.items() if k != "arms"} | {
                "started": used, "planned": len(b["arms"])}

    def allocate(self, episode, fields, forecast_record):
        require(episode not in self.config["development_episodes"], "Development episode reused")
        require(not self.db.execute("SELECT id FROM trial WHERE episode=?", (episode,)).fetchone(),
                "Episode already registered")
        for b, public in zip(self.blocks, self.progress()):
            if public["started"] == public["planned"] or any(b[k] != v for k, v in fields.items()):
                continue
            slot = public["started"]
            trial_id, blind = secrets.token_hex(12), secrets.token_hex(12)
            self.db.execute("INSERT INTO trial VALUES(?,?,?,?,?)",
                            (trial_id, episode, b["block"], slot, blind))
            payload = dict(fields, episode_id=episode, trial_id=trial_id, blind_id=blind,
                           arm=b["arms"][slot], block=b["block"], slot=slot, **forecast_record)
            self.append(trial_id, "start", payload)
            return payload
        raise ValueError("No eligible slot in this batch/condition/forecast stratum. "
                         "Do not run an unregistered trial or change the forecast.")

    def append(self, trial_id, kind, payload):
        existing = self.db.execute("SELECT 1 FROM event WHERE id=? AND kind=?", (trial_id, kind))
        require(not existing.fetchone(), f"{kind} already recorded")
        stamp = datetime.now(timezone.utc).isoformat()
        token = digest([self.sha256, trial_id, kind, stamp, payload])
        self.db.execute("INSERT INTO event(id,kind,recorded_utc,payload,checksum) VALUES(?,?,?,?,?)",
                        (trial_id, kind, stamp, canonical(payload), token))

    def lookup(self, key, blind=False):
        field = "blind" if blind else "id"
        rec = self.db.execute(f"SELECT * FROM trial WHERE {field}=?", (key,)).fetchone()
        require(rec is not None, "Unknown trial or blind identifier")
        events = {}
        for e in self.db.execute("SELECT * FROM event WHERE id=? ORDER BY seq", (rec["id"],)):
            value = json.loads(e["payload"])
            require(digest([self.sha256, e["id"], e["kind"], e["recorded_utc"], value])
                    == e["checksum"], "Corrupt event")
            events[e["kind"]] = value
        s = events["start"]
        require([s[k] for k in ("trial_id", "episode_id", "block", "slot", "blind_id")] == list(rec),
                "Corrupt trial index")
        return events

    def history(self):
        for row in self.db.execute("SELECT * FROM event ORDER BY seq"):
            yield dict(row) | {"payload": json.loads(row["payload"])}

    def records(self):
        for row in self.db.execute("SELECT id FROM trial ORDER BY rowid"):
            yield self.lookup(row[0])
