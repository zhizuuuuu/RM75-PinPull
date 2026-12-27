"""No physical commands or persistent experiment files. HTTP uses in-memory streams."""
from concurrent.futures import ThreadPoolExecutor
import csv
from http.client import HTTPResponse
from types import SimpleNamespace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pinexp.field.__main__ import handler, main
from pinexp.field.store import Conflict, Ledger, csv_export


SETUP = dict(operator="测评员", site="S1", batch="B01", target="pull_out_lu", skill="pi05",
             initial="approach", criterion="模拟判据")
RESULT = dict(outcome="pass", assistance="no", elapsed_s=7.5, failure="none",
              phone="clip-01", log_ref="raw/demo", notes="")


def register(book, **kwargs):
    return book.append(dict(mode="demo", action="register", data={**SETUP, **kwargs}))


def finish(book, row, **kwargs):
    return book.append(dict(mode="demo", action="finish", episode_id=row["episode_id"],
                            revision=row["revision"], editor="测评员", data={**RESULT, **kwargs}))


def revise(book, row, reason="回看修订", **kwargs):
    return book.append(dict(mode="demo", action="revise", episode_id=row["episode_id"],
                            revision=row["revision"], editor="复核员", reason=reason,
                            data={**SETUP, **RESULT, **kwargs}))


class FieldTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.book = Ledger(self.folder, "demo")

    def test_one_pending_then_recover_after_restart(self):
        first = register(self.book)
        self.assertRegex(first["episode_id"], r"^SIM_[0-9A-Z_]{1,76}$")
        rebooted = Ledger(self.folder, "demo")
        self.assertEqual(rebooted.export()["summary"]["open"], 1)
        with self.assertRaises(Conflict):
            register(rebooted)
        finish(rebooted, first)
        self.assertEqual(self.book.export()["summary"]["unassisted_pass"], 1)
        self.assertNotEqual(register(self.book)["episode_id"], first["episode_id"])

    def test_wrist_finish_without_phone_and_legacy_revision(self):
        data = {k: v for k, v in RESULT.items() if k != "phone"}
        row = register(self.book)
        result = self.book.append(dict(mode="demo", action="finish", episode_id=row["episode_id"],
                                       revision=1, editor="本人", data=dict(data, review_source="self_wrist")))
        self.assertEqual(result["phone"], "")
        self.assertEqual(result["review_source"], "self_wrist")
        self.assertNotIn("independent", result)
        legacy = finish(self.book, register(self.book), review_source="self_phone")
        revision = self.book.append(dict(mode="demo", action="revise", episode_id=legacy["episode_id"],
                                         revision=2, editor="本人", reason="复查时间", data={**SETUP, **data}))
        self.assertEqual(revision["phone"], legacy["phone"])
        self.assertEqual(revision["review_source"], "self_phone")

    def test_racing_tabs_do_not_register_twice(self):
        def attempt(_):
            try:
                register(self.book)
                return True
            except Conflict:
                return False
        with ThreadPoolExecutor(max_workers=3) as pool:
            self.assertEqual(sum(pool.map(attempt, range(3))), 1)
        self.assertEqual(self.book.export()["summary"]["registered"], 1)

    def test_no_mixing(self):
        with self.assertRaises(ValueError):
            Ledger(self.folder, "bench")
        with self.assertRaises(ValueError):
            self.book.append(dict(action="register", mode="bench", data=SETUP))
        with patch("sys.stderr", new=io.StringIO()):
            for mode,bad in [("demo","work/bench"),("bench","work/sim")]:
                with self.assertRaises(SystemExit):
                    main(["--mode",mode,"--out",str(self.folder / bad)])
                self.assertFalse((self.folder / bad).exists())

    def test_stats_include_assisted_and_unknown_attempts_but_not_unused(self):
        for skill, args in [
                ("pi05", {}), ("advance", {"assistance":"yes"}),
                ("check", {"outcome":"unknown","assistance":"unknown"}),
                ("realign", {"outcome":"unused","notes":"演练取消"}),
                ("regrasp", {"outcome":"fail","failure":"slip"})]:
            finish(self.book, register(self.book,skill=skill), **args)
        report = self.book.export()
        self.assertEqual(report["summary"],dict(registered=5,attempts=4,assisted=1,unknown=1,open=0,
                            unused=1,unassisted_pass=1,failed=1,assistance_unknown=1))
        self.assertEqual(report["by_skill"]["realign"]["attempts"], 0)

    def test_history_and_stale_edits(self):
        first = register(self.book)
        row = finish(self.book, first)
        with self.assertRaises(Conflict):
            finish(self.book, first)
        with self.assertRaises(ValueError):
            revise(self.book, row, reason=" ")
        corrected = revise(self.book, row, assistance="yes", notes="有人工介入")
        with self.assertRaises(Conflict):
            revise(self.book, row)
        report = self.book.export()
        self.assertEqual(report["revisions"],[first,row,corrected])
        self.assertEqual(report["records"],[corrected])
        self.assertEqual(corrected["registered"],first["registered"])
        self.assertEqual(corrected["finished"],row["finished"])
        self.assertEqual(report["summary"]["unassisted_pass"],0)

    def test_reject_bad_fields_before_writing(self):
        for bad in (dict(skill="unknown"),dict(operator="  "),dict(criterion="x"*241),
                    dict(outcome="unknown"),dict(episode_id="forged")):
            with self.assertRaises(ValueError):
                register(self.book,**bad)
        row = register(self.book)
        for value in (float("inf"),float("nan"),True,-1,999999,""):
            with self.assertRaises(ValueError):
                finish(self.book,row,elapsed_s=value)
        with self.assertRaises(ValueError):
            finish(self.book,row,outcome="unused")
        with self.assertRaises(ValueError):
            finish(self.book,row,outcome="fail")
        self.assertEqual(len(self.book.export()["revisions"]),1)

    def test_csv_and_json_preserve_different_views(self):
        row = finish(self.book,register(self.book,operator="=1+2"),notes="x,y\na",elapsed_s=None)
        rows = list(csv.DictReader(io.StringIO(csv_export([row]).decode("utf-8-sig"))))
        self.assertEqual(rows[0]["operator"],"'=1+2")
        self.assertEqual(rows[0]["notes"],"x,y\na")
        self.assertEqual(rows[0]["elapsed_s"],"")
        self.assertEqual(row["operator"],"=1+2")

    def test_http_local_assets_exports_and_origin_check(self):
        class LocalRequest:
            def __init__(self, request):
                self.incoming = request
                self.response = bytearray()

            def makefile(self, *args):
                return io.BytesIO(self.incoming)

            def sendall(self, payload):
                self.response.extend(payload)

        def call(path, data=None, **headers):
            verb = "GET" if data is None else "POST"
            body = b"" if data is None else json.dumps(data).encode()
            fields = {"Host":"127.0.0.1:8791", "Content-Type":"application/json",
                      "Content-Length":str(len(body)), **headers}
            raw = [f"{verb} {path} HTTP/1.0", *[f"{k}: {v}" for k,v in fields.items()], "", ""]
            conn = LocalRequest("\r\n".join(raw).encode() + body)
            with patch("sys.stderr", new=io.StringIO()):
                handler(self.book)(conn, ("127.0.0.1", 9000), SimpleNamespace(server_port=8791))
            response = HTTPResponse(LocalRequest(conn.response))
            response.begin()
            return response.status, response.read()

        for path in ("/","/field.js","/field.css","/api/records","/records.csv","/records.json"):
            self.assertEqual(call(path)[0],200)
        self.assertEqual(call("/field.sqlite")[0],404)
        self.assertEqual(call("/api/records",Host="remote.invalid")[0],403)
        args=dict(mode="demo",action="register",data=SETUP)
        self.assertEqual(call("/api/records",args,Origin="https://remote.invalid")[0],403)
        self.assertEqual(call("/api/records",args)[0],201)
        self.assertEqual(call("/api/records",args)[0],409)
        self.assertEqual(json.loads(call("/records.json")[1])["summary"]["open"],1)
