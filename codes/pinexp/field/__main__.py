"""Serve the local field notebook. No file browser, control API or remote access."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import sys

from .store import Conflict, Ledger, MODES, csv_export

HERE = Path(__file__).resolve().parent
ASSETS = {"/": ("index.html", "text/html"), "/field.css": ("field.css", "text/css"),
          "/field.js": ("field.js", "text/javascript")}
DEFAULT = {"demo": "sim/20261215-03-field-demo", "bench": "bench/20261218-01-sft-check"}


def encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def handler(ledger):
    class FieldHandler(BaseHTTPRequestHandler):
        def reply(self, payload, mime="application/json", code=200, download=None):
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.send_header("Content-Length", str(len(payload)))
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="{download}"')
            self.end_headers()
            self.wfile.write(payload)

        def local(self):
            hosts = {f"{name}:{self.server.server_port}" for name in ("localhost", "127.0.0.1")}
            host = self.headers.get("Host")
            if host not in hosts or self.headers.get("Origin") not in (None, "http://" + host):
                self.reply(encode({"error": "仅接受本地同源访问。"}), code=403)
                return False
            return True

        def do_GET(self):
            if not self.local():
                return
            if self.path in ASSETS:
                file, mime = ASSETS[self.path]
                self.reply((HERE / file).read_bytes(), mime)
                return
            if self.path not in ("/api/records", "/records.csv", "/records.json"):
                self.reply(b"{}", code=404)
                return
            payload = ledger.export()
            if self.path == "/api/records":
                self.reply(encode(payload))
            elif self.path == "/records.csv":
                self.reply(csv_export(payload["records"]), "text/csv", download=f"field-{ledger.mode}.csv")
            else:
                self.reply(encode(payload), download=f"field-{ledger.mode}.json")

        def do_POST(self):
            if not self.local():
                return
            if self.path != "/api/records":
                self.reply(b"{}", code=404)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 1 <= size <= 32768 or self.headers.get_content_type() != "application/json":
                    raise ValueError("请发送不超过 32 KiB 的 JSON。")
                row = ledger.append(json.loads(self.rfile.read(size).decode("utf-8")))
            except Conflict as exc:
                self.reply(encode({"error": str(exc)}), code=409)
            except (ValueError, RecursionError, UnicodeError) as exc:
                self.reply(encode({"error": str(exc)}), code=400)
            except sqlite3.Error:
                self.reply(encode({"error": "未能写入试次库，请刷新核对并检查文件权限。"}), code=500)
            else:
                self.reply(encode(row), code=201)

    return FieldHandler


def main(argv=None):
    p = argparse.ArgumentParser(description="13.5 万步 SFT 五项技能摸底。仅保存人工记录，无机器人接口。")
    p.add_argument("--mode", choices=tuple(MODES), default="demo")
    p.add_argument("--out", type=Path, help="记录目录，演练与台架各自独立")
    p.add_argument("--port", type=int, default=8791)
    args = p.parse_args(argv)
    if not 1 <= args.port <= 65535:
        p.error("端口范围为 1 到 65535")
    root = Path.cwd() / "work"
    folder = (args.out or root / DEFAULT[args.mode]).resolve()
    if args.mode == "demo" and ("work", "bench") in zip(folder.parts, folder.parts[1:]):
        p.error("演练数据请存到 work/sim 或独立临时目录")
    if args.mode == "bench" and ("work", "sim") in zip(folder.parts, folder.parts[1:]):
        p.error("台架记录请保存到独立的真实实验目录")
    try:
        ledger = Ledger(folder, args.mode)
        with ThreadingHTTPServer(("127.0.0.1", args.port), handler(ledger)) as server:
            print(f"{MODES[args.mode]} | http://127.0.0.1:{args.port}/ | {ledger.path}", flush=True)
            server.serve_forever()
    except (ValueError, OSError, sqlite3.Error) as exc:
        p.error(str(exc))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
