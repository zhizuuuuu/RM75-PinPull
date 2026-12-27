"""Frame-accurate local phone pairing, backed by the original clip PTS."""
from __future__ import annotations
import csv
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import secrets
import subprocess
import threading
from urllib.parse import urlsplit, parse_qs

from .files import audit, digest, new_dir, read, require, write

ASSETS = Path(__file__).parent
TYPES = {"/": ("pair.html", "text/html"), "/pair.css": ("pair.css", "text/css"),
         "/pair.js": ("pair.js", "text/javascript")}


class Pairing:
    def __init__(self, trial, camera):
        self.trial = trial
        self.camera = camera
        cfg = read(trial.session/"config.json")
        require(cfg["capture"]["episode_id"] == trial.episode, "会话记录编号不符")
        self.synthetic = cfg.get("synthetic", False)
        self.phone = trial.phone()
        self.video = trial.video(camera)
        _, _, self.host = audit.read_camera(trial.session, camera, False)
        self.paths = (self.video, self.phone)
        self.pts = [audit.phone_pts(p) for p in self.paths]
        require(len(self.host) == len(self.pts[0]), "参考视频与时刻表帧数不同")
        self.hashes = self.sources()
        self.key = secrets.token_urlsafe(24)
        self.lock = threading.Lock()

    def sources(self):
        return {str(f.relative_to(self.trial.root)): digest(f) for f in (
            self.video, self.phone, self.video.with_name(self.camera+"_frames.csv"),
            self.trial.session/"config.json")}

    def info(self):
        return dict(key=self.key, episode=self.trial.episode, camera=self.camera,
                    synthetic=self.synthetic, times=[self.host, self.pts[1]])

    @lru_cache(maxsize=16)
    def frame(self, side, index):
        import av
        require(side in (0, 1) and 0 <= index < len(self.pts[side]), "帧号超出范围")
        target = self.pts[side][index]
        with av.open(str(self.paths[side]), mode="r") as video:
            stream = video.streams.video[0]
            # PTS from ffprobe is rounded to microseconds. Verify exact decoded time
            # even if the seek lands before the desired intra-coded frame.
            if index:
                video.seek(int(target / float(stream.time_base)), stream=stream, backward=True)
            for frame in video.decode(stream):
                if frame.pts is None:
                    continue
                actual = float(frame.pts * frame.time_base)
                if actual > target + 1e-6:
                    break
                if abs(actual - target) <= 1e-6:
                    im = frame.to_image()
                    rotation = frame.rotation
                    if rotation:
                        im = im.rotate(rotation, expand=True)
                    out = BytesIO()
                    im.save(out, "JPEG", quality=96, subsampling=0)
                    return out.getvalue()
        raise ValueError("无法按时间戳精确取帧，请核对原片")

    def save(self, pairs):
        require(isinstance(pairs, list) and 2 <= len(pairs) <= 100, "至少需要两组，建议三组或更多")
        prev = [-1, -1]
        rows = []
        for pair in pairs:
            require(isinstance(pair, list) and len(pair) == 2
                    and all(type(i) is int and prev[k] < i < len(self.pts[k]) for k, i in enumerate(pair)),
                    "两侧的帧号都要按时间递增")
            prev = pair
            rows.append([self.trial.episode, self.phone.stem, self.camera, pair[0], self.pts[1][pair[1]]])
        require(self.hashes == self.sources(), "录像或时刻表已变化，请重新开始核对")
        out = new_dir(self.trial.alignments)
        with (out/"markers.csv").open("x", encoding="utf-8-sig", newline="") as f:
            table = csv.writer(f)
            table.writerow(["episode_id","clip_id","camera","video_frame_index","phone_pts_s"])
            table.writerows(rows)
        fit = audit.align_phone(out/"markers.csv", self.trial.episode, {self.camera:self.host}, self.pts[1])
        write(out/"pairing.json", dict(synthetic=self.synthetic, episode=self.trial.episode,
              reviewer="self", pairs=pairs, sources=self.hashes,
              marker_hash=digest(out/"markers.csv"), fit=fit))
        return dict(saved=str(out.relative_to(self.trial.root)), residual=fit["interior_residual_s"],
                    elapsed_diff=fit["elapsed_difference_s"])


def handler(pairing):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, code, data, mime="application/json; charset=utf-8"):
            body = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def local(self):
            host = self.headers.get("Host")
            return (host in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
                    and self.headers.get("Origin") in (None, "http://"+host))

        def do_GET(self):
            if not self.local():
                return self.respond(403, {})
            loc = urlsplit(self.path)
            if loc.path in TYPES:
                name, mime = TYPES[loc.path]
                return self.respond(200, (ASSETS/name).read_bytes(), mime+"; charset=utf-8")
            if loc.path == "/info":
                return self.respond(200, pairing.info())
            if loc.path == "/frame":
                try:
                    data = parse_qs(loc.query)
                    require(data.get("key") == [pairing.key], "会话已更换")
                    with pairing.lock:
                        img = pairing.frame(int(data["side"][0]), int(data["index"][0]))
                    return self.respond(200, img, "image/jpeg")
                except (KeyError, ValueError, OSError) as exc:
                    return self.respond(400, {"error":str(exc)})
            self.respond(404, {})

        def do_POST(self):
            if not self.local() or self.path != "/save" or self.headers.get("X-Session") != pairing.key:
                return self.respond(403, {})
            try:
                length = int(self.headers["Content-Length"])
                require(0 < length < 8192, "请核对标记数量")
                pairs = json.loads(self.rfile.read(length))
                return self.respond(201, pairing.save(pairs))
            except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
                return self.respond(400, {"error":str(exc)})
    return Handler


def serve(trial, camera, port):
    print("正在读取两路视频的真实帧时刻。长视频需稍等。", flush=True)
    pair = Pairing(trial, camera)
    with ThreadingHTTPServer(("127.0.0.1", port), handler(pair)) as server:
        print(f"单人对时  http://127.0.0.1:{server.server_port}/   保存后按 Ctrl+C 结束", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
