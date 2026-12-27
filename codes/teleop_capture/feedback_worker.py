"""Use a fresh Windows SDK process per recording. No robot I/O at import time."""
from __future__ import annotations

import multiprocessing as mp
import json
import os
import socket
from pathlib import Path


def _serve(pipe, config, folder, factory):
    # Never pass native callback objects out of the process owning the SDK.
    stream = None
    failed = []
    try:
        if factory is None:
            from telemetry import Telemetry
            factory = Telemetry
        stream = factory(config, folder)
        stream.connect()
        pipe.send(("ready", stream.summary(), None))
        while True:
            cmd = pipe.recv()
            if cmd == "close":
                break
            if isinstance(cmd, tuple) and len(cmd) == 3 and cmd[0] == "clear_4105":
                record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
                if (record["status"] != "preroll" or record["start_s"] is not None
                        or record["trial_id"] != folder.name or record["end_s"] is not None):
                    result = dict(ok=False, sent=False, message="仅限当前预录期间处理 4105")
                else:
                    result = stream.clear_4105(cmd[1], cmd[2])
                pipe.send(("clear_result", stream.summary(), result))
                continue
            if cmd != "latest":
                raise ValueError(f"Unknown request {cmd!r}")
            pipe.send(("sample", stream.summary(), stream.latest()))
    except (EOFError, BrokenPipeError):
        # If the parent vanished the cleanup below still runs.
        pass
    except BaseException as exc:
        failed.append(f"{type(exc).__name__}: {exc}")
    finally:
        stats = {}
        if stream is not None:
            try:
                stream.close()
            except BaseException as exc:
                failed.append(f"反馈收尾失败 {exc}")
            try:
                stats = stream.summary()
            except Exception as exc:
                failed.append(f"无法读取反馈摘要 {exc}")
        try:
            pipe.send(("closed", stats, " / ".join(failed)))
        except (EOFError, OSError):
            pass
        finally:
            pipe.close()


def verify_port_released(port):
    # This socket does not receive data, and is always released immediately.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as check:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            check.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        check.bind(("0.0.0.0", port))


class FeedbackWorker:
    """At most one pending request. The child writes the full-rate stream itself."""
    def __init__(self, config, folder: Path, *, factory=None):
        self.cfg = dict(config)
        self.folder = folder
        self.factory = factory
        self._child = self._channel = None
        self._stats = {}
        self._lifecycle = {"gui_pid": os.getpid(), "worker_pid": None, "joined": False,
                           "closed_ack": False, "port_released": None}
        self._closed = self._done = False

    def summary(self):
        return {**self._stats, "receiver": dict(self._lifecycle)}

    def _receive(self, expected):
        try:
            if not self._channel.poll(20):
                raise TimeoutError("采集接收进程未响应，需核对推送与文件")
            kind, self._stats, value = self._channel.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError("未收到反馈接收进程的回执，请检查推送状态和本次记录") from exc
        if kind == "closed":
            self._done = True
            self._lifecycle["closed_ack"] = True
            if value:
                if "10048" in value:
                    raise RuntimeError(f"UDP {self.cfg['push_port']} 被其他程序占用，本次未开始采集。请退出冲突的采集客户端。{value}")
                raise RuntimeError(value)
        if kind != expected:
            raise RuntimeError(f"反馈进程状态异常，收到 {kind}，预期 {expected}")
        return value

    def connect(self):
        if self._closed or self._child is not None:
            raise RuntimeError("单次录制进程不可复用")
        ctx = mp.get_context("spawn")
        self._channel, remote = ctx.Pipe()
        child = ctx.Process(name="RM75-feedback", target=_serve,
                            args=(remote, self.cfg, self.folder, self.factory))
        try:
            child.start()
            self._child = child
            self._lifecycle["worker_pid"] = child.pid
        finally:
            remote.close()
        self._receive("ready")
        self._lifecycle["ready"] = True

    def latest(self):
        if self._done or self._closed or self._child is None:
            return None
        self._channel.send("latest")
        return self._receive("sample")

    def clear_4105(self, token, deadline):
        if self._done or self._closed or not self._lifecycle.get("ready"):
            raise RuntimeError("反馈接收进程没有就绪")
        self._channel.send(("clear_4105", token, deadline))
        return self._receive("clear_result")

    def close(self):
        if self._closed:
            return
        self._closed = True
        child = self._child
        errors = []
        try:
            if child is not None and not self._done:
                try:
                    self._channel.send("close")
                    self._receive("closed")
                except Exception as exc:
                    errors.append(str(exc))
        finally:
            if self._channel is not None:
                self._channel.close()
            if child is not None:
                child.join(timeout=10)
                self._lifecycle["exit_code"] = child.exitcode
                if child.exitcode is None:
                    errors.append("接收进程尚未退出，请暂停采集并核对上报状态")
                else:
                    self._lifecycle["joined"] = True
                    if child.exitcode != 0:
                        errors.append(f"接收进程异常退出，代码 {child.exitcode}")
                    child.close()
                    if self._lifecycle.get("ready"):
                        try:
                            verify_port_released(int(self.cfg["push_port"]))
                            self._lifecycle["port_released"] = True
                        except OSError as exc:
                            self._lifecycle["port_released"] = False
                            errors.append(f"接收端口仍被占用 {exc}")
        if errors:
            raise RuntimeError(" / ".join(errors))
