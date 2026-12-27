"""One attended front-stage trial. No motion, model or hardware I/O on import.

Only the child owns the triple-mode SDK callback and UDP configuration. A
separate controller must not enable a second push. Call open/mark/close from
the session owner, which must retire motion before close. latest() never
waits for a child-process reply. Its original host time must be checked by the
caller on every use, including after waiting for an operator or model.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import threading

from pendant_capture import marked_session as marked
from jog_bin import JogBin
from pinexp.v3.field_input import WristTapMixin
from telemetry import _read

PROTOCOL = "rm75_front_assisted_v1"
VIEWS = ("hand", "left", "right")


class RetryFrame(Exception):
    """No current observation. Retry the read only, never an actuator call."""


class _Feedback(marked.MarkedFeedback):
    """Latch faults even when the controller misses a callback between polls."""

    def __init__(self, config, folder, gate):
        super().__init__(config, folder, gate)
        # motion_guard() and latest() take this same lock. Install before connect.
        self._lock = threading.RLock()
        self._fault = None
        self._force_seq = None
        self._grip_idle_since = self._last_grip = self._last_stamp = None
        self._pending = deque(maxlen=32)

    def _connect(self):
        try:
            super()._connect()
        except Exception as exc:
            # An enable request can have taken effect despite a missing ACK.
            # Never repeat the write or claim ownership from a readback alone.
            if self._active and not self._owned and self._robot is not None:
                try:
                    current = _read(self._robot.rm_get_realtime_push)
                except Exception:
                    current = None
                if current != self._prior:
                    raise RuntimeError(f"{exc}。上报状态与原配置不符或无法读回，请现场核对") from exc
            raise

    def _observe(self, item):
        super()._observe(item)
        if item.get("dof_state") == 3:
            self._force_seq = item["seq"]
        if self._fault is None:
            detail = item.get("diagnostic") or item.get("error")
            if not detail and item.get("arm_mode") not in (0, 1, 2, 5):
                detail = f"机械臂模式 {item.get('arm_mode')}"
            if detail:
                self._fault = f"实测反馈 #{item['seq']} {detail}"
        if not self._fault and not self._tracking_failed:
            now, x = item["time_s"], item["state"]
            if item["dof_state"] != 2 or x[32] != 0:
                self._grip_idle_since = None
            elif (self._grip_idle_since is None or x[7] != self._last_grip
                  or now - self._last_stamp > .1):
                self._grip_idle_since = item["seq"]
            self._last_stamp, self._last_grip = now, x[7]
            self._pending.append(dict(item, grip_idle_since=self._grip_idle_since))

    def _trip(self, reason):
        # The pendant guard predates MoveJ and joint passthrough. Neither
        # constitutes idle. Preserve all actual modes in the raw archive.
        if reason in ("arm_mode_2", "arm_mode_5"):
            self._reset_idle()
        else:
            super()._trip(reason)

    def latest(self):
        with self._lock:
            guard = self.motion_guard()
            guard["force_seq"] = self._force_seq
            if self._fault or guard["writer_failed"] or guard["tracking_failed"]:
                return dict(_rejected=True, guard=guard,
                            error=self._fault or self._io_error or "实测反馈监视失败")
            if self._latest is None:
                return None
            # Single IPC reader. Send all intervening callbacks, not 32 copies
            # per poll. No synthetic ticks if the producer missed a report.
            guard["recent"] = list(self._pending)
            self._pending.clear()
            return dict(self._latest, grip_idle_since=self._grip_idle_since, guard=guard)

    def summary(self):
        with self._lock:
            return dict(super().summary(), front_fault=self._fault)


class _CachedWorker(marked.FeedbackWorker):
    """Only this poller touches the pipe between connect and shutdown."""

    def __init__(self, config, folder, gate):
        super().__init__(config, folder, factory=partial(_Feedback, gate=gate))
        self._end = threading.Event()
        self._poller = None
        self._sample = self._failure = None

    def connect(self):
        super().connect()
        self._poller = threading.Thread(target=self._poll, name="front-feedback", daemon=True)
        self._poller.start()

    def _poll(self):
        recent = deque(maxlen=32)
        try:
            while not self._end.is_set():
                row = super().latest()
                if row is not None and not row.get("_rejected"):
                    guard = row["guard"]
                    recent.extend(guard["recent"])
                    if not recent or recent[-1]["seq"] != row["seq"]:
                        raise RuntimeError("反馈缓存与最新回调序号不符")
                    guard["recent"] = list(recent)
                self._sample = row
                self._end.wait(.002)
        except Exception as exc:
            self._failure = str(exc) or type(exc).__name__

    def latest(self):
        if self._end.is_set() or self._failure:
            raise RuntimeError(self._failure or "实测反馈已关闭")
        row = self._sample
        if row is None:
            raise RetryFrame("正在等待实测反馈")
        if row.get("_rejected"):
            raise RuntimeError(row["error"])
        return deepcopy(row)

    def close(self):
        self._end.set()
        if self._poller and self._poller.ident is not None:
            self._poller.join()
        super().close()
        if self._failure:
            raise RuntimeError(self._failure)


class _Rig(WristTapMixin, marked.MarkedRig):
    """Match the exact RGB and aligned depth objects accepted by the writer."""


def _decision_summary(path, trial_id):
    """Counts are journal evidence only. An attempted send is not an arrival."""
    predictions = calls = 0
    with path.open(encoding="utf-8") as f:
        header = json.loads(f.readline())
        if (header["event"] != "start" or header["trial_id"] != trial_id or
                header["synthetic"] is not False or type(header["motion_enabled"]) is not bool):
            raise ValueError("首行记录与试次不符")
        for line in f:
            item = json.loads(line)
            if item["event"] == "prediction":
                predictions += 1
            elif item["event"] == "dispatch":
                calls += sum(c["kind"] in ("movej", "canfd", "grip") for c in item["calls"])
    motion = header["motion_enabled"]
    if calls and not motion:
        raise ValueError("无动作预检中出现控制调用，请核对原始记录")
    return dict(decision_log=True, vla_reference=bool(predictions), prediction_count=predictions,
                command_log=bool(calls), attempted_calls=calls, motion_enabled=motion,
                kind="人工辅助首抓" if motion else "无动作预检")


class Recorder(marked.MarkedSession):
    def __init__(self):
        super().__init__("近区对准与首次闭爪", "左上", "正右")
        # Base construction is configuration-only. Keep its common marker,
        # storage layout, timebase, close/restore and post-recording audit.
        self.telemetry = _CachedWorker(self.cfg["robot"], self.folder, self.gate)
        self.rig = _Rig(self.cfg["cameras"], recording_config=self.cfg["video"],
                        recording_dir=self.folder / "video", session_start_s=self.at)
        self._camera_error = None
        self.data.update(protocol=PROTOCOL, source="assisted_front", control_source="operator_sft",
                         source_evidence="measured feedback, see separate decision journal",
                         kind="首抓采集 · 待核对", command_file="decisions.jsonl", decision_log=False,
                         command_log=False, autonomous=False, eligible_for_rl=False)

    def event(self, name, **kwargs):
        if name == "open":
            self.data["source_sha256"].update({
                p.relative_to(marked.CODES.parent).as_posix(): sha256(p.read_bytes()).hexdigest()
                for p in (*Path(__file__).parent.glob("*.py"), marked.CODES/"pinexp/v3/field_input.py")
                if not p.name.startswith("test_")})
        elif name == "stop":
            journal = self.folder / self.data["command_file"]
            if journal.is_file():
                try:
                    self.data.update(_decision_summary(journal, self.folder.name))
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    self.data.update(vla_reference=None, command_log=None, decision_log=True)
                    self.data["errors"].append(f"决策日志不完整 {exc}")
        elif name == "finalized":
            fault = self.data["feedback"].get("front_fault")
            if fault and self.quality:
                # The active controller already received a latched fault. Keep
                # the archived incident available for operator annotation.
                if self.data["status"] == "saved":
                    self.data["status"] = "review_needed"
                self.quality["warnings"].append(fault)
                marked.save(self.folder / "quality.json", self.quality)
        super().event(name, **kwargs)

    def open(self):
        if self.stop.is_set() or self.data["status"] != "opening":
            raise RuntimeError("同一采集实例不能重复打开")
        try:
            self.telemetry.connect()
            self.rig.open()
            self.data["status"] = "preview"
        except BaseException:
            self.close()
            raise

    def latest(self):
        if self.stop.is_set() or self.data["status"] == "opening":
            raise RuntimeError("未处于采集状态")
        if self._camera_error:
            raise RuntimeError(self._camera_error)
        row = self.telemetry.latest()
        start = self.data["start_s"]
        if start is not None:
            guard = row["guard"]
            guard["recent"] = [s for s in guard["recent"] if s["time_s"] >= start]
            if not guard["recent"]:
                raise RetryFrame("等待标记后首包反馈")
        for name, gate in self.rig.recorders.items():
            error = gate.stats().error
            if error or gate.closed:
                self._camera_error = f"{name} {error or '接收已停止'}"
                raise RuntimeError(self._camera_error)
        return row

    def capture(self):
        if self.data["status"] == "preparing" and not self.stop.is_set():
            raise RetryFrame("正在准备标记后录制")
        if self.stop.is_set() or self.data["status"] not in ("preview", "recording"):
            raise RuntimeError("当前未预览或录制")
        try:
            frames = self.rig.read_frames(timeout_s=.1)
        except TimeoutError as exc:
            raise RetryFrame(str(exc)) from exc
        row = self.latest()
        images = {k: frames[f"observation.images.{k}_camera"] for k in VIEWS}
        times = {k: frame.captured_at_s for k, frame in images.items()}
        depth, scale = frames["depth"]
        start = self.data["start_s"]
        stamp = None
        if start is not None:
            if min(row["time_s"], *times.values()) < start:
                raise RetryFrame("等待标记后的图像和反馈")
            try:
                _, stamp = self.rig.wrist_tap.match(images["hand"], depth, scale)
            except ValueError as exc:
                raise RetryFrame("等待已入队的同帧腕部彩色和深度") from exc
            if (stamp["color_domain"] != stamp["depth_domain"] or
                    not abs(stamp["color_ms"] - stamp["depth_ms"]) <= 12):
                raise RetryFrame("腕部彩色与深度时标未配齐")
            for k in ("left", "right"):
                if self.rig.recorders[k + "_camera"].last != times[k]:
                    raise RetryFrame("等待已入队的左右画面")
        return dict(**{k: v.rgb for k, v in images.items()}, depth=depth, scale=scale,
                    times=times, row=row, depth_stamp=stamp)

    def mark(self, reset_batch: str) -> float:
        if self.stop.is_set() or self.data["status"] != "preview":
            raise RuntimeError("只能从预览开始一次录制")
        if not isinstance(reset_batch, str) or not reset_batch.strip():
            raise ValueError("请指定复位批次")
        sample = self.capture()
        marked.check_sample(sample["row"], marked.clock.monotonic(), idle=True)
        if (not sample["depth"].any() or
                marked.clock.monotonic() - min(sample["times"].values()) > .8):
            raise RetryFrame("画面或腕部深度未就绪")
        self.data["reset_batch"] = reset_batch
        self.request_start()
        try:
            self._prepare(self.telemetry.summary())
            start = self.data["start_s"]
            while marked.clock.monotonic() < start + 5 and not self.stop.is_set():
                try:
                    self.capture()
                except RetryFrame:
                    pass
                else:
                    if (self.telemetry.summary().get("written_count", 0) and
                            all(g.stats().recorded_frames for g in self.rig.recorders.values())):
                        return start
                self.stop.wait(.01)
            raise RuntimeError("标记后未确认三路视频、腕部深度和反馈写入")
        except BaseException as exc:
            self.data["errors"].append(f"开始录制失败 {exc}")
            raise

    def close(self):
        if self.stop.is_set():
            return
        self.request_end()
        self._finish()
        if self.data["errors"]:
            raise RuntimeError(" / ".join(self.data["errors"]))


class _FrontBin(JogBin):
    """Never move a pendant, jog, simulated or still-active recording."""

    def details(self, folder, deleted=False):
        data = self._read(folder, deleted)
        end = data.get("end_s")
        feedback, cameras = data.get("feedback"), data.get("camera_capture")
        worker = feedback.get("receiver") if isinstance(feedback, dict) else None
        window = cameras.get("marked_window") if isinstance(cameras, dict) else None
        if (data.get("protocol") != PROTOCOL or data.get("source") != "assisted_front"
                or data.get("control_source") != "operator_sft" or data.get("synthetic") is not False
                or data.get("recording_policy") != "mark_only_v1"
                or data.get("capture_schema") != "rm75_teleop_rgbd_v1"
                or data.get("status") not in ("incomplete", "review_needed", "saved")
                or type(end) not in (int, float) or not math.isfinite(end) or end < 0
                or not isinstance(worker, dict) or worker.get("joined") is not True
                or not isinstance(window, dict) or window.get("closed") is not True):
            raise ValueError("仅可移动本窗口已完成收尾的首抓记录")
        return data


def _move(folder, deleted):
    folder = Path(folder).absolute()
    day = folder.parent.parent
    bench = marked.raw_root().parent.parent
    if (day.parent != bench or day.is_symlink() or day.resolve() != day
            or not re.fullmatch(r"[0-9]{8}-teleop", day.name)
            or not folder.name.startswith(day.name[:8] + "_")):
        raise ValueError("不是现场当日采集目录")
    storage = _FrontBin(day / "raw")
    return storage.restore(folder) if deleted else storage.discard(folder)


def discard(folder: Path) -> Path:
    return _move(folder, False)


def restore(deleted: Path) -> Path:
    return _move(deleted, True)
