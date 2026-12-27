"""Stand-alone demonstration logger. No inference, arm targets or gripper commands."""
from __future__ import annotations
import hashlib
import json
import os
import queue
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from overspeed import REQUEST_TTL

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parents[1] / "pi05_deploy"
WORK = HERE.parent / "work"
sys.path.insert(0, str(DEPLOY))
from shared import clock
from client.cameras import CameraRig

ROLES = ("hand", "left", "right")
PINS = ("左上", "左下", "右上", "右下")
ORIENTATIONS = ("待复看", "正上", "右上", "正右", "右下", "正下", "左下", "正左", "左上")
TYPES = ("空载开合核对", "遥操作抓拔")
OUTCOMES = ("待复看", "未闭合", "闭合后夹空", "夹住未脱离", "脱离且持有", "滑脱或掉落", "中止", "看不清")
CORRECTIONS = ("待复看", "无需纠偏", "主要平移", "主要转腕", "平移和转腕", "其他或看不清")


def now():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def save(path: Path, value):
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def settings():
    full = json.loads((DEPLOY / "configs/deployment.json").read_text(encoding="utf-8-sig"))
    cameras = full["cameras"]
    video = full["logging"]["video"]
    robot = {k: full["robot"][k] for k in
             ("ip", "port", "local_push_ip", "push_port", "force_coordinate", "feedback_hz")}
    if set(cameras) != {r+"_camera" for r in ROLES} or video.get("enabled") is not True:
        raise ValueError("须启用三路相机录像")
    for r in ROLES:
        c = cameras[r+"_camera"]
        if c["observation_key"] != "observation.images."+r+"_camera":
            raise ValueError("相机名称映射不符")
        if r != "hand" and not c.get("serial"):
            raise ValueError("未填写侧视相机序列号")
    if cameras["left_camera"]["serial"] == cameras["right_camera"]["serial"]:
        raise ValueError("两路侧视序列号冲突")
    return dict(robot=robot, cameras=cameras, video=video)


def raw_root():
    return WORK / "bench" / (datetime.now().strftime("%Y%m%d")+"-teleop") / "raw"


def live_errors(row, frames, moment, summary):
    errors = []
    if not row:
        invalid = summary.get("invalid_count", 0)
        detail = str(summary.get("last_error") or "")[:150]
        if invalid:
            errors.append((detail or "反馈状态无效") + f"。已收到反馈，累计 {invalid} 条无效")
        elif detail:
            errors.append(detail)
        else:
            errors.append("正在等待第一条设备反馈")
    else:
        if moment-row["time_s"] > 0.5:
            errors.append("反馈过期")
        if row["online_code"] != 0 or row["system"] != 0 or row["dof_error"] != 0:
            errors.append("夹爪离线或状态异常")
    for role in ROLES:
        item = frames.get("observation.images."+role+"_camera")
        if item is None or moment-item.captured_at_s > 0.8:
            errors.append(role+" 画面未刷新")
    return errors


class Session:
    def __init__(self, kind, pin, orientation, *, root=None, telemetry_cls=None, rig_cls=None,
                 check_fn=None):
        if kind not in TYPES or pin not in PINS or orientation not in ORIENTATIONS:
            raise ValueError("实验选项不符")
        self.cfg = settings()
        if telemetry_cls is None:
            from feedback_worker import FeedbackWorker
            telemetry_cls = FeedbackWorker
        if check_fn is None:
            from quality import analyze
            check_fn = analyze
        self.analyze = check_fn
        self.at = clock.monotonic()
        self.folder = (root or raw_root()) / (datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])
        self.folder.mkdir(parents=True, exist_ok=False)
        self.event_path = self.folder / "events.jsonl"
        self.data = dict(format="teleop_raw_v1", trial_id=self.folder.name, kind=kind, opened_at=now(),
                         source="independent_teleoperation", command_log=False,
                         source_evidence="operator-selected protocol, no master command stream",
                         autonomous=False, eligible_for_rl=False, outcome="待复看", correction="待复看",
                         target=pin if kind==TYPES[1] else None,
                         orientation=orientation if kind==TYPES[1] else None,
                         reset_batch=None, session_start_s=self.at, start_s=None, end_s=None,
                         timebase=clock.info(), state_layout="measured state56, continuous",
                         unit_convention="unchanged SDK native", indices_start_stop={
                             "joint_position":[0,7], "gripper_position":[7,13], "wrench":[13,19],
                             "joint_speed":[19,26], "zero_wrench":[26,32], "gripper_speed":[32,38],
                             "gripper_angle":[38,44], "gripper_current":[44,50], "gripper_force":[50,56]},
                         status="opening", errors=[], config=self.cfg,
                         source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [*HERE.glob("*.py"), DEPLOY/"client/cameras.py", DEPLOY/"client/video_recorder.py"]})
        self.stop = threading.Event()
        self.pending_start = threading.Event()
        self._clear_requests = queue.Queue(maxsize=1)
        self._clearing = threading.Event()
        self._unconfirmed = False
        self.folder_file = self.folder / "record.json"
        self.event("open")
        self.telemetry = telemetry_cls(self.cfg["robot"], self.folder)
        self.rig = (rig_cls or CameraRig)(self.cfg["cameras"], recording_config=self.cfg["video"],
                                        recording_dir=self.folder/"video", session_start_s=self.at)
        self.quality = {}
        self._stop_s = None

    def event(self, name, **kwargs):
        with self.event_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(name=name, time_s=clock.monotonic(), wall_time=now(), **kwargs),
                               ensure_ascii=False)+"\n")
        save(self.folder_file, self.data)

    def request_end(self):
        if not self.stop.is_set():
            self._stop_s = clock.monotonic()
            self.stop.set()

    def request_start(self):
        if (self.data["start_s"] is None and not self.stop.is_set()
                and not self._clearing.is_set() and not self._unconfirmed):
            self.pending_start.set()

    def request_clear(self, token):
        if (self.data["status"] != "preroll" or self.data["start_s"] is not None
                or self.stop.is_set() or self.pending_start.is_set() or self._clearing.is_set()
                or self._unconfirmed or type(token) is not int or token < 1):
            return False
        self._clearing.set()
        self._clear_requests.put_nowait((token, time.perf_counter() + REQUEST_TTL))
        return True

    def _process_clear(self, publish):
        # Only the acquisition thread owns the worker pipe. Never queue a retry.
        try:
            token, deadline = self._clear_requests.get_nowait()
        except queue.Empty:
            return
        result = dict(ok=False, sent=False, message="当前状态已变化，清错请求已取消")
        if (self.data["status"] == "preroll" and self.data["start_s"] is None
                and not self.pending_start.is_set() and not self.stop.is_set()):
            self.event("manual_clear_requested", stationary_from_seq=token, code=4105)
            if not self.stop.is_set() and time.perf_counter() < deadline:
                result = self.telemetry.clear_4105(token, deadline)
        self.data["manual_clear_4105"] = result
        self.event("manual_clear_result", **result)
        self._unconfirmed = result["sent"] and not result["ok"]
        self._clearing.clear()
        publish("clear_result", result)

    def run(self, publish):
        """The calling worker owns both devices. A preview is also kept on disk."""
        try:
            self.telemetry.connect()
            if self.stop.is_set():
                return
            self.rig.open()
            self.data["status"] = "preroll"
            self.event("preroll")
            while not self.stop.is_set():
                self._process_clear(publish)
                if self.stop.is_set():
                    break
                frames = self.rig.read_frames(timeout_s=4.0)
                row = self.telemetry.latest()
                summary = self.telemetry.summary()
                t = clock.monotonic()
                errors = live_errors(row, frames, t, summary)
                if self._unconfirmed:
                    errors.insert(0, "清错结果未确认，请结束预录并在示教器核对")
                elif self._clearing.is_set():
                    errors.insert(0, "正在复查 4105")
                if self.pending_start.is_set():
                    self.pending_start.clear()
                    if not errors and self.data["start_s"] is None and not self.stop.is_set():
                        # Include the last valid sample at the marker, so the first
                        # image never needs a future sample as its feedback.
                        self.data.update(status="recording", start_s=row["time_s"],
                                         invalid_at_start=summary.get("invalid_count",0),
                                         marker_s=t, started_at=now())
                        self.event("start", seq=row["seq"])
                publish("frame", (frames, row, t, errors, summary))
                self.stop.wait(0.083)
        except (Exception, KeyboardInterrupt) as exc:
            self.data["errors"].append(f"{type(exc).__name__}: {exc}")
        finally:
            self.data["end_s"] = self._stop_s if self._stop_s is not None else clock.monotonic()
            self.data["ended_at"] = now()
            self.data["status"] = "saving"
            publish("saving",None)
            for action in (self.telemetry.close, self.rig.close):
                try:
                    action()
                except Exception as exc:
                    self.data["errors"].append(f"关闭设备或写盘异常 {exc}")
            summary = self.telemetry.summary()
            self.data["feedback"] = summary
            self.event("stop")
            start, end = self.data["start_s"], self.data["end_s"]
            if start is not None:
                try:
                    self.quality = self.analyze(self.folder, start, end)
                    before = self.data.get("invalid_at_start", 0)
                    more = summary.get("invalid_count",0) - before
                    self.quality.update(invalid_at_start=before, invalid_after_start=more)
                    if more > 0:
                        self.quality["warnings"].append(f'标记开始后新增 {more} 条异常反馈，请核对记录')
                    if before:
                        self.quality["warnings"].append(f'预录历史异常 {before} 条')
                    if summary.get("last_error"):
                        self.quality["warnings"].append("最近一次异常记录为 " + str(summary["last_error"]))
                    if self.data["kind"] == TYPES[0]:
                        self.quality["warnings"] = [w for w in self.quality["warnings"]
                            if w != "七个关节位置读数均未变化"]
                    save(self.folder/"quality.json",self.quality)
                except Exception as exc:
                    self.data["errors"].append(f"核对失败 {exc}")
            self.data["status"] = ("incomplete" if self.data["errors"] else "preview_only" if start is None
                                   else "review_needed" if self.quality.get("warnings") else "saved")
            self.event("finalized")

    def review(self, result, correction, orientation, batch, notes):
        if not self.folder_file.is_file() or self.data["start_s"] is None:
            raise ValueError("尚无正式片段")
        save(self.folder/"review.json",dict(trial_id=self.folder.name, reviewed_at=now(),
             method="本人复看或现场回忆", independent=False, autonomous=False, outcome=result,
             correction=correction, orientation=orientation, reset_batch=batch.strip() or None, notes=notes.strip()))
