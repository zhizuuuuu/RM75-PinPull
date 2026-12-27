"""One marker, one local trial. An observer-only worker records teach-pendant demonstrations."""
from __future__ import annotations

from datetime import datetime
from functools import partial
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import uuid

HERE = Path(__file__).resolve().parent
CODES = HERE.parent
sys.path[:0] = [str(HERE), str(CODES/"jog_capture_v2"), str(CODES/"rgbd_capture"), str(CODES)]
from capture import Capture, configure, check, PURPOSES
from session import (raw_root, settings, save, clock, now, live_errors,
                     DEPLOY, HERE as TELEOP, PINS, ORIENTATIONS, TYPES)
from preflight import check_sample
from feedback_worker import FeedbackWorker
from marked_rig import MarkedRig
from marked_feedback import MarkedFeedback


CONTENTS = (*PURPOSES, "对准、夹持与拔出", "空载核对")


class MarkedSession(Capture):
    def __init__(self, purpose, pin, orientation, *, root=None,
                 rig_cls=MarkedRig, source=MarkedFeedback):
        if purpose not in CONTENTS or pin not in PINS or orientation not in ORIENTATIONS:
            raise ValueError("采集选项无效")
        self.simulated = rig_cls is not MarkedRig or source is not MarkedFeedback
        if self.simulated != (root is not None):
            raise ValueError("真机使用当日目录，模拟须指定独立目录")
        if self.simulated and any(s.casefold()=="bench" for s in Path(root).resolve().parts):
            raise ValueError("禁止向真机目录写入模拟记录")
        self.purpose = purpose
        self.cfg = configure(settings())
        self.at = clock.monotonic()
        self.folder = (Path(root) if self.simulated else raw_root()) / (
            datetime.now().strftime("%Y%m%d_%H%M%S_")+uuid.uuid4().hex[:8])
        self.folder_file = self.folder/"record.json"
        self.event_path = self.folder/"events.jsonl"
        self.data = dict(format="teleop_raw_v1",trial_id=self.folder.name,
            kind=TYPES[1], opened_at=now(),
            source="independent_teleoperation",
            source_evidence="operator-selected teach pendant, measured feedback only",
            command_log=False, control_source="teach_pendant",
            recording_policy="mark_only_v1", autonomous=False,eligible_for_rl=False,
            outcome="待复看",correction="待复看",target=pin,orientation=orientation,
            reset_batch=None, session_start_s=None,start_s=None,end_s=None,
            timebase=clock.info(),state_layout="measured state56, continuous",
            unit_convention="unchanged SDK native",indices_start_stop={
                "joint_position":[0,7],"gripper_position":[7,13],"wrench":[13,19],
                "joint_speed":[19,26],"zero_wrench":[26,32],"gripper_speed":[32,38],
                "gripper_angle":[38,44],"gripper_current":[44,50],"gripper_force":[50,56]},
            status="opening",errors=[],config=self.cfg,source_sha256={})
        ctx=mp.get_context("spawn")
        self.gate=SimpleNamespace(start=ctx.RawValue("d",0.),end=ctx.RawValue("d",0.))
        factory=partial(source,gate=self.gate)
        self.telemetry=FeedbackWorker(self.cfg["robot"],self.folder,factory=factory)
        self.rig=rig_cls(self.cfg["cameras"],recording_config=self.cfg["video"],
                         recording_dir=self.folder/"video",session_start_s=self.at)
        self.stop,self.pending_start=threading.Event(),threading.Event()
        self._boundary=threading.Lock()
        self._stop_s=self._click_s=None
        self.created=False
        self.quality={}

    def request_start(self):
        with self._boundary:
            if self.stop.is_set() or self.pending_start.is_set() or self.data["status"]!="preview":
                return
            self._click_s=clock.monotonic()
            self.pending_start.set()

    def request_end(self):
        with self._boundary:
            if not self.stop.is_set():
                self._stop_s=clock.monotonic()
                self.gate.end.value=self._stop_s
                self.stop.set()
                self.rig.end(self._stop_s)

    def _prepare(self, summary):
        self.data["status"]="preparing"
        self.folder.mkdir(parents=True,exist_ok=False)
        self.created=True
        paths=[DEPLOY/"client/cameras.py",DEPLOY/"client/video_recorder.py"]
        paths += [CODES/"jog_capture_v2"/f for f in ("guarded.py","preflight.py","jog_bin.py")]
        for base in (HERE,TELEOP):
            paths.extend(p for p in base.glob("*.py") if not p.name.startswith("test_"))
        self.data["source_sha256"]={
            p.relative_to(CODES.parent).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}
        self.data.update(mark_requested_s=self._click_s,invalid_at_start=summary.get("invalid_count",0))
        self.event("open")
        self.rig.prepare()
        # Never import a last preview packet, even to pair the first video frame.
        # Recheck immediately before publishing the shared lower bound.
        sample=self.telemetry.latest()
        check_sample(sample, clock.monotonic(), idle=False)
        with self._boundary:
            if self.stop.is_set():
                raise RuntimeError("开始准备期间已结束，未录制动作")
            stamp=clock.monotonic()
            self.gate.start.value=stamp
            self.rig.begin(stamp)
            self.data.update(start_s=stamp,session_start_s=stamp,marker_s=stamp,
                             status="recording",started_at=now())
        self.event("start")
        self.pending_start.clear()

    def _finish(self):
        data=self.data
        data.update(end_s=self._stop_s,ended_at=now(),status="saving")
        for close in (self.telemetry.close,self.rig.close):
            try:
                close()
            except Exception as exc:
                data["errors"].append(f"关闭设备或写盘异常 {exc}")
        fb=data["feedback"]=self.telemetry.summary()
        if not self.created:
            # No mkdir, metadata, telemetry, journal or media for preview-only.
            rx=fb.get("receiver",{})
            if rx.get("ready") and (not (fb.get("push_restore") or {}).get("verified") or not rx.get("port_released")):
                data["errors"].append("未确认上报恢复或接收端口释放，请现场核对")
            data["status"]="incomplete" if data["errors"] else "not_recorded"
            return
        self.event("stop")
        if data["start_s"] is not None:
            try:
                self.quality=check(self.folder,data["start_s"],self._stop_s)
                report=self.quality
                report["invalid_at_start"]=data.get("invalid_at_start",0)
                report["invalid_after_start"]=fb["marked_invalid_count"]
                report["warnings"]=[s.replace("，包含预录","") for s in report["warnings"]]
                if fb["marked_invalid_count"]:
                    report["warnings"].append(f"录制中异常反馈 {fb['marked_invalid_count']} 条")
                if (fb["written_count"]!=fb["marked_valid_count"] or
                        fb["written_invalid_count"]!=fb["marked_invalid_count"] or
                        report["feedback_count"]!=fb["written_count"]):
                    data["errors"].append("实测反馈与落盘数量不一致")
                save(self.folder/"quality.json",report)
            except Exception as exc:
                data["errors"].append(f"核对失败 {exc}")
        data["status"]=("incomplete" if data["errors"] or data["start_s"] is None else
                        "review_needed" if self.quality.get("warnings") else "saved")
        self.event("finalized")

    def run(self,publish):
        try:
            self.telemetry.connect()
            if self.stop.is_set():
                return
            self.rig.open()
            self.data["status"]="preview"
            while not self.stop.is_set():
                frames=self.rig.read_frames(timeout_s=4.)
                row=self.telemetry.latest()
                summary=self.telemetry.summary()
                t=clock.monotonic()
                issues=live_errors(row,frames,t,summary)
                if self.pending_start.is_set() and not self.stop.is_set():
                    try:
                        check_sample(row,t,idle=False)
                        if issues or not frames["depth"][0].any():
                            raise ValueError("画面或反馈未就绪")
                    except ValueError as exc:
                        self.pending_start.clear()
                        issues.append("未开始录制。"+str(exc))
                    else:
                        self._prepare(summary)
                        continue
                publish("frame",(frames,row,t,issues,summary))
                self.stop.wait(.07)
        except (Exception,KeyboardInterrupt) as exc:
            self.data["errors"].append(f"{type(exc).__name__}: {exc}")
        finally:
            self.request_end()
            publish("saving",None)
            self._finish()

