"""Standalone v3 teleoperation recorder. Import and construction never start devices."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from dataclasses import asdict

HERE = Path(__file__).resolve().parent
CODES = HERE.parent
sys.path[:0] = [str(HERE), str(CODES / "teleop_capture"), str(CODES)]
from session import Session, TYPES, PINS, ORIENTATIONS, raw_root, settings, DEPLOY
from quality import analyze
from shared import clock
from client.cameras import (CameraRig, LatestFrameCapture, _OpenCVCamera,
                            enumerate_cameras, resolve_serial)
from client.video_recorder import AsyncVideoRecorder
from depth_store import WristRecorder
from wrist import WristCapture
from sync_audit import audit

SERIAL_FILE = DEPLOY / "configs" / "wrist_serial.local.txt"
SERIAL = SERIAL_FILE.read_text(encoding="utf-8-sig").strip() if SERIAL_FILE.is_file() else ""
PURPOSES = ("近区对准与首次闭爪", "近区观察", "接触后调整")
DEPTH = dict(width=640, height=360, fps=30, format="Z16", align="rs.align(color)")


def configure(cfg):
    if not (SERIAL.isascii() and SERIAL.isdigit() and len(SERIAL) == 12):
        raise ValueError("请在本机配置已核验的 D435 序列号，见 pi05_deploy/configs/wrist_serial.local.txt")
    cams = cfg["cameras"]
    wrist = cams["hand_camera"]
    if wrist["serial"] not in (None, "", SERIAL) or wrist["type"] != "realsense":
        raise ValueError("腕部相机配置与 12 月 25 日核对的 D435 不一致")
    if (wrist["width"], wrist["height"], wrist["fps"]) != (1280, 720, 30):
        raise ValueError("请复核腕部彩色分辨率与帧率")
    wrist.update(serial=SERIAL, depth=dict(DEPTH))
    for name in ("left_camera", "right_camera"):
        c = cams[name]
        if c["type"] != "opencv" or "index" in c or c["backend"] != "dshow":
            raise ValueError("两台侧视须按原序列号使用 DirectShow")
    return cfg


def check(folder, start, end):
    result = analyze(folder, start, end)
    result["rgbd"] = audit(folder, start, end)
    result["warnings"].extend(result["rgbd"]["warnings"])
    return result


class SideReader:
    """A single missing DirectShow frame need not end the other streams."""
    def __init__(self, cfg):
        self.misses = []
        self.camera = _OpenCVCamera(dict(cfg, warmup_frames=0))
        try:
            for _ in range(int(cfg.get("warmup_frames", 0))):
                self.read_rgb()
        except BaseException:
            self.camera.close()
            raise

    def read_rgb(self):
        import time
        since = clock.monotonic()
        while True:
            try:
                return self.camera.read_rgb()
            except RuntimeError as error:
                if str(error) != "UVC camera returned no frame":
                    raise
                now = clock.monotonic()
                self.misses.append(now)
                if now - since > 0.5:
                    raise
                time.sleep(.005)

    def close(self):
        self.camera.close()


class RGBDRig(CameraRig):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.recorders = {}
        self.sides = {}
        self.wrist = None

    def _resolve(self):
        devices = enumerate_cameras()
        ids = [resolve_serial(self.config[name]["serial"], devices=devices)
               for name in ("left_camera", "right_camera")]
        if ids[0]["device_path"].casefold() == ids[1]["device_path"].casefold():
            raise ValueError("不能将同一台相机重复用作左右视图")

    def _open_side(self, name, cfg):
        return SideReader(cfg)

    def _open_wrist(self, cfg, recorder):
        return WristCapture(cfg, recorder)

    def open(self):
        if self._cameras or self.recorders or not self.recording_dir:
            raise RuntimeError("每次采集须使用独立目录与设备实例")
        self._resolve()
        params = dict(codec=self.recording_config["codec"],
                      queue_size=self.recording_config["queue_size"])
        try:
            for name in ("hand_camera", "left_camera", "right_camera"):
                cfg = self.config[name]
                if name == "hand_camera":
                    writer = WristRecorder(self.recording_dir, self.session_start_s,
                                           fps=cfg["fps"], **params)
                    self.recorders[name] = writer
                    device = self.wrist = self._open_wrist(cfg, writer)
                else:
                    source = self.sides[name] = self._open_side(name, cfg)
                    try:
                        writer = AsyncVideoRecorder(
                            camera_name=name, output_path=self.recording_dir / (name+".mp4"),
                            fps=cfg["fps"], session_start_monotonic_s=self.session_start_s, **params)
                        self.recorders[name] = writer
                        device = LatestFrameCapture(source, name, recorder=writer)
                    except BaseException:
                        source.close()
                        raise
                self._cameras[cfg["observation_key"]] = device
        except BaseException:
            # Do not close a writer concurrently with a camera that owns it.
            for name, writer in self.recorders.items():
                if self.config[name]["observation_key"] not in self._cameras:
                    writer.close()
            raise  # Session.run always closes any cameras opened so far.

    def read_frames(self, timeout_s=4.0):
        deadline = clock.monotonic() + timeout_s
        hand, z, scale = self.wrist.latest_pair(timeout_s)
        frames = {"observation.images.hand_camera": hand, "depth": (z, scale)}
        for key, source in self._cameras.items():
            if source is not self.wrist:
                frames[key] = source.latest(max(0., deadline - clock.monotonic()))
        frames["stats"] = {name: writer.stats() for name, writer in self.recorders.items()}
        for name, stats in frames["stats"].items():
            error = stats.error
            if error:
                raise OSError(name + " 写盘失败 " + str(error))
        return frames

    def snapshot(self):
        return dict(recorders={k: asdict(v.stats()) for k, v in self.recorders.items()},
                    missing_framesets=getattr(self.wrist, "missing_framesets", []),
                    missing_uvc_s={k: list(getattr(v, "misses", ())) for k, v in self.sides.items()})


class Capture(Session):
    def __init__(self, purpose, pin, orientation, *, telemetry_cls=None, rig_cls=RGBDRig, root=None):
        if purpose not in PURPOSES:
            raise ValueError("请核对采集内容")
        self.purpose = purpose
        self.simulated = telemetry_cls is not None or rig_cls is not RGBDRig
        if self.simulated and (root is None or "bench" in Path(root).parts):
            raise ValueError("仿真须独立于现场目录")
        configure(settings())
        super().__init__(TYPES[1], pin, orientation, root=root, telemetry_cls=telemetry_cls,
                         rig_cls=rig_cls, check_fn=check)

    def event(self, name, **kwargs):
        if name == "open":
            configure(self.cfg)
            self.data.update(capture_schema="rm75_teleop_rgbd_v1", purpose=self.purpose,
                             synthetic=self.simulated, vla_reference=False,
                             rgbd_index="video/depth_frames.csv", causal_index="sync.csv",
                             clock_basis="local host receive times, no hardware trigger")
            if self.simulated:
                self.data.update(source="synthetic_test", source_evidence="injected test streams")
            paths = [p for p in HERE.glob("*.py") if not p.name.startswith("test_")]
            paths += [CODES/"pinexp/asof.py", CODES/"pinexp/v3/rgbd.py",
                      DEPLOY/"client/windows_cameras.py", DEPLOY/"shared/clock.py"]
            self.data["source_sha256"].update({
                str(p.relative_to(CODES.parent).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in paths})
        elif name == "stop":
            self.data["camera_capture"] = self.rig.snapshot()
            for role, stats in self.data["camera_capture"]["recorders"].items():
                if stats["error"]:
                    self.data["errors"].append(f"{role} 写入失败 {stats['error']}")
            fb = self.data["feedback"]
            worker = fb.get("receiver", {})
            if worker.get("ready") and (not (fb.get("push_restore") or {}).get("verified")
                                       or not worker.get("port_released")):
                self.data["errors"].append("未确认上报恢复或接收端口释放，请先核对")
        super().event(name, **kwargs)

    def request_clear(self, token):
        return False

    def _process_clear(self, publish):
        pass

