"""One serial-selected RealSense frameset source. No camera I/O at import time."""
from __future__ import annotations

import math
import threading

import numpy as np

from client.cameras import CameraFrame
from shared import clock


def _intrinsics(stream, size, fmt):
    i = stream.as_video_stream_profile().get_intrinsics()
    if (i.width, i.height) != size or stream.format() != fmt or stream.fps() != 30:
        raise RuntimeError("Unexpected RealSense stream profile")
    return dict(wh=list(size), K=[[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]],
                D=list(i.coeffs), model=str(i.model))


def _profile(rs, active, serial):
    device = active.get_device()
    if device.get_info(rs.camera_info.serial_number) != serial:
        raise RuntimeError("RealSense serial mismatch")
    scale = float(device.first_depth_sensor().get_depth_scale())
    if not math.isfinite(scale) or scale <= 0:
        raise RuntimeError("Invalid RealSense depth scale")
    color = active.get_stream(rs.stream.color)
    depth = active.get_stream(rs.stream.depth)
    mount = depth.get_extrinsics_to(color)
    return dict(serial=serial, depth_scale_m=scale, fps=30, align="rs.align(color)",
                temporal_filter=False, hole_filling=False,
                color=_intrinsics(color, (1280, 720), rs.format.bgr8),
                depth=_intrinsics(depth, (640, 360), rs.format.z16),
                depth_to_color=dict(rotation_column_major=list(mount.rotation),
                                    translation_m=list(mount.translation)))


def _pixels(frame, shape, dtype):
    data = np.asanyarray(frame.get_data())
    if data.shape != shape or data.dtype != dtype:
        raise RuntimeError(f"Unexpected RealSense frame {data.shape} {data.dtype}")
    return data


class WristCapture:
    """Capture, recorder submission and preview use one common arrival timestamp."""

    def __init__(self, config, recorder):
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest = self._preview = self._error = None
        self.missing_framesets = []
        self._cleanup_errors = []
        self._recorder = recorder
        self._started = False
        try:
            serial = config.get("serial")
            if not isinstance(serial, str) or not serial or serial.strip() != serial:
                raise ValueError("An explicit RealSense serial is required")
            if any(config.get(k, v) != v for k, v in (("width", 1280), ("height", 720), ("fps", 30))):
                raise ValueError("Wrist RGB-D requires 1280x720 color at 30 fps")
            timeout = float(config.get("read_timeout_s", 2.0))
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError("Read timeout must be finite and positive")
            self._timeout_s = timeout
            import pyrealsense2 as rs

            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
            cfg.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 30)
            self._align = rs.align(rs.stream.color)
            self._pipe = rs.pipeline()
            active = self._pipe.start(cfg)
            self._started = True
            profile = _profile(rs, active, serial)
            self._scale = profile["depth_scale_m"]
            recorder.start(profile)
            # Starting a USB device and creating the output directory may take
            # longer than one read. Count time from the first read attempt.
            self._start_s = clock.monotonic()
            self._thread = threading.Thread(target=self._capture, name="camera-wrist-rgbd", daemon=True)
            self._thread.start()
        except BaseException as exc:
            self._release()
            if self._cleanup_errors:
                raise RuntimeError(f"Wrist startup failed: {exc}. " + ". ".join(self._cleanup_errors)) from exc
            raise

    def _release(self):
        # After thread startup, only the capture thread may stop the pipeline.
        if self._started:
            self._started = False
            try:
                self._pipe.stop()
            except BaseException as exc:
                self._cleanup_errors.append(f"RealSense stop failed: {exc}")
        try:
            self._recorder.close()
        except BaseException as exc:
            self._cleanup_errors.append(f"Wrist recorder close failed: {exc}")

    def _capture(self):
        sequence = 0
        deadline = self._start_s + self._timeout_s
        try:
            while not self._stop.is_set():
                # One budget from startup or the last complete pair. A partial
                # frameset cannot extend the deadline for the next read.
                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No complete wrist RGB-D frameset within read_timeout_s")
                frames = self._pipe.wait_for_frames(max(1, math.ceil(remaining * 1000)))
                host = round(clock.monotonic(), 9)
                if self._stop.is_set():
                    break
                color = frames.get_color_frame() if frames else None
                depth = frames.get_depth_frame() if frames else None
                if not color or not depth:
                    reason = "missing_color_depth" if not color and not depth else (
                        "missing_depth" if color else "missing_color")
                else:
                    result = self._align.process(frames)
                    aligned = result.get_depth_frame() if result else None
                    reason = None if aligned else "missing_alignment"
                if reason:
                    self.missing_framesets.append(dict(reason=reason, host_received_s=host))
                if host >= deadline:
                    raise TimeoutError("No complete wrist RGB-D frameset within read_timeout_s")
                if reason:
                    continue
                deadline = host + self._timeout_s
                stamp = dict(color=int(color.frame_number), depth=int(depth.frame_number),
                             color_ms=float(color.timestamp), depth_ms=float(depth.timestamp),
                             color_domain=str(color.get_frame_timestamp_domain()),
                             depth_domain=str(depth.get_frame_timestamp_domain()), host_received_s=host)
                # Detach every published array from SDK buffers before the next read.
                bgr = _pixels(color, (720, 1280, 3), np.uint8)
                sequence += 1
                frame = CameraFrame(bgr[:, :, ::-1], host, sequence)
                native = _pixels(depth, (360, 640), np.uint16).copy()
                registered = _pixels(aligned, (720, 1280), np.uint16).copy()
                native.setflags(write=False)
                registered.setflags(write=False)
                # A full queue is counted by the writer. Never retry or stall preview.
                self._recorder.submit(frame.rgb, native, registered, stamp)
                with self._condition:
                    self._latest = frame
                    self._preview = (registered, self._scale)
                    self._condition.notify_all()
        except BaseException as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()
        finally:
            self._release()

    def _check_open(self):
        if self._error is not None:
            raise RuntimeError(f"Wrist RGB-D capture failed: {self._error}") from self._error
        if self._stop.is_set():
            raise RuntimeError("Wrist RGB-D capture is closed")

    def latest(self, timeout_s: float) -> CameraFrame:
        return self.latest_pair(timeout_s)[0]

    def latest_pair(self, timeout_s: float) -> tuple[CameraFrame, np.ndarray, float]:
        """Read color, aligned Z16 and scale from a single published frameset."""
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("Frame timeout must be finite and nonnegative")
        deadline = clock.monotonic() + timeout_s
        with self._condition:
            while True:
                self._check_open()
                if self._latest is not None:
                    return self._latest, *self._preview
                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    raise TimeoutError("No wrist RGB-D frame available")
                self._condition.wait(remaining)

    def depth_preview(self) -> tuple[np.ndarray, float] | None:
        """Most recent depth for display only. Use recorder stamps for paired data."""
        with self._condition:
            self._check_open()
            return self._preview

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=self._timeout_s + 15)
        if self._thread.is_alive():
            raise RuntimeError("Wrist RGB-D worker is still busy. No concurrent release attempted")
        errors = list(self._cleanup_errors)
        if self._error is not None:
            errors.insert(0, f"Wrist RGB-D capture failed: {self._error}")
        if errors:
            raise RuntimeError(". ".join(errors)) from self._error
