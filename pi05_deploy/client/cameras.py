"""Windows camera capture with host timestamps and bounded latest-frame buffers.

Timestamps record frame delivery on this computer, not sensor exposure time.
Importing this module does not load camera drivers or open hardware.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from shared import clock

from .video_recorder import AsyncVideoRecorder
from .windows_cameras import enumerate_cameras, resolve_serial


@dataclass(frozen=True)
class CameraFrame:
    rgb: np.ndarray
    captured_at_s: float
    sequence: int

    def __post_init__(self):
        image = np.array(self.rgb, copy=True, order="C")
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("CameraFrame must contain uint8 HWC RGB")
        if not math.isfinite(self.captured_at_s) or self.sequence < 1:
            raise ValueError("Invalid camera timestamp or sequence")
        image.setflags(write=False)
        object.__setattr__(self, "rgb", image)


class _OpenCVCamera:
    def __init__(self, config: dict):
        import cv2

        if 'index' in config:
            raise ValueError('Fixed camera indices are not accepted; configure serial instead')
        if config.get("backend") != "dshow":
            raise ValueError("This Windows UVC adapter requires backend='dshow'")
        self.cv2 = cv2
        # OpenCV accepts a DirectShow ordinal. Resolve it from USB identity on
        # every open; never persist or fall back to a user-supplied ordinal.
        self.identity = resolve_serial(config.get('serial'))
        self.cap = cv2.VideoCapture(int(self.identity['index']), cv2.CAP_DSHOW)
        try:
            if not self.cap.isOpened():
                raise RuntimeError(f"UVC camera serial {config.get('serial')} failed to open")
            current = resolve_serial(config.get('serial'))
            if (current['index'] != self.identity['index']
                    or current['device_path'].casefold() != self.identity['device_path'].casefold()):
                raise RuntimeError('Camera device enumeration changed while opening; retry after USB connections stabilize')
            for name, flag in (("width", cv2.CAP_PROP_FRAME_WIDTH),
                               ("height", cv2.CAP_PROP_FRAME_HEIGHT),
                               ("fps", cv2.CAP_PROP_FPS),
                               ("focus", cv2.CAP_PROP_FOCUS),
                               ("zoom", cv2.CAP_PROP_ZOOM)):
                if config.get(name) is not None:
                    self.cap.set(flag, float(config[name]))
            if config.get("fourcc"):
                code = str(config["fourcc"])
                if len(code) != 4:
                    raise ValueError("Camera FOURCC must contain four characters")
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*code))
            self.expected_shape = (int(config["height"]), int(config["width"]), 3)
            for _ in range(int(config.get("warmup_frames", 0))):
                self.read_rgb()
        except BaseException:
            self.cap.release()
            raise

    def read_rgb(self) -> np.ndarray:
        ok, bgr = self.cap.read()
        if not ok or bgr is None:
            raise RuntimeError("UVC camera returned no frame")
        if bgr.shape != self.expected_shape:
            raise RuntimeError(f"UVC returned {bgr.shape}; requested {self.expected_shape}")
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


class _RealSenseCamera:
    def __init__(self, config: dict):
        import pyrealsense2 as rs

        serial = config.get("serial")
        if not serial:
            devices = list(rs.context().query_devices())
            if len(devices) != 1:
                raise ValueError(f"Expected one RealSense, found {len(devices)}; select its serial explicitly")
            serial = devices[0].get_info(rs.camera_info.serial_number)
        self.pipeline = rs.pipeline()
        self._started = False
        self.timeout_ms = max(1, int(float(config.get("read_timeout_s", 2.0)) * 1000))
        self.expected_shape = (int(config["height"]), int(config["width"]), 3)
        stream_config = rs.config()
        stream_config.enable_device(str(serial))
        # Keep the old capture stream format, then convert exactly once to RGB.
        stream_config.enable_stream(rs.stream.color, int(config["width"]), int(config["height"]),
                                    rs.format.bgr8, int(config["fps"]))
        try:
            self.pipeline.start(stream_config)
            self._started = True
            for _ in range(int(config.get("warmup_frames", 0))):
                self.read_rgb()
        except BaseException:
            self.close()
            raise

    def read_rgb(self) -> np.ndarray:
        frame = self.pipeline.wait_for_frames(self.timeout_ms).get_color_frame()
        if not frame:
            raise RuntimeError("RealSense returned no color frame")
        image = np.asanyarray(frame.get_data())
        if image.shape != self.expected_shape:
            raise RuntimeError(f"RealSense returned {image.shape}; requested {self.expected_shape}")
        return image[:, :, ::-1].copy()

    def close(self):
        if self._started:
            self._started = False
            self.pipeline.stop()


class LatestFrameCapture:
    def __init__(self, camera: Any, name: str, *, recorder=None):
        self.camera = camera
        self.name = name
        self.recorder = recorder
        self._condition = threading.Condition()
        self._latest: CameraFrame | None = None
        self._error: BaseException | None = None
        self._cleanup_errors: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._capture, name=f"camera-{name}", daemon=True)
        self._thread.start()

    def _capture(self):
        sequence = 0
        try:
            while not self._stop.is_set():
                rgb = self.camera.read_rgb()
                received_at = clock.monotonic()
                if self._stop.is_set():
                    break
                sequence += 1
                frame = CameraFrame(rgb, received_at, sequence)
                if self.recorder is not None:
                    self.recorder.submit(frame.rgb, frame.captured_at_s)
                with self._condition:
                    self._latest = frame
                    self._condition.notify_all()
        except BaseException as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()
        finally:
            # Native read/release operations belong to this one thread. Calling
            # cap.release() from close() while cap.read() is running can crash
            # inside a driver rather than raise a Python exception.
            errors = []
            try:
                self.camera.close()
            except Exception as exc:
                errors.append(f"Camera release failed: {exc}")
            if self.recorder is not None:
                try:
                    self.recorder.close()
                except Exception as exc:
                    errors.append(f"Recorder close failed: {exc}")
            with self._condition:
                self._cleanup_errors.extend(errors)
                self._condition.notify_all()

    def latest(self, timeout_s: float) -> CameraFrame:
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("Frame timeout must be finite and nonnegative")
        deadline = clock.monotonic() + timeout_s
        with self._condition:
            while True:
                if self._error is not None:
                    raise RuntimeError(f"Camera {self.name} capture failed: {self._error}") from self._error
                if self._stop.is_set():
                    raise RuntimeError(f"Camera {self.name} is closed")
                if self._latest is not None:
                    # Reusing a frame retains its original timestamp/sequence.
                    # The observation builder must reject a stale result.
                    return self._latest
                remaining = deadline - clock.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"No frame available from {self.name}")
                self._condition.wait(remaining)

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():
            raise RuntimeError(
                f"Camera {self.name} capture thread did not stop within 3 seconds; "
                "no concurrent forced camera release was attempted"
            )
        with self._condition:
            errors = list(self._cleanup_errors)
        if errors:
            raise RuntimeError("; ".join(errors))


class CameraRig:
    def __init__(self, config: dict, *, recording_config: dict | None = None,
                 recording_dir: Path | None = None, session_start_s: float | None = None):
        self.config = dict(config)
        self.recording_config = recording_config or {}
        self.recording_dir = recording_dir
        self.session_start_s = session_start_s
        self._cameras: dict[str, LatestFrameCapture] = {}

    def open(self):
        if self._cameras:
            raise RuntimeError("Camera rig is already open")
        expected = {"hand_camera", "left_camera", "right_camera"}
        if set(self.config) != expected:
            raise ValueError(f"Camera configuration must contain exactly {sorted(expected)}")
        serials = [self.config[name].get('serial') for name in ('left_camera', 'right_camera')]
        if (any(not isinstance(serial, str) or not serial.strip() for serial in serials)
                or len({serial.strip().casefold() for serial in serials}) != 2):
            raise ValueError('Configure distinct left/right UVC serial numbers')
        if any('index' in self.config[name] for name in ('left_camera', 'right_camera')):
            raise ValueError('Fixed UVC indices are not accepted')
        # Check both identities before acquiring any camera stream.
        devices = enumerate_cameras()
        identities = [resolve_serial(serial, devices=devices) for serial in serials]
        if identities[0]['device_path'].casefold() == identities[1]['device_path'].casefold():
            raise ValueError('Left and right serials resolve to the same camera')
        if self.recording_config.get("enabled", False) and self.recording_dir is None:
            raise ValueError("recording_dir is required when recording is enabled")
        try:
            for name, config in self.config.items():
                camera = recorder = None
                key = config.get("observation_key", f"observation.images.{name}")
                if key != f"observation.images.{name}":
                    raise ValueError(f"Unexpected observation key for {name}: {key}")
                try:
                    if config["type"] == "opencv":
                        camera = _OpenCVCamera(config)
                    elif config["type"] == "realsense":
                        camera = _RealSenseCamera(config)
                    else:
                        raise ValueError(f"Unsupported camera type: {config['type']}")
                    if self.recording_config.get("enabled", False):
                        recorder = AsyncVideoRecorder(
                            camera_name=name, output_path=Path(self.recording_dir) / f"{name}.mp4",
                            fps=float(config["fps"]), codec=self.recording_config.get("codec", "mp4v"),
                            queue_size=int(self.recording_config.get("queue_size", 30)),
                            session_start_monotonic_s=self.session_start_s,
                        )
                    self._cameras[key] = LatestFrameCapture(camera, name, recorder=recorder)
                except BaseException:
                    if camera is not None:
                        camera.close()
                    if recorder is not None:
                        recorder.close()
                    raise
        except BaseException:
            try:
                self.close()
            except Exception:
                pass
            raise

    def read_frames(self, timeout_s: float = 2.0) -> dict[str, CameraFrame]:
        if not self._cameras:
            raise RuntimeError("Camera rig is not open")
        deadline = clock.monotonic() + timeout_s
        return {key: camera.latest(max(0.0, deadline - clock.monotonic()))
                for key, camera in self._cameras.items()}

    def close(self):
        errors = []
        for camera in self._cameras.values():
            try:
                camera.close()
            except Exception as exc:
                errors.append(exc)
        self._cameras.clear()
        if errors:
            raise RuntimeError("Camera cleanup failed: " + "; ".join(str(error) for error in errors))
