"""Offline mock tests. No SDK or hardware needed."""
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, call, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT.parent / "pi05_deploy")]
from pinexp.v3 import rgbd
from rgbd_capture.wrist import WristCapture


def stream(w, h, fmt):
    intr = NS(width=w, height=h, fx=400., fy=405., ppx=w/2, ppy=h/2,
              coeffs=[0.] * 5, model="brown")
    return NS(as_video_stream_profile=lambda: NS(get_intrinsics=lambda: intr),
              format=lambda: fmt, fps=lambda: 30)


def frame(data, seq):
    return NS(frame_number=seq, timestamp=seq + .125,
              get_frame_timestamp_domain=lambda: "hardware_clock", get_data=lambda: data)


class WristTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"serial": "mock1"}
        self.writer = Mock()
        self.writer.submit.return_value = False  # queue full
        self.pipe = Mock()
        self.dev = Mock()
        self.dev.get_info.return_value = "mock1"
        self.dev.first_depth_sensor.return_value.get_depth_scale.return_value = .001
        color = stream(1280, 720, "bgr8")
        depth = stream(640, 360, "z16")
        depth.get_extrinsics_to = lambda _: NS(rotation=np.eye(3).ravel(), translation=[0.]*3)
        self.pipe.start.return_value = NS(get_device=lambda: self.dev,
                                          get_stream={1: color, 2: depth}.__getitem__)
        self.bgr = np.full((720, 1280, 3), (3, 2, 1), dtype=np.uint8)
        self.z = np.full((360, 640), 99, dtype=np.uint16)
        self.a = np.full((720, 1280), 101, dtype=np.uint16)
        self.frames = NS(get_color_frame=lambda: frame(self.bgr, 12),
                         get_depth_frame=lambda: frame(self.z, 14))
        self.go = threading.Event()
        self.waiting = threading.Event()

        def read(_):
            if not self.waiting.is_set():
                self.waiting.set()
                if not self.go.wait(2):
                    raise RuntimeError("mock timed out")
            else:
                threading.Event().wait(.1)
            return self.frames

        self.pipe.wait_for_frames.side_effect = read
        self.sdk = Mock(stream=NS(color=1, depth=2), format=NS(bgr8="bgr8", z16="z16"))
        self.sdk.pipeline.return_value = self.pipe
        self.sdk.align.return_value.process.return_value = NS(get_depth_frame=lambda: frame(self.a, 14))
        sdk_patch = patch.dict(sys.modules, pyrealsense2=self.sdk)
        sdk_patch.start()
        self.addCleanup(sdk_patch.stop)

    def test_full_queue_retains_preview_and_common_time(self):
        camera = WristCapture(self.cfg, self.writer)
        try:
            self.assertTrue(self.waiting.wait(1))
            self.assertIsNone(camera.depth_preview())
            with self.assertRaises(TimeoutError):
                camera.latest(0)
            with self.assertRaises(TimeoutError):
                camera.latest_pair(0)
            with self.assertRaises(ValueError):
                camera.latest(float("nan"))
            cfg = self.sdk.config.return_value
            cfg.enable_device.assert_called_once_with("mock1")
            self.assertEqual(cfg.enable_stream.call_args_list, [
                call(1, 1280, 720, "bgr8", 30), call(2, 640, 360, "z16", 30)])
            metadata = self.writer.start.call_args.args[0]
            p = rgbd.profile(metadata, max_skew_s=.01, normalize_m=.5)
            rgbd.validate(p, dict(size_wh=[1280, 720], crop_xyxy=[0, 0, 1280, 720]))
            self.go.set()
            latest = camera.latest(1)
            self.assertIs(latest, camera.latest(0))
            self.assertEqual(latest.sequence, 1)
            rgb, native, aligned, stamp = self.writer.submit.call_args.args
            self.assertEqual(stamp, dict(color=12, depth=14, color_ms=12.125, depth_ms=14.125,
                                         color_domain="hardware_clock", depth_domain="hardware_clock",
                                         host_received_s=round(latest.captured_at_s, 9)))
            self.assertEqual(latest.captured_at_s, stamp["host_received_s"])
            self.assertIs(latest.rgb, rgb)
            preview, scale = camera.depth_preview()
            pair_color, pair_depth, pair_scale = camera.latest_pair(0)
            self.assertIs(pair_color, latest)
            self.assertIs(pair_depth, preview)
            self.assertEqual(pair_scale, scale)
            self.assertIs(preview, aligned)
            self.assertEqual(scale, .001)
            self.bgr.fill(0)
            self.z.fill(0)
            self.a.fill(0)
            self.assertEqual(rgb[0,0].tolist(), [1,2,3])
            self.assertEqual(int(native[0,0]), 99)
            self.assertEqual(int(aligned[0,0]), 101)
            self.assertFalse(aligned.flags.writeable)
        finally:
            self.go.set()
            camera.close()
        camera.close()
        self.pipe.stop.assert_called_once()
        self.writer.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            camera.latest(0)

    def test_no_fallback_to_unspecified_device(self):
        with self.assertRaises(ValueError):
            WristCapture({"serial": None}, self.writer)
        self.sdk.pipeline.assert_not_called()
        self.writer.close.assert_called_once()

    def test_wrong_serial_stops_before_recording(self):
        self.dev.get_info.return_value = "other"
        with self.assertRaisesRegex(RuntimeError, "serial mismatch"):
            WristCapture(self.cfg, self.writer)
        self.writer.start.assert_not_called()
        self.pipe.stop.assert_called_once()
        self.writer.close.assert_called_once()

    def test_startup_cleanup(self):
        self.writer.start.side_effect = OSError("start failed")
        with self.assertRaisesRegex(OSError, "start failed"):
            WristCapture(self.cfg, self.writer)
        self.pipe.stop.assert_called_once()
        self.writer.close.assert_called_once()
        self.pipe.wait_for_frames.assert_not_called()

    def test_warmup_gaps_are_logged_and_only_complete_pair_is_published(self):
        raw = self.frames
        burst = [None, NS(get_color_frame=lambda: None, get_depth_frame=raw.get_depth_frame),
                 NS(get_color_frame=raw.get_color_frame, get_depth_frame=lambda: None), raw, raw]
        align = self.sdk.align.return_value.process
        aligned = align.return_value
        align.side_effect = [NS(get_depth_frame=lambda: None), aligned, aligned]
        def read(_):
            if burst:
                return burst.pop(0)
            threading.Event().wait(.1)
            return raw
        self.pipe.wait_for_frames.side_effect = read
        camera = WristCapture(self.cfg, self.writer)
        try:
            color, z, scale = camera.latest_pair(1)
            self.assertEqual(color.sequence, 1)
            self.assertIs(z, self.writer.submit.call_args.args[2])
            self.assertEqual(scale, .001)
            gaps = camera.missing_framesets
            self.assertEqual([g["reason"] for g in gaps],
                             ["missing_color_depth", "missing_color", "missing_depth", "missing_alignment"])
            self.assertTrue(all(g["host_received_s"] <= color.captured_at_s for g in gaps))
            self.writer.submit.assert_called_once()
            self.pipe.start.assert_called_once()
        finally:
            camera.close()

    def test_gaps_share_one_read_timeout_after_usb_startup(self):
        now = [10.]
        def start(_):
            now[0] += .25
            return self.pipe.start.return_value
        def read(_):
            now[0] += .25
            return self.frames
        self.pipe.start.side_effect = start
        self.pipe.wait_for_frames.side_effect = read
        self.sdk.align.return_value.process.return_value = None
        done = threading.Event()
        self.writer.close.side_effect = done.set
        with patch("rgbd_capture.wrist.clock", NS(monotonic=lambda: now[0])):
            camera = WristCapture(dict(self.cfg, read_timeout_s=1.), self.writer)
            self.assertTrue(done.wait(1))
            with self.assertRaisesRegex(RuntimeError, "read_timeout_s"):
                camera.latest_pair(0)
            with self.assertRaisesRegex(RuntimeError, "read_timeout_s"):
                camera.close()
        self.assertEqual(camera.missing_framesets, [
            dict(reason="missing_alignment", host_received_s=t) for t in (10.5, 10.75, 11., 11.25)])
        self.assertEqual(self.pipe.wait_for_frames.call_args_list, [call(1000), call(750), call(500), call(250)])
        self.pipe.start.assert_called_once()
        self.writer.submit.assert_not_called()
        self.pipe.stop.assert_called_once()
        self.writer.close.assert_called_once()

    def test_capture_and_cleanup_errors_are_all_visible(self):
        self.writer.submit.side_effect = OSError("disk failed")
        self.pipe.stop.side_effect = RuntimeError("stop error")
        self.writer.close.side_effect = RuntimeError("flush error")
        self.go.set()
        camera = WristCapture(self.cfg, self.writer)
        with self.assertRaisesRegex(RuntimeError, "disk failed"):
            camera.latest(1)
        with self.assertRaisesRegex(RuntimeError, "disk failed"):
            camera.depth_preview()
        with self.assertRaisesRegex(RuntimeError, "disk failed.*stop error.*flush error"):
            camera.close()
        self.pipe.stop.assert_called_once()
        self.writer.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
