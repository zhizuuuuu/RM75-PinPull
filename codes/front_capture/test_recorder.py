"""Fake camera, transport and SDK. Exercise real feedback, depth and CSV writers."""
import csv
from datetime import datetime
from functools import partial
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from front_capture import recorder as rec
from teleop_capture.tests.test_telemetry import CFG, Fake, packet
from client.cameras import CameraFrame
from depth_store import read_depth
import capture
import feedback_worker
import marked_rig
import telemetry


class _Camera:
    def __init__(self, writer, hand=False):
        self.writer, self.seq, self.skew = writer, 0, 0.
        self.rgb = np.ones((12, 16, 3), np.uint8)
        if hand:
            lens = dict(K=np.eye(3).tolist(), D=[0]*5, model="mock")
            writer.start(dict(serial="test", color=dict(wh=[16, 12], **lens),
                              depth=dict(wh=[8, 6], **lens), fps=30, align="rs.align(color)",
                              depth_scale_m=.001, temporal_filter=False, hole_filling=False,
                              depth_to_color=dict(rotation_column_major=np.eye(3).ravel().tolist(),
                                                  translation_m=[0., 0., 0.])))

    def _frame(self):
        self.seq += 1
        return CameraFrame(self.rgb, time.perf_counter(), self.seq)

    def latest(self, timeout):
        frame = self._frame()
        self.writer.submit(frame.rgb, frame.captured_at_s)
        return frame

    def latest_pair(self, timeout):
        frame = self._frame()
        native = np.full((6, 8), self.seq, np.uint16)
        aligned = np.full((12, 16), self.seq+7, np.uint16)
        aligned.setflags(write=False)
        t = frame.captured_at_s
        stamp = dict(color=self.seq, depth=self.seq, color_ms=t*1000, depth_ms=t*1000+self.skew,
                     color_domain="host", depth_domain="host", host_received_s=t)
        self.writer.submit(frame.rgb, native, aligned, stamp)
        return frame, aligned, .001

    def close(self):
        self.writer.close()


class _Burst(rec._Feedback):
    """Synthetic spawn worker. Never acquires a socket or loads an SDK."""

    def _connect(self):
        self._active = True
        p = packet()
        p.plus_state_info.dof_state[0] = 2
        p.plus_state_info.speed[0] = 0
        for i in range(43):
            p.plus_state_info.pos[0] = 11 if i < 29 else 12
            self._receive(p)


class SpawnTests(unittest.TestCase):
    def test_full_rate_burst_through_single_poll(self):
        ctx = multiprocessing.get_context("spawn")
        gate = NS(start=ctx.RawValue("d", 0.), end=ctx.RawValue("d", 0.))
        with tempfile.TemporaryDirectory() as tmp, patch.object(feedback_worker, "verify_port_released"):
            worker = rec._CachedWorker(CFG, Path(tmp), gate)
            worker.factory = partial(_Burst, gate=gate)
            try:
                worker.connect()
                end = time.perf_counter() + 2
                while worker._sample is None and time.perf_counter() < end:
                    time.sleep(.002)
                row = worker.latest()
                recent = row["guard"]["recent"]
                self.assertEqual([x["seq"] for x in recent], list(range(12, 44)))
                self.assertEqual(row["seq"], 43)
                self.assertEqual(row["grip_idle_since"], 30)
                self.assertTrue(all("guard" not in x for x in recent))
                self.assertTrue(all(a["time_s"] < b["time_s"] for a, b in zip(recent, recent[1:])))
                recent[-1]["state"][0] = -123
                self.assertNotEqual(worker.latest()["guard"]["recent"][-1]["state"][0], -123)
            finally:
                worker.close()
            self.assertTrue(worker.summary()["receiver"]["joined"])
            self.assertFalse(list(Path(tmp).iterdir()))


class RecorderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        raw = Path(tmp.name) / datetime.now().strftime("%Y%m%d-teleop") / "raw"
        cfg = dict(robot=CFG, video=dict(codec="mp4v", queue_size=24), cameras={
            k+"_camera": dict(fps=30, observation_key=f"observation.images.{k}_camera")
            for k in rec.VIEWS})
        arm = self.robot = Fake()
        sdk = NS(RoboticArm=lambda mode=None: arm, rm_thread_mode_e=NS(RM_TRIPLE_MODE_E=1),
                 rm_udp_custom_config_t=dict, rm_realtime_push_config_t=dict,
                 rm_realtime_arm_state_callback_ptr=lambda cb: cb)
        self.sample = packet()
        self.sample.plus_state_info.dof_state[0] = 2
        self.sample.plus_state_info.speed[0] = 0
        self.sample.joint_status.joint_speed = [0]*7
        self.freeze = threading.Event()

        def connect(worker):
            self.source = worker.factory(worker.cfg, worker.folder)
            self.source.connect()
            worker._lifecycle["ready"] = True

        def latest(worker):
            if not self.freeze.is_set():
                arm.callback(self.sample)
            worker._stats = self.source.summary()
            return self.source.latest()

        def close(worker):
            self.source.close()
            worker._stats = self.source.summary()
            worker._lifecycle.update(joined=True, closed_ack=True, port_released=True)

        def writer(path, *args):
            count = []
            return NS(isOpened=lambda: True, write=lambda image: count.append(1),
                      release=lambda: Path(path).write_text(str(len(count))))

        def reader(path):
            return NS(isOpened=lambda: True, get=lambda _: int(Path(path).read_text()),
                      read=lambda: (True, np.ones((12, 16, 3))), release=lambda: None)

        video = NS(VideoWriter=writer, VideoWriter_fourcc=lambda *args: 0, VideoCapture=reader,
                   CAP_PROP_FRAME_COUNT=0, cvtColor=lambda x, _: x, COLOR_RGB2BGR=0)
        if "cv2" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "cv2", sys.modules["cv2"])
        else:
            self.addCleanup(sys.modules.pop, "cv2")
        sys.modules["cv2"] = video
        m = rec.marked
        for p in (
            patch.object(m, "raw_root", return_value=raw),
            patch.object(m, "settings", return_value=cfg),
            patch.object(m, "configure", lambda cfg: cfg),
            patch.object(capture, "configure", lambda cfg: cfg),
            patch.object(m.FeedbackWorker, "connect", connect),
            patch.object(m.FeedbackWorker, "latest", latest),
            patch.object(m.FeedbackWorker, "close", close),
            patch.object(telemetry, "socket", MagicMock()),
            patch.object(telemetry, "importlib", NS(import_module=lambda _: sdk)),
            patch.object(telemetry, "_initialized", None),
            patch.object(telemetry, "_registered_callback", None),
            patch.object(m.MarkedRig, "_resolve", lambda self: None),
            patch.object(m.MarkedRig, "_open_side", lambda *args: NS()),
            patch.object(m.MarkedRig, "_open_wrist", lambda _, cfg, gate: _Camera(gate, True)),
            patch.object(marked_rig, "LatestFrameCapture", lambda _, name, recorder: _Camera(recorder))
        ):
            p.start()
            self.addCleanup(p.stop)
        self.s = rec.Recorder()
        self.s.open()
        self.addCleanup(self.s.close)
        self._await(lambda: self.s.telemetry._sample is not None)

    def _await(self, test):
        deadline = time.perf_counter() + 2
        while not test():
            self.assertLess(time.perf_counter(), deadline)
            time.sleep(.002)

    def test_preview_only_and_cache(self):
        self.assertIsNone(self.s.capture()["depth_stamp"])
        self.freeze.set()
        # latest is a detached copy of the last received packet.
        a = self.s.latest()
        self.assertTrue(a["guard"]["idle_since_s"])
        a["state"][0] = -1
        self.assertEqual(self.s.latest()["state"][0], 1)
        self.s.close()
        self.assertEqual(self.robot.push, self.robot.before)
        self.assertFalse(self.s.folder.exists())

    def test_first_fault_survives_recovery(self):
        self.s.mark("batch")
        for mode in (1, 2, 5, 0):
            p = packet()
            p.arm_current_status = mode
            self.robot.callback(p)
            self.assertIsNone(self.source.summary()["front_fault"])
        p.arm_current_status = 9
        self.robot.callback(p)
        self.robot.callback(self.sample)
        self._await(lambda: self.s.telemetry._sample.get("_rejected"))
        with self.assertRaisesRegex(RuntimeError, "模式 9"):
            self.s.latest()
        self.s.close()
        self.assertEqual(self.robot.push, self.robot.before)
        self.assertEqual(self.s.data["status"], "review_needed")
        self.assertIn("模式 9", self.s.data["feedback"]["front_fault"])
        self.assertIn("模式 9", self.s.quality["warnings"][-1])

    def test_invalid_callback_not_masked(self):
        fault = packet()
        fault.err = NS(to_dict=lambda: dict(err_len=1, err=["4105"]))
        self.robot.callback(fault)
        self.robot.callback(self.sample)
        self._await(lambda: self.s.telemetry._sample.get("_rejected"))
        with self.assertRaisesRegex(RuntimeError, "4105"):
            self.s.latest()

    def test_gap_resets_idle_and_then_recovers(self):
        self.freeze.set()
        time.sleep(.13)
        self._await(lambda: self.s.latest()["guard"]["last_reason"] == "feedback_gap")
        stale = self.s.latest()
        self.assertIsNone(stale["guard"]["idle_seq"])
        self.freeze.clear()
        self._await(lambda: self.s.latest()["seq"] > stale["seq"])
        fresh = self.s.latest()
        self.assertGreater(fresh["guard"]["idle_seq"], stale["seq"])
        self.assertGreater(fresh["grip_idle_since"], stale["seq"])

    def test_read_timeout_can_recover(self):
        with patch.object(self.s.rig, "read_frames", side_effect=TimeoutError()):
            with self.assertRaises(rec.RetryFrame):
                self.s.capture()
        self.assertEqual(self.s.capture()["depth"].dtype, np.uint16)

    def test_missing_enable_ack_reported_without_second_write(self):
        self.s.close()
        initial = len(self.robot.sets)
        original = self.robot.rm_set_realtime_push

        def missing_ack(cfg):
            original(cfg)
            return -2

        with patch.object(self.robot, "rm_set_realtime_push", missing_ack):
            other = rec._Feedback(CFG, self.s.folder, self.s.gate)
            with self.assertRaisesRegex(RuntimeError, "上报状态"):
                other.connect()
            self.assertEqual(len(self.robot.sets), initial+1)
            self.assertFalse(self.s.folder.exists())

    def test_mark_capture_save_and_undo(self):
        folder = self.s.folder
        self.s.capture()
        self.assertFalse(folder.exists())
        start = self.s.mark("batch-A")
        with self.assertRaises(RuntimeError):
            self.s.mark("batch-B")
        with self.assertRaises(ValueError):
            rec.discard(folder)
        self.s.rig.wrist.skew = 23.
        with self.assertRaises(rec.RetryFrame):
            self.s.capture()
        self.s.rig.wrist.skew = 0.
        sample = self.s.capture()
        self.assertTrue(all(r["time_s"] >= start for r in sample["row"]["guard"]["recent"]))
        self.assertEqual(sample["depth_stamp"]["host_received_s"], sample["times"]["hand"])
        self.assertGreaterEqual(min(sample["times"].values()), start)
        self.assertEqual(sample["row"]["state"][13:19], [3]*6)
        self.assertEqual(sample["row"]["state"][26:32], [5]*6)
        self.assertEqual(sample["scale"], .001)
        events = [dict(event="start", trial_id=folder.name, motion_enabled=True, synthetic=False),
                  dict(event="prediction"),
                  dict(event="dispatch", calls=[dict(kind="grip", ack=False), dict(kind="slow_stop")])]
        (folder/"decisions.jsonl").write_text("".join(json.dumps(e)+"\n" for e in events))
        self.s.close()
        data = json.loads((folder/"record.json").read_text())
        self.assertEqual(data["reset_batch"], "batch-A")
        self.assertFalse(data["eligible_for_rl"])
        self.assertEqual(data["protocol"], rec.PROTOCOL)
        self.assertTrue(data["command_log"])
        self.assertTrue(data["vla_reference"])
        self.assertEqual(data["attempted_calls"], 1)
        self.assertTrue(data["feedback"]["push_restore"]["verified"])
        rows = [json.loads(s) for s in (folder/"feedback.jsonl").read_text().splitlines()]
        self.assertTrue(all(start <= x["time_s"] <= data["end_s"] for x in rows))
        self.assertIn(sample["row"]["seq"], [x["seq"] for x in rows])
        self.assertTrue((folder/"quality.json").is_file() and (folder/"sync.csv").is_file())
        with (folder/"video/depth_frames.csv").open() as f:
            pairs = list(csv.DictReader(f))
        self.assertGreaterEqual(float(pairs[0]["host_received_s"]), start)
        native, aligned = read_depth(folder/"video", pairs[-1])
        self.assertTrue(np.all(native == sample["depth_stamp"]["depth"]))
        np.testing.assert_array_equal(aligned, sample["depth"])
        gone = rec.discard(folder)
        self.assertFalse(folder.exists())
        self.assertEqual(rec.restore(gone), folder)
        self.assertTrue((folder/"decisions.jsonl").exists())
        for key, value in (("protocol", "other"), ("synthetic", True), ("source", "operator_buttons")):
            (folder/"record.json").write_text(json.dumps({**data, key: value}))
            with self.assertRaises(ValueError):
                rec.discard(folder)

    def test_writer_failure_blocks_latest(self):
        with patch.object(self.s.rig.recorders["hand_camera"], "stats", return_value=NS(error="disk")):
            with self.assertRaisesRegex(RuntimeError, "disk"):
                self.s.latest()
        with self.assertRaisesRegex(RuntimeError, "disk"):
            self.s.latest()

    def test_precheck_is_not_a_motion_attempt(self):
        self.s.mark("static")
        first = dict(event="start", trial_id=self.s.folder.name, motion_enabled=False, synthetic=False)
        (self.s.folder/"decisions.jsonl").write_text(json.dumps(first)+'\n{"event":"prediction"}\n')
        self.s.close()
        self.assertEqual(self.s.data["kind"], "无动作预检")
        self.assertTrue(self.s.data["decision_log"])
        self.assertTrue(self.s.data["vla_reference"])
        self.assertFalse(self.s.data["command_log"])
        self.assertEqual(self.s.data["attempted_calls"], 0)
