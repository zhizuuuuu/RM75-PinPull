"""The synthetic exercise cannot create a bench trial or use a live config."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np

from front_capture.simulation import Simulation
from front_capture.motion import Motion, SHORT
from jog_capture_v2.preflight import check_sample


class SimulationTests(unittest.TestCase):
    def test_history_and_repeated_endpoint(self):
        with TemporaryDirectory() as d:
            s = Simulation(d)
            s.open()
            s.mark("reset-1")
            s.canfd(np.arange(7))
            s.grip(30)
            first = s.latest()
            for _ in range(40):
                s.canfd(np.arange(7))
                s.grip(30)
                row = s.latest()
            self.assertEqual(row["guard"]["idle_since_s"], first["guard"]["idle_since_s"])
            self.assertEqual(row["grip_idle_since"], first["grip_idle_since"])
            history = row["guard"]["recent"]
            self.assertEqual([i["seq"] for i in history], list(range(row["seq"]-31, row["seq"]+1)))
            self.assertTrue(all("guard" not in i for i in history))
            self.assertTrue((np.diff([i["time_s"] for i in history]) > 0).all())
            s.close()

    def test_motion_play_with_intervening_preview_polls(self):
        # Use a virtual clock so scheduler jitter cannot break a timing test.
        # Play the real interpolation, gripper ACK logic and endpoint tracker.
        for coarse, steps in ((False, SHORT), (True, 50)):
            clock = 100.

            def now():
                nonlocal clock
                clock += .00005
                return clock

            def wait(duration):
                nonlocal clock
                clock += duration
                return False

            stop = Event()
            with (self.subTest(coarse=coarse), TemporaryDirectory() as d,
                  patch("front_capture.simulation.perf_counter", now),
                  patch("front_capture.motion.now", now), patch("front_capture.motion.sleep", wait),
                  patch.object(stop, "wait", wait)):
                s = Simulation(d)
                s.open()
                s.mark("reset-2")
                # A concurrent preview can read feedback between control ticks.
                m = Motion(s, stop, Event(), s.latest)
                packet = s.capture()
                actions = s.infer(packet)
                row = m.verified()
                m.begin(row)
                end = m.play(packet["row"], row, actions, coarse=coarse)
                self.assertFalse(m.active or m.arm_pending)
                self.assertTrue(all(c["ack"] for c in m.calls))
                self.assertEqual(m.calls[-1]["point"], steps-1)
                np.testing.assert_allclose(end["state"][:7], actions[steps-1, :7])
                self.assertEqual(end["state"][7], actions[-1, 7] if coarse else row["state"][7])
                self.assertEqual(any(c["kind"] == "grip" for c in m.calls), coarse)
                s.close()

    def test_preview_has_no_output(self):
        with TemporaryDirectory() as d:
            s = Simulation(d)
            s.open()
            packet = s.capture()
            check_sample(packet["row"], perf_counter())
            self.assertEqual(packet["depth"].dtype, np.uint16)
            for key in ("left", "right", "hand"):
                self.assertEqual(packet[key].shape, (*packet["depth"].shape, 3))
            self.assertEqual(set(packet["times"]), {"left", "right", "hand"})
            with self.assertRaises(ValueError):
                s.grip(100)
            s.close()
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_rehearsal_and_reversible_delete(self):
        with TemporaryDirectory() as d:
            s = Simulation(d)
            s.open()
            start = s.mark("reset-123")
            packet = s.capture()
            self.assertGreaterEqual(packet["row"]["time_s"], start)
            actions = s.infer(packet)
            self.assertEqual(actions.shape, (50, 13))
            self.assertEqual(s.planner.describe(packet["row"]["state"], actions[:6]),
                             "预测：上右前，夹爪张开")
            s.canfd(actions[5, :7])
            np.testing.assert_allclose(s.inspect_idle(), actions[5, :7])
            s.movej(actions[-1, :7], 2)
            s.grip(140)
            self.assertEqual(s.latest()["state"][7], 140)
            self.assertFalse(np.array_equal(packet["hand"], s.capture()["hand"]))
            with self.assertRaises(ValueError):
                s.discard(s.folder)
            s.halt()
            s.close()
            deleted = s.discard(s.folder)
            self.assertFalse(s.folder.exists())
            self.assertEqual(s.restore(deleted), s.folder)
            data = json.loads((s.folder/"record.json").read_text(encoding="utf-8"))
            self.assertIs(data["synthetic"], True)
            self.assertIs(data["eligible_for_rl"], False)

    def test_excludes_bench(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                Simulation(Path(d) / "bench" / "fake")
