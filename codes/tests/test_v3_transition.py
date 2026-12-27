"""Offline controller and archive boundary tests. No SDK or site launcher."""
from dataclasses import make_dataclass
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from pinexp.v3.transition import CollectionBoundary, Transition, PROFILE, _check_end, load_candidate

BASE = Path(__file__).resolve().parents[1]/"work/offline/20261225-19-v3-transition"


def helper(name):
    spec = importlib.util.spec_from_file_location("v3_"+name, BASE/"checks"/(name+".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detector(phase="preclose"):
    return CollectionBoundary(episode_id="unit", synthetic=True, phase=phase,
                              min_open_counts=40, min_close_counts=30, max_gap_s=.05)


def block(targets, actual=1):
    plan = make_dataclass("Plan", ["joints_deg","waypoint_ticks","duration_s"])
    grip = make_dataclass("Grip", ["steps"])
    steps = [NS(target=t, send=True, key=True) for t in targets]
    return NS(cfg=NS(execute_steps=50, command_hz=100), grip=grip(steps), grip_actual=actual,
              snapshot=NS(sequence=1), plan=plan(np.zeros((101,7)), np.arange(2,101,2), 1.),
              grip_results=[], endpoint_feedback={})


class CutTests(unittest.TestCase):
    def test_unchanged_schedule_and_no_reuse(self):
        b = detector()
        s = block([101,101,95,85]+[1]*46)
        original = s.grip
        self.assertEqual(b.limit(s), 2)
        self.assertIs(s.grip, original)
        self.assertEqual(len(s.plan.joints_deg), 5)
        self.assertEqual(s.plan.waypoint_ticks.tolist(), [2,4])
        self.assertFalse(b.cut["confirmed_request"])
        with self.assertRaisesRegex(ValueError, "retired"):
            b.limit(s)
        with self.assertRaisesRegex(ValueError, "ownership"):
            b.proof()

    def test_start_of_next_block_never_sends_turn(self):
        b = detector()
        s = block([101]*50)
        self.assertEqual(b.limit(s), 50)
        s.grip_results = [dict(actual=101)]
        b.completed(s, {"sequence":30})
        with self.assertRaisesRegex(ValueError, "no prefix"):
            b.limit(block([90]*50, actual=101))
        self.assertEqual(b.cut["retained"], 0)
        self.assertFalse(b.finished)

    def test_no_phantom_close_on_merged_or_edge(self):
        for targets, count in (([101,41,41,1,1]+[200]*45, 4), ([101]*49+[1], 50)):
            b = detector("postclose")
            s = block(targets)
            self.assertEqual(b.limit(s), count)
            s.endpoint_feedback = dict(sequence=1)
            b.completed(s, {"sequence":10})
            self.assertFalse(b.cut["confirmed_request"])

    def test_endpoint_guard(self):
        def row(seq):
            return NS(sequence=seq, raw_state=np.zeros(56), received_at_s=seq*.01, arm_mode=0,
                      plus_status=NS(system=0, dof_error=0, online_code=0, dof_state=2))
        _check_end([row(1),row(2)], 0, .05)
        for field in (7, 19, 25, 32):
            mid = row(2)
            mid.raw_state[field] = 1
            with self.assertRaisesRegex(ValueError, "stationary"):
                _check_end([row(1),mid,row(3)], 0, .05)
        mid = row(2)
        mid.plus_status.dof_state = 3
        with self.assertRaisesRegex(ValueError, "protected"):
            _check_end([row(1),mid,row(3)], 0, .05)
        with self.assertRaisesRegex(ValueError, "gap"):
            _check_end([row(1),row(3)], 0, .05)

    def test_failed_capture_is_consumed(self):
        cfg = dict(phase="preclose", profile=PROFILE, source_ref="unit",
                   min_open_counts=40, min_close_counts=30, max_gap_s=.05)
        t = Transition("unit", cfg, synthetic=True)
        with self.assertRaisesRegex(ValueError, "no completed cut"):
            t.capture(NS(boundary=t.boundary), None, None, result={}, index=0,
                      limits={}, attendant=None, clock=None)
        self.assertTrue(t.consumed)
        self.assertEqual(t.record["stage"], "rejected")


class RoundTrip(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)/"synthetic"
        cls.report = helper("isolated").exercise(cls.root)
        cls.cases = {c["case"]:c for c in cls.report["cases"]}

    def test_both_inputs_read_only(self):
        self.assertEqual(self.report["actual_writes"], 0)
        for key, sent, n in (("preclose",[101],2), ("postclose",[101,1],3)):
            c = self.cases[key]
            path = self.root/c["path"]
            u = load_candidate(path, phase=key)
            self.assertEqual(c["sent"], sent)
            self.assertEqual(c["model_previews"], 0)
            self.assertEqual(u["remaining"].shape, (50-n,13))
            self.assertEqual(u["state56"][7], sent[-1])
            self.assertFalse(u["record"]["control_released"])
            self.assertFalse(u["record"]["eligible_for_rl"])
            self.assertIsNone(u["record"]["held"])
            self.assertEqual(set(u["frames"]), {"hand","left","right"})
            for a in (*u["frames"].values(), u["remaining"], u["reference"], u["state56"]):
                self.assertFalse(a.flags.writeable)
            self.assertLessEqual(max(u["frame_times_s"].values()), u["cutoff_s"])
            with self.assertRaises(ValueError):
                load_candidate(path, phase="postclose" if key=="preclose" else "preclose")

    def test_rejected_stale_camera_and_force(self):
        for key in ("stale","force"):
            c = self.cases[key]
            self.assertEqual(c["stage"], "rejected")
            with self.assertRaises(ValueError):
                load_candidate(self.root/c["path"], phase="postclose")
        self.assertEqual(self.cases["force"]["stop"], ["slow_stop"])

    def test_reject_changed_data(self):
        path = self.root/self.cases["preclose"]["path"]
        for filename in ("transition_input.npz","00000_actions.npz","joint_commands.npz","events.jsonl"):
            f = path/filename
            data = f.read_bytes()
            try:
                f.write_bytes(data+b"!")
                with self.assertRaisesRegex(ValueError, "changed file"):
                    load_candidate(path)
            finally:
                f.write_bytes(data)
        f = path/"transition.json"
        raw = f.read_bytes()
        try:
            d = json.loads(raw)
            d["cut"].update(retained=3, discarded=47)
            f.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, "boundary"):
                load_candidate(path)
        finally:
            f.write_bytes(raw)
