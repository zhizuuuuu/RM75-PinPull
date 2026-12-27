"""Tiny synthetic archived traces, no controller imports or real bench data."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pinexp.rl_bridge.commands import replay_command_history


class CommandHistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bench = Path(tmp.name)
        self.path = self.bench / "raw" / "example" / "test_run_1"
        self.path.mkdir(parents=True)
        self.write("feedback_status", dict(
            schema="rm75-feedback-1", episode_id="example", synthetic=True, retained=5,
            columns_start_stop=dict(joint_position=[0, 7], plus_position=[7, 13]),
            clock="host perf_counter at callback entry, seconds"))
        self.write("completion", dict(failure=None, cleanup_errors=[], sdk_workers_stopped=True))
        self.write("logging_status", dict(dropped_events=0, writer_stopped=True, writer_error=None))
        self.times = dict(sequence=np.arange(1, 6), received_at_s=[1, 1.01, 1.02, 1.03, 1.04])
        state = np.ones((5, 56))
        state[:, 7] = [1, 2, 4, 3, 1]
        np.savez(self.path/"feedback.npz", **self.times, state=state)
        np.savez(self.path/"arm_modes.npz", **self.times, arm_mode=[0]*5)
        np.savez(self.path/"plus_status.npz", **self.times, dof_state=[2]*5,
                 online_code=[0]*5, dof_error=[0]*5, system=[0]*5)
        np.savez(self.path/"00000_actions.npz", actions=np.ones((2, 13)))
        self.commands()
        self.grip = dict(operation="command_gripper", call_id=11, entered_at_s=1.001,
                         returned_at_s=1.005, requested=4., mapped_target=4, sent=4, succeeded=True)
        self.events = [
            dict(event="gripper_command", monotonic_s=1.006, requested=4., sent=4),
            dict(event="chunk_complete", index=0, executed_steps=0,
                 coordination=dict(gripper_results=[dict(ack_s=1.007, settled_s=1.02,
                                                         model_step=0, target=4, actual=4)])),
            dict(event="arm_stop_requested", monotonic_s=1.03)]
        ticks = [dict(tick_id=i+1, feedback_sequence=i+1, command_attempted=True, command_returned=True,
                      joint_call_entered_at_s=stamp, joint_call_returned_at_s=stamp+.001,
                      post_command_condition_requested_at_s=stamp+.004)
                 for i, stamp in enumerate((1.002, 1.012))]
        self.timing = dict(ticks=ticks, counters={}, calls=[self.grip], active_calls=[], complete=True,
                           clock=dict(function="time.perf_counter", monotonic=True))

    def commands(self, stamps=(1.005, 1.015), sequences=(1, 2)):
        np.savez(self.path/"joint_commands.npz", returned_at_s=stamps, state_sequence=sequences,
                 target_joints_deg=np.full((len(stamps), 7), 2.), errors=0, overwritten=0)

    def write(self, name, data):
        (self.path/f"{name}.json").write_text(json.dumps(data), encoding="utf8")

    def read(self, **kwargs):
        self.write("control_timing", self.timing)
        (self.path/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in self.events),
                                             encoding="utf8")
        result = replay_command_history(self.bench, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def test_sdk_return_readback_and_ack_are_separate(self):
        result = self.read(detail=True)
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["joint_input_matches"], 2)
        first, last = result["joints"]
        self.assertEqual(first["target_deg"], [2] * 7)
        self.assertEqual(first["after"]["last_joints_deg"], [1] * 7)
        self.assertEqual(first["after"]["last_seq"], 2)
        self.assertEqual(last["after"]["last_seq"], 3)
        grip = result["last_gripper"]
        self.assertEqual([grip[k] for k in ("returned_at_s", "event_s", "ack_s", "settled_seq")],
                         [1.005, 1.006, 1.007, 3])
        self.assertEqual(grip["after"]["count"], 2)
        self.assertNotIn("success", result)
        self.assertNotIn("skill", result)

    def test_window_excludes_later_settlement_and_feedback(self):
        result = self.read(start_s=1.001, end_s=1.02)
        self.assertEqual(result["gripper_settled_matches"], 0)
        self.assertEqual(result["last_gripper"]["after"]["last_seq"], 2)
        self.assertIsNone(result["last_joint"]["after"])
        self.assertEqual(self.read(start_s=1.002)["gripper_calls"], 0)
        self.assertEqual(self.read(end_s=1.002)["joint_attempts"], 0)
        with self.assertRaises(ValueError):
            self.read(start_s=1.2, end_s=1.2)

    def test_stop_during_call_or_incomplete_log_prevents_association(self):
        self.events[-1]["monotonic_s"] = 1.003
        self.assertIsNone(self.read()["last_gripper"]["after"])
        self.events.pop()
        self.write("logging_status", dict(dropped_events=1, writer_stopped=True, writer_error=None))
        result = self.read()
        self.assertEqual(result["joint_with_later_reading"], 0)
        self.assertIsNone(result["last_gripper"]["after"])

    def test_ambiguous_target_and_future_state_never_join(self):
        self.commands((1.005, 1.0051, 1.015), (1, 1, 3))
        self.timing["ticks"][1]["feedback_sequence"] = 3
        result = self.read()
        self.assertEqual(result["joint_targets"], 1)
        self.assertEqual(result["joint_input_matches"], 0)
        self.assertIsNone(result["last_joint"]["input_seq"])
        self.commands(sequences=(1, 2))
        self.assertEqual(self.read()["joint_input_matches"], 1)

    def test_attempt_and_event_only_do_not_imply_return(self):
        self.timing["calls"] = []
        self.timing["ticks"][0]["command_returned"] = False
        result = self.read()
        self.assertEqual(result["joint_attempts"], 2)
        self.assertEqual(result["joint_returns"], 1)
        self.assertEqual(result["gripper_returns"], 0)
        self.assertGreater(len(result["issues"]), 0)

    def test_mixed_clock_or_multiple_runs_rejected(self):
        self.timing["clock"]["function"] = "time.time"
        with self.assertRaisesRegex(ValueError, "clocks"):
            self.read()
        self.path.with_name("other_run_2").mkdir()
        with self.assertRaisesRegex(ValueError, "one archived"):
            self.read()
