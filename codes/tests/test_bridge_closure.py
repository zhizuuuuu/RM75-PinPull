"""Synthetic endpoints and optional archived negatives. No device imports."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from pinexp.rl_bridge.closure import ClosureTracker, packet, replay_history, verify_handoff

_BENCH = Path(__file__).resolve().parents[1] / "work" / "bench"


def _sample(i, pos, moving=False):
    return dict(seq=i + 1, time_s=i / 50, opening=pos, speed=int(moving),
                arm_mode=0, joint_still=True, system=0, online_code=0,
                dof_error=0, dof_state=0 if moving else 2)


def _tracker():
    return ClosureTracker(min_open_counts=40, min_close_counts=30, max_gap_s=.05)


def _gate():
    return dict(ready_s=.32, controller_ready_ref="toy/controller", closure_ref="toy/closure",
                visual_s=.30, ready=True, pending=False, protected=False,
                assisted=False, at_target=True)


def synthetic_proof():
    """Toy timeline for integration tests, in monotonic seconds since zero."""
    t = _tracker()
    t.feed(_sample(0, 1))
    t.ack(101, .01)
    for i, pos in enumerate([40, 80, 101, 101, 101, 101], 1):
        t.feed(_sample(i, pos, i < 3))
    t.ack(1, .13, final=True)
    for i, pos in enumerate([68, 24] + [1] * 8, 7):
        t.feed(_sample(i, pos, i < 9))
    return t.handoff(**_gate())


class ClosureTests(unittest.TestCase):
    @unittest.skipUnless((_BENCH / "20261218-34-sft-handoff").is_dir(), "archive unavailable")
    def test_archived_interruptions_and_idle_endpoint(self):
        rows = {r["trial"]: r for r in replay_history(_BENCH)}
        self.assertEqual(set(rows), {14, 25, 27, 33, 34})
        for row in rows.values():
            self.assertFalse(row["ready"] or row["eligible"])
            self.assertIsNone(row["closure_s"])
            self.assertIn("no_verified_dispatch", row["reasons"])
            self.assertIn("no_confirmed_decision_boundary", row["reasons"])
        self.assertEqual(rows[14]["drop"], 3)
        self.assertEqual(rows[25]["visited"], 0)
        self.assertEqual((rows[27]["visited"], rows[27]["sent"]), (100, 0))
        self.assertEqual(rows[33]["tracker"]["paired_acks"], 8)
        self.assertEqual(rows[34]["drop"], 0)

    def test_round_trip(self):
        p = json.loads(json.dumps(synthetic_proof(), allow_nan=False))
        self.assertEqual(verify_handoff(p), dict(
            closure_s=.18, ready_s=.32, closure_ref="toy/closure",
            controller_ready_ref="toy/controller"))

    def test_feedback_projection(self):
        raw = [0.] * 56
        raw[7], raw[32], raw[23] = 17, -4, 1
        state = SimpleNamespace(raw_state=raw, sequence=1, received_at_s=0., arm_mode=0,
                                plus_status=SimpleNamespace(system=0, online_code=0,
                                                            dof_error=0, dof_state=0))
        self.assertEqual(packet(state), dict(_sample(0, 17, True), speed=-4, joint_still=False))
        raw[23] = float("nan")
        with self.assertRaises(ValueError):
            packet(state)

    def test_ownership_and_online_visual_required(self):
        for k, v in (("pending", True), ("ready", False), ("assisted", True), ("protected", True),
                     ("pending", 0), ("at_target", None), ("closure_ref", " "),
                     ("controller_ready_ref", None), ("visual_s", .19), ("visual_s", .33),
                     ("ready_s", .4), ("ready_s", .31)):
            with self.subTest(k=k, v=v):
                proof = synthetic_proof()
                proof["gate"][k] = v
                with self.assertRaises(ValueError):
                    verify_handoff(proof)

    def test_fault_gap_or_reused_packet_disqualifies_even_if_later_idle(self):
        for k, v in (("system", 1), ("online_code", None), ("dof_error", 2),
                     ("dof_state", 3), ("arm_mode", 9), ("seq", 1),
                     ("speed", float("nan")), ("time_s", .001), ("time_s", .08)):
            with self.subTest(k=k):
                proof = synthetic_proof()
                proof["events"][2][k] = v
                with self.assertRaises(ValueError):
                    verify_handoff(proof)
        t = _tracker()
        with self.assertRaises(ValueError):
            t.feed(dict(_sample(0, 1), dof_state=3))
        with self.assertRaises(ValueError):
            t.feed(_sample(0, 1))

    def test_ack_or_unfinished_endpoint_never_proves_closure(self):
        for cut in (1, 2, 8, 9, 13, 14, 17):
            proof = synthetic_proof()
            del proof["events"][cut:]
            with self.assertRaises(ValueError):
                verify_handoff(proof)
        for i, changes in ((8, dict(final=False)), (8, dict(target=100)),
                           (1, dict(target=104)), (1, dict(final=True)),
                           (-2, dict(joint_still=False)), (-1, dict(arm_mode=5)),
                           (-1, dict(opening=2))):
            with self.subTest(i=i, changes=changes):
                proof = synthetic_proof()
                proof["events"][i].update(changes)
                with self.assertRaises(ValueError):
                    verify_handoff(proof)

    def test_travel_and_stability(self):
        for k, v in (("min_open_counts", 101), ("min_close_counts", 101), ("max_gap_s", .1),
                     ("min_close_counts", 3)):
            proof = synthetic_proof()
            proof["config"][k] = v
            with self.assertRaises(ValueError):
                verify_handoff(proof)
        proof = synthetic_proof()
        proof["events"][8]["target"] = 3
        self.assertEqual(verify_handoff(proof)["closure_s"], .18)
        for i in (9, 10):
            proof["events"][i].update(speed=0, dof_state=2)
        with self.assertRaises(ValueError):
            verify_handoff(proof)

    def test_reversal_inside_one_command_is_not_a_single_closure(self):
        proof = synthetic_proof()
        proof["events"][9]["opening"] = 1
        with self.assertRaisesRegex(ValueError, "reversal"):
            verify_handoff(proof)

    def test_intermediate_arrivals_and_one_shot_handoff(self):
        t = _tracker()
        t.feed(_sample(0, 1))
        for j, pos in enumerate((50, 101, 64, 10)):
            t.ack(pos, j / 10 + .01, final=j == 3)
            for i in range(1, 6):
                t.feed(_sample(j * 5 + i, pos))
        for i in range(21, 26):
            t.feed(_sample(i, 10))
        gate = dict(_gate(), visual_s=.48, ready_s=.50)
        self.assertEqual(verify_handoff(t.handoff(**gate))["closure_s"], .32)
        with self.assertRaises(ValueError):
            t.handoff(**gate)

    def test_reopening_before_terminal_command_and_external_stop_latch(self):
        t = _tracker()
        t.feed(_sample(0, 1))
        with self.assertRaisesRegex(ValueError, "reopening"):
            for j, pos in enumerate((101, 64, 98)):
                t.ack(pos, j / 10 + .01)
                for i in range(1, 6):
                    t.feed(_sample(j * 5 + i, pos))
        t = _tracker()
        t.stop("operator stop")
        with self.assertRaisesRegex(ValueError, "operator stop"):
            t.feed(_sample(0, 1))
