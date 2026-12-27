"""No hardware or installed SDK required."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from front_capture.kinematics import DemoBackend, Planner, RM75Backend
from pinexp.v3.geometry import _standard_fk


LIMITS = dict(joint_min_deg=[-180]*7, joint_max_deg=[180]*7)
# Right = flange -Y, up = -X, forward = +Z. Test fixture only.
AXES = [[0, -1, 0], [-1, 0, 0], [0, 0, 1]]


def state():
    s = np.zeros(56)
    s[7] = 120
    return s


def action(s, n=1):
    a = np.zeros((n, 13))
    a[:, :8] = s[:8]
    return a


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.s = state()
        self.b = DemoBackend()
        self.p = Planner(self.b, AXES, LIMITS)

    def test_same_flange_reference_for_manual_and_prediction(self):
        self.s[5] = 90
        # Actual pose points along a different direction from world X/Y.
        start = self.b.fk(self.s[:7])
        for mm in (5, 10, 50):
            for axis, direction in zip("XYZ", ("右左", "上下", "前后")):
                for sign, word in zip((1, -1), direction):
                    path = self.p.plan(self.s, "translate", axis, sign*mm)
                    self.assertEqual(path.shape, (mm, 7))
                    goal = self.b.fk(path[-1])
                    np.testing.assert_allclose(goal[:3, :3], start[:3, :3], atol=1e-10)
                    delta = np.linalg.solve(start, goal)[:3, 3]
                    expected = np.array(AXES)[:, "XYZ".index(axis)] * sign*mm/1000
                    np.testing.assert_allclose(delta, expected, atol=1e-10)
                    a = action(self.s, len(path))
                    a[:, :7] = path
                    self.assertEqual(self.p.describe(self.s, a), f"预测：{word}，夹爪保持")

    def test_wrist_turn_not_misread_as_translation(self):
        self.s[3:6] = [-35, 19, 82]
        for angle in (.002, -.005, .010):
            for i, axis in enumerate("XYZ"):
                path = self.p.plan(self.s, "rotate", axis, angle)
                relative = np.linalg.solve(self.b.fk(self.s[:7]), self.b.fk(path[-1]))
                np.testing.assert_allclose(relative[:3, 3], 0, atol=1e-10)
                self.assertAlmostEqual(relative[i, i], 1.)
                self.assertAlmostEqual(relative[(i+2)%3, (i+1)%3], np.sin(angle))
                a = action(self.s)
                a[0, :7] = path[-1]
                self.assertEqual(self.p.describe(self.s, a), "预测：仅转腕，夹爪保持")

    def test_initial_axes_used_even_after_turn(self):
        a = action(self.s, 2)
        a[:, 5] = 90
        a[-1, :3] = [-1, -1, 1]
        a[-1, 7] += 6
        self.assertEqual(self.p.describe(self.s, a), "预测：上右前并转腕，夹爪张开")

    def test_reversal_and_opening_deadband(self):
        a = action(self.s, 3)
        a[1, 1] = 1
        a[1:, 7] += 5
        self.assertEqual(self.p.describe(self.s, a), "预测：平移有折返，夹爪保持")
        a[1, 7] += 3
        a[2, 7] -= 3
        self.assertIn("开合有反向", self.p.describe(self.s, a))
        a[:, 7] = self.s[7]-6
        self.assertIn("夹爪闭合", self.p.describe(self.s, a))
        a[2, 1] = .9
        self.assertNotIn("折返", self.p.describe(self.s, a))

    def test_invalid_geometry_never_yields_a_candidate(self):
        for axes in (None, np.eye(2), np.zeros((3, 3)), np.eye(3)*2):
            with self.assertRaises(ValueError):
                Planner(self.b, axes, LIMITS)
        for kind, axis, step in (("rotate", "Y", 5), ("translate", "B", 5),
                                 ("translate", "X", 12), ("translate", "Y", float("nan")),
                                 ("translate", "X", -1), ("rotate", "Y", True)):
            with self.assertRaises(ValueError):
                self.p.plan(self.s, kind, axis, step)
        for actions in (np.zeros((0, 13)), np.zeros((51, 13)), np.ones((50, 13)),
                        np.full((2, 13), np.nan), np.ones((50, 8))):
            with self.assertRaises(ValueError):
                self.p.describe(self.s, actions)
        self.s[1] = -179.9
        with self.assertRaisesRegex(ValueError, "限位"):
            self.p.plan(self.s, "translate", "X", 5)

    def test_no_branch_switch_or_bad_fk(self):
        for delta, error in ((.1, "正解"), (20, "跳变"), (float("inf"), "无效")):
            with patch.object(self.b, "ik", return_value=np.full(7, delta)):
                with self.assertRaisesRegex(ValueError, error):
                    self.p.plan(self.s, "translate", "Z", 5)

    def test_subdivision_respects_lower_step_limit(self):
        p = Planner(self.b, AXES, dict(LIMITS, max_joint_step_deg=.11))
        path = p.plan(self.s, "translate", "Z", -5)
        self.assertEqual(path.shape, (10, 7))
        np.testing.assert_allclose(np.diff(path[:, 2], prepend=0), -.1)

    def test_local_ik_with_independent_synthetic_fk(self):
        # Exercise the local solver using a synthetic arm and no SDK binary.
        dh = dict(d=[.24, 0, .26, 0, .21, 0, .18], a=[0]*7,
                  alpha=[-90, 90, -90, 90, -90, 90, 0], offset=[0]*7)
        with patch("front_capture.kinematics.OfflineRM75") as sdk:
            sdk.return_value.dh = dh
            sdk.return_value.fk.side_effect = lambda q: _standard_fk(q, tuple(dh.values()))
            p = Planner(RM75Backend(dh), AXES, LIMITS)
            self.s[:7] = [5, 67, -2, -65, -22, -2, -84]
            for kind, step in (("translate", -5), ("rotate", .005)):
                for axis in "XYZ":
                    path = p.plan(self.s, kind, axis, step)
                    self.assertLessEqual(np.max(np.abs(np.diff(
                        np.vstack([self.s[:7], path]), axis=0))), 1.)
            self.assertGreater(sdk.return_value.fk.call_count, 20)
