"""Offline alignment tests. No SDK, network, fixtures or device calls."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client.execution import ExecutionConfig, ExecutionFault
from client.joint_alignment import check_joint_start, plan_joint_chunk, synchronize_joint_plan
from tests.test_execution import configuration


def config(**updates):
    params = configuration(stop_between_chunks=True, motion_thresholds_enabled=False,
                           execute_steps=50, max_first_step_delta_deg=1,
                           max_observation_age_s=2, gripper_clip_to_range=True)
    params.update(updates)
    return ExecutionConfig.from_mapping(params)


class JointAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.obs = np.zeros(56)
        self.obs[:7] = [2., 0., -10., -4., 2., 34.293, 7.]
        self.measured = self.obs.copy()
        self.actions = np.zeros((50, 13))
        self.actions[:, :7] = self.obs[:7] + np.arange(1, 51)[:, None] * .1
        self.actions[:, 7] = np.linspace(1, 117, 50)
        self.cfg = config()
        self.ages = dict(observation_age_s=.85, feedback_age_s=.006)

    def plan(self):
        return plan_joint_chunk(self.actions, self.obs, self.measured, self.cfg, **self.ages)

    def check(self, reference=None):
        return check_joint_start(self.actions, self.obs, self.measured, self.cfg,
                                 planned_start_deg=reference, **self.ages)

    def assert_refresh(self, reason):
        self.assertEqual(self.check(), reason)
        plan = self.plan()
        self.assertTrue(plan.requires_refresh)
        self.assertEqual(plan.reason, reason)
        self.assertEqual(plan.duration_s, 0)
        self.assertEqual(plan.joints_deg.shape, (0, 7))
        self.assertEqual(plan.waypoint_ticks.shape, (0,))

    def test_nominal_command_grid_preserves_all_absolute_points(self):
        self.measured[4] += .17
        original = self.actions.copy()
        plan = self.plan()
        self.assertFalse(plan.requires_refresh)
        self.assertIsNone(self.check(plan.joints_deg[0]))
        self.assertEqual(plan.duration_s, 1.67)
        self.assertEqual(plan.joints_deg.shape, (168, 7))
        np.testing.assert_array_equal(plan.joints_deg[0], self.measured[:7])
        np.testing.assert_array_equal(plan.waypoint_ticks, np.ceil(np.arange(1, 51)*100/30))
        np.testing.assert_array_equal(plan.joints_deg[plan.waypoint_ticks], original[:, :7])
        np.testing.assert_array_equal(self.actions, original)
        self.measured[0] += 1
        self.actions[:] = -4
        np.testing.assert_array_equal(plan.joints_deg[plan.waypoint_ticks], original[:, :7])
        self.assertEqual(plan.joints_deg[0, 0], self.obs[0])
        for data in (plan.joints_deg, plan.waypoint_ticks):
            with self.assertRaises(ValueError):
                data.setflags(write=True)

    def test_large_internal_step_and_reversal_are_stretched_not_skipped(self):
        self.cfg = config(execute_steps=4)
        self.actions[1:, 3] = [-11.238, -17.143, *([-12.] * 47)]
        self.actions[1:4, 5] = [33., 34., 12.]
        plan = self.plan()
        self.assertEqual(len(plan.waypoint_ticks), 4)
        self.assertGreater(plan.waypoint_ticks[2] - plan.waypoint_ticks[1], 19)
        np.testing.assert_array_equal(plan.joints_deg[plan.waypoint_ticks], self.actions[:4, :7])
        self.assertLessEqual(np.max(abs(np.diff(plan.joints_deg, axis=0))), .3 + 1e-12)
        # Every substep advances along its segment, including tiny axes.
        for start, stop in zip(np.r_[0, plan.waypoint_ticks[:-1]], plan.waypoint_ticks):
            line = np.linspace(plan.joints_deg[start], plan.joints_deg[stop], stop-start+1)
            np.testing.assert_allclose(plan.joints_deg[start:stop+1], line, atol=1e-12)

    def test_spacing_tighter_than_speed_and_unchanged_following_time(self):
        self.cfg = config(max_joint_step_deg=.05, execute_steps=3)
        self.actions[0, 0] = 2.79
        self.actions[1:, 0] = 2.79
        plan = self.plan()
        np.testing.assert_array_equal(plan.waypoint_ticks, [16, 19, 22])
        self.assertLessEqual(abs(np.diff(plan.joints_deg, axis=0)).max(), .05 + 1e-12)

    def test_sync_without_conflict_keeps_the_original_clock(self):
        self.actions[17, 2] -= 6.
        plan = self.plan()
        times = (tick / self.cfg.command_hz for tick in plan.waypoint_ticks)
        self.assertIs(synchronize_joint_plan(plan, times, self.cfg), plan)

    def test_sync_rounds_each_conflict_without_accumulating_tick_noise(self):
        self.actions[9, 4] += 7.
        plan = self.plan()
        requested = plan.waypoint_ticks / 100
        requested[3:] += .501
        requested[17:] += .99
        requested[44:] += .501
        merged = synchronize_joint_plan(plan, requested, self.cfg)
        expected = plan.waypoint_ticks.copy()
        expected[3:] += 51
        expected[17:] += 99
        expected[44:] += 51
        np.testing.assert_array_equal(merged.waypoint_ticks, expected)
        np.testing.assert_array_equal(merged.joints_deg[expected], self.actions[:, :7])
        self.assertTrue(np.all(merged.waypoint_ticks / 100 >= requested))
        self.assertLessEqual(abs(np.diff(merged.joints_deg, axis=0)).max(), .3 + 1e-12)
        self.assertEqual(merged.duration_s, expected[-1] / 100)

    def test_sync_never_rounds_a_fractional_call_short_to_catch_up(self):
        plan = self.plan()
        requested = .04 + np.arange(50) * 1.001
        merged = synchronize_joint_plan(plan, requested, self.cfg)
        self.assertEqual(merged.waypoint_ticks[0], 4)
        self.assertTrue(np.all(np.diff(merged.waypoint_ticks) >= 101))
        np.testing.assert_array_equal(merged.joints_deg[merged.waypoint_ticks], self.actions[:, :7])

    def test_sync_rejects_stale_or_invalid_schedules(self):
        self.cfg = config(execute_steps=3)
        plan = self.plan()
        for bad in [None, [.04], [0., .07, .10], [.04, .08, .10], [.04, .04, .07],
                    [.04, .07, np.inf], [.04, .07, 1e9]]:
            with self.subTest(offsets=bad), self.assertRaises(ExecutionFault):
                synchronize_joint_plan(plan, bad, self.cfg)
        times = plan.waypoint_ticks / 100
        with self.assertRaises(ExecutionFault):
            synchronize_joint_plan(plan, times, config(execute_steps=3, command_hz=200))
        with self.assertRaises(ExecutionFault):
            synchronize_joint_plan(plan, times, config(execute_steps=3, max_joint_speed_deg_s=1))
        self.obs[19] = 2.
        with self.assertRaises(ExecutionFault):
            synchronize_joint_plan(self.plan(), times, self.cfg)

    def test_real_case_block_six_snapshot_does_not_approach_obsolete_start(self):
        self.obs[24] = -50.63
        self.actions[0, 5] = 33.89994
        self.measured[5] = 14.952
        self.measured[24] = -6.96
        self.assert_refresh("observed_moving")
        self.obs[24] = 0
        self.assert_refresh("current_moving")
        self.measured[24] = 0
        self.assert_refresh("observation_drift")

    def test_first_target_far_from_observation_or_current_requires_refresh(self):
        self.actions[0, 0] += 1
        self.measured[0] += .5
        self.assert_refresh("observed_first_gap")
        self.actions[0, 0] = self.obs[0] + .9
        self.measured[0] = self.obs[0] - .2
        self.assert_refresh("current_first_gap")

    def test_first_tick_is_rechecked_after_planning(self):
        plan = self.plan()
        start = plan.joints_deg[0]
        self.measured[1] += .31
        self.assertIsNone(self.check())
        self.assertEqual(self.check(start), "planned_start_drift")
        self.measured[1] -= .02
        self.assertIsNone(self.check(start))
        self.measured[25] = .12
        self.assertEqual(self.check(start), "current_moving")
        with self.assertRaises(ExecutionFault):
            self.check(start[:6])

    def test_timing_independent_of_legacy_gate_switch(self):
        self.ages["feedback_age_s"] = .11
        self.assert_refresh("feedback_stale")
        self.ages.update(observation_age_s=2., feedback_age_s=.01)
        self.assert_refresh("observation_stale")
        for ages in [(-1., 0.), (.1, .2), (np.inf, 0.), (.8, np.nan), (True, 0.)]:
            self.ages.update(observation_age_s=ages[0], feedback_age_s=ages[1])
            with self.subTest(ages=ages), self.assertRaises(ExecutionFault):
                self.plan()

    def test_hard_checks_apply_to_entire_prediction_even_during_motion(self):
        self.cfg = config(execute_steps=1)
        self.obs[20] = 2.
        for index, value in [(0, 181.), (12, 1.), (4, np.nan)]:
            self.actions[-1, index] = value
            with self.subTest(index=index), self.assertRaises(ExecutionFault):
                self.plan()
            self.actions[-1, index] = 0.

    def test_raw_gate_failure_still_fails_in_legacy_guarded_config(self):
        self.cfg = config(motion_thresholds_enabled=True)
        self.actions[17, 1] += 3.
        with self.assertRaises(ExecutionFault):
            self.plan()

    def test_invalid_inputs_cannot_produce_a_partial_trajectory(self):
        self.measured[3] = 200.
        with self.assertRaises(ExecutionFault):
            self.plan()
        self.measured = self.obs.copy()
        self.obs[38] = np.nan
        with self.assertRaises(ExecutionFault):
            self.plan()
        self.obs = self.measured.copy()
        self.cfg = config(stop_between_chunks=False)
        with self.assertRaises(ExecutionFault):
            self.plan()
        self.cfg = config(max_joint_speed_deg_s=1e-14)
        with self.assertRaises(ExecutionFault):
            self.plan()
        self.cfg = config()
        self.actions = self.actions[:40, :]
        with self.assertRaises(ExecutionFault):
            self.plan()


if __name__ == "__main__":
    unittest.main()
