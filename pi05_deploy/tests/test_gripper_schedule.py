"""Pure scheduling tests; neither a robot SDK nor archived files are required."""
from itertools import product
import unittest

import numpy as np

from client.gripper_schedule import plan_gripper


def schedule(positions, **kwargs):
    options = dict(initial_position=1, model_hz=30, call_duration_s=1.)
    return plan_gripper(positions, **{**options, **kwargs})


class GripperScheduleTests(unittest.TestCase):
    def test_raw_mapping_matches_adapter_then_deduplicates(self):
        raw = np.array([-.7, .6, 1.4, 2.5, 3.5, 1002.1], dtype=np.float32)
        plan = schedule(raw, call_duration_s=.01)
        self.assertEqual([s.target for s in plan.steps], [1, 1, 1, 2, 4, 1000])
        self.assertEqual([s.index for s in plan.commands], [3, 4, 5])
        self.assertEqual([s.raw for s in plan.steps], raw.tolist())
        self.assertEqual(plan.stretch_s, 0.)
        raw[:] = 0.
        self.assertEqual(plan.steps[-1].target, 1000)

    def test_first_target_uses_feedback_not_previous_command(self):
        at_target = schedule([29] * 50, initial_position=29)
        self.assertEqual(at_target.commands, ())
        self.assertFalse(any(s.key for s in at_target.steps))
        self.assertAlmostEqual(at_target.duration_s, 50 / 30)
        missed_target = schedule([29] * 50, initial_position=17)
        self.assertEqual(missed_target.first_delta, 12.)
        self.assertEqual([s.index for s in missed_target.commands], [0])
        self.assertTrue(missed_target.steps[0].key)
        closed = schedule([0.], initial_position=0)
        self.assertEqual(closed.first_delta, 1.)
        self.assertEqual(closed.commands[0].target, 1)

    def test_keep_first_frame_of_each_plateau_and_direction_change(self):
        plan = schedule([1, 1, 3, 3, 2, 3, 3, 1, 1])
        self.assertEqual([s.index for s in plan.commands], [2, 4, 5, 7])
        self.assertTrue(all(s.key for s in plan.commands))
        self.assertEqual(plan.commands[0].at_s, 2 / 30)
        self.assertAlmostEqual(plan.duration_s, 2 / 30 + 4)
        self.assertEqual(plan.commands[-1].target, 1)

    def test_monotone_segments_have_separate_limits(self):
        # The large opening step cannot justify skipping the closing ramp.
        plan = schedule([1, 20, 19, 18, 17, 18, 21])
        self.assertEqual([s.target for s in plan.commands], [20, 19, 18, 17, 18, 21])
        self.assertTrue(all(s.key for s in plan.commands))
        compressed = schedule([1, 20, 19, 18, 17, 18, 21], preserve_delta=False)
        self.assertEqual([s.target for s in compressed.commands], [20, 17, 21])
        self.assertLess(compressed.duration_s, plan.duration_s)

    def test_optional_points_use_only_free_slots(self):
        plan = schedule([1, 2, 3, 4, 5, 6, 7, 14], model_hz=1, call_duration_s=2.)
        self.assertEqual([s.index for s in plan.commands], [1, 3, 6, 7])
        self.assertEqual([s.index for s in plan.commands if s.key], [6, 7])
        self.assertEqual([s.at_s for s in plan.commands], [1., 3., 6., 8.])
        self.assertEqual(plan.duration_s, 10.)

    def test_joint_times_and_stretch_are_carried_to_all_remaining_waypoints(self):
        times = np.array([.04, .23, .4, .7, 1.3, 2.2])
        plan = schedule([1, 2, 5, 4, 1, 2], initial_position=0,
                        waypoint_times_s=times, call_duration_s=.5)
        for step, due in zip(plan.steps, times):
            self.assertGreaterEqual(step.at_s, due)
        for index in range(1, len(times)):
            self.assertGreaterEqual(plan.steps[index].at_s - plan.steps[index-1].at_s,
                                    times[index] - times[index-1] - 1e-12)
        self.assertGreater(plan.stretch_s, 0.)
        self.assertAlmostEqual(plan.duration_s, plan.commands[-1].at_s + .5)
        self.assertAlmostEqual(plan.stretch_s, plan.duration_s - times[-1] - 1/30)

    def test_block_11_timing_cannot_be_recovered_at_one_second_per_call(self):
        # The 50 mapped positions of 2026-12-18 trial 14, block 11.
        model = [5, 5, 5, 5, 5, 4, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 4,
                 4, 4, 6, 6, 7, 14, 14, 16, 25, 28, 29, 45, 48, 53, 64, 68, 73,
                 84, 86, 92, 100, 100, 103, 111, 110, 113, 115, 116, 117, 117]
        plan = schedule(model, initial_position=8)
        sparse = schedule(model, initial_position=8, preserve_delta=False)
        self.assertEqual(plan.first_delta, -3)
        self.assertEqual(plan.commands[-1].index, 48)
        self.assertEqual(plan.commands[-1].target, 117)
        self.assertEqual(plan.duration_s, 17.)
        self.assertEqual(sparse.duration_s, 7.)
        self.assertEqual(max(abs(np.diff([s.target for s in plan.commands]))), 16)
        self.assertEqual(max(abs(np.diff([s.target for s in sparse.commands]))), 108)
        fast = schedule(model, initial_position=8, call_duration_s=.01)
        self.assertEqual(fast.stretch_s, 0.)
        self.assertEqual([s.index for s in fast.commands],
                         [i for i, v in enumerate(model) if not i or model[i-1] != v])

    def test_exhaustive_short_sequences_never_send_early_or_lose_turns(self):
        for positions in product([1, 2, 4, 7], repeat=5):
            plan = schedule(positions, model_hz=8, call_duration_s=.25)
            self.assertTrue(all(s.at_s >= s.index / 8 for s in plan.steps))
            self.assertTrue(all(s.send for s in plan.steps if s.key))
            self.assertTrue(all(b.at_s >= a.at_s + .25
                                for a, b in zip(plan.commands, plan.commands[1:])))
            self.assertGreaterEqual(plan.duration_s, plan.steps[-1].at_s + 1 / 8)
            if plan.commands:
                self.assertGreaterEqual(plan.duration_s, plan.commands[-1].at_s + .25)
                self.assertEqual(plan.commands[-1].target, positions[-1])
            # Treat the initial point as anchored, whether measured or sent.
            anchors = {0, *(s.index for s in plan.commands if s.key)}
            turns = [0]
            direction = 0
            changed_at = 0
            for i, change in enumerate(np.diff(positions), 1):
                if change:
                    if change * direction < 0:
                        turns.append(changed_at)
                    direction = change
                    changed_at = i
            turns.append(changed_at)
            self.assertTrue(set(turns) <= anchors)
            for a, b in zip(turns, turns[1:]):
                if a == b:
                    continue
                limit = max(abs(np.diff(positions[a:b+1])))
                actual = [positions[a]] + [s.target for s in plan.commands if a < s.index <= b]
                self.assertLessEqual(max(abs(np.diff(actual))), limit)

    def test_invalid_inputs_rejected_before_scheduling(self):
        for positions in ([], [1] * 51, [True], [np.bool_(False)], [[1]], [float('nan')],
                          [float('inf')], ['1'], 1):
            with self.subTest(positions=positions), self.assertRaises(ValueError):
                schedule(positions)
        for options in (dict(initial_position=-1), dict(initial_position=1001),
                        dict(initial_position=float('nan')), dict(call_duration_s=0.),
                        dict(call_duration_s=float('inf')), dict(model_hz=False),
                        dict(model_hz=-1), dict(gripper_min=0), dict(gripper_max=1001),
                        dict(gripper_min=2.2), dict(gripper_min=10, gripper_max=10),
                        dict(clip_to_range=0), dict(preserve_delta='yes'),
                        dict(clip_to_range=False, gripper_min=2)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                schedule([1, 2], **options)
        for times in ([], [0], [0, 0], [.1, .01], [-1, 2], [0, np.nan], [0, 1, 2]):
            with self.subTest(times=times), self.assertRaises(ValueError):
                schedule([1, 2], waypoint_times_s=times)


if __name__ == '__main__':
    unittest.main()
