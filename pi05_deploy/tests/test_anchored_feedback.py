"""Synthetic feedback only. No camera, controller, network or SDK is needed."""
from copy import deepcopy
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np

from client import feedback_window as gate
from client.execution import ExecutionFault


class AnchoredFeedbackTests(TestCase):
    def setUp(self):
        self.rows = [NS(sequence=i+1, received_at_s=10+i/100,
                        raw_state=np.zeros(56, dtype=np.float32)) for i in range(401)]
        self.controller = NS(between_chunks_ready=True, gripper_inflight=False,
                             check_health=lambda: None)
        self.buffer = NS(history=lambda: self.rows[:])
        self.snapshot = deepcopy(self.rows[130])
        self.window = dict(index=3, ready_s=9.99, start_s=10., end_s=11.25,
                           first_sequence=1, last_sequence=126, required_duration_s=1.25)

    def verify(self, accepted, *, now=None, **options):
        events = []
        with mock.patch.object(gate.clock, 'monotonic',
                               return_value=self.rows[-1].received_at_s if now is None else now):
            def check():
                gate.verify_window(self.controller, self.buffer, self.window, self.snapshot,
                                   emit=events.append, phase='before_play', **options)
            if accepted:
                check()
            else:
                with self.assertRaises(ExecutionFault):
                    check()
        self.assertEqual(len(events), 1)
        self.assertIs(events[0]['accepted'], accepted)
        self.assertEqual(events[0]['limit_deg'], options.get('window_spread_deg', .010))
        if options.get('anchored'):
            self.assertEqual(events[0]['snapshot_limit_deg'], .010)
        return events[0]

    def before_capture(self, spread):
        return gate.quiet_window(self.rows[:126], after_s=9.99, now=11.25,
                                 duration_s=1.25, window_spread_deg=spread)

    def test_run_06_joint_six_spread_and_drift_with_run_07_window(self):
        # Reproduce the two logged magnitudes with synthetic extrema.
        spread, drift = .01099395751953125, .00799560546875
        self.rows[124].raw_state[5] = drift - spread
        self.rows[150].raw_state[5] = drift
        self.verify(False, anchored=True, window_spread_deg=.01)
        result = self.verify(True, anchored=True, window_spread_deg=.5)
        self.assertEqual(result['rolling_spreads_deg'][5], spread)
        self.assertEqual(result['snapshot_drift_deg'][5], drift)

    def test_half_degree_boundary_before_capture_and_at_verification(self):
        self.rows[80].raw_state[1] = -.5
        self.assertIsNone(self.before_capture(.01))
        self.assertIsNotNone(self.before_capture(.5))
        self.verify(True, anchored=True, window_spread_deg=.5)
        self.rows[80].raw_state[1] = -.501
        self.assertIsNone(self.before_capture(.5))
        self.verify(False, anchored=True, window_spread_deg=.5)

    def test_wider_window_keeps_independent_snapshot_limit(self):
        self.rows[160].raw_state[4] = .010
        self.verify(True, anchored=True, window_spread_deg=.5)
        self.rows[160].raw_state[4] = -.0101
        result = self.verify(False, anchored=True, window_spread_deg=.5)
        self.assertLess(result['rolling_spreads_deg'][4], .5)
        self.assertGreater(result['snapshot_drift_deg'][4], .010)

    def signed_float32_excursion(self, magnitude):
        for row in self.rows:
            row.raw_state[0] = 84.887
            row.raw_state[5] = -84.887
        self.snapshot = deepcopy(self.rows[130])
        self.rows[160].raw_state[0] = magnitude
        self.rows[160].raw_state[5] = -magnitude

    def test_exact_ten_millidegrees_retains_float32_evidence(self):
        self.signed_float32_excursion(84.877)
        self.rows[50].raw_state[55] = .0001  # Non-joint channels need no millidegree grid.
        result = self.verify(True, anchored=True, window_spread_deg=.5)
        raw = float(np.float32(84.887)) - float(np.float32(84.877))
        self.assertGreater(raw, .010)
        self.assertEqual(result['snapshot_drift_deg'], [raw, 0, 0, 0, 0, raw, 0])
        self.assertEqual(result['snapshot_drift_mdeg'], [10, 0, 0, 0, 0, 10, 0])
        self.assertEqual(result['snapshot_limit_mdeg'], 10)
        self.assertTrue(all(type(v) is int for v in result['snapshot_drift_mdeg']))
        self.assertNotIn('snapshot_drift_mdeg', self.verify(False, anchored=True))
        self.assertNotIn('snapshot_drift_mdeg', self.verify(False))

    def test_eleven_millidegrees_rejected_even_after_recovery(self):
        self.signed_float32_excursion(84.876)
        result = self.verify(False, anchored=True, window_spread_deg=.5)
        self.assertEqual(result['snapshot_drift_mdeg'], [11, 0, 0, 0, 0, 11, 0])
        self.assertGreater(result['snapshot_drift_deg'][5], .010)

    def test_off_grid_excursion_is_not_rounded_into_acceptance(self):
        for magnitude, accepted in [(84.87699, False), (84.87701, True)]:
            with self.subTest(magnitude=magnitude):
                self.signed_float32_excursion(magnitude)
                result = self.verify(accepted, anchored=True, window_spread_deg=.5)
                self.assertNotIn('snapshot_drift_mdeg', result)

    def test_off_grid_sample_on_another_joint_before_capture_disables_integer_check(self):
        self.signed_float32_excursion(84.877)
        self.rows[15].raw_state[6] = .0001
        result = self.verify(False, anchored=True, window_spread_deg=.5)
        self.assertNotIn('snapshot_drift_mdeg', result)
        self.assertGreater(result['snapshot_drift_deg'][0], .010)

    def test_wider_window_still_rejects_nonzero_speed(self):
        self.rows[90].raw_state[19] = -.001
        self.assertIsNone(self.before_capture(.5))
        self.rows[90].raw_state[19] = 0
        self.rows[148].raw_state[25] = .001
        self.verify(False, anchored=True, window_spread_deg=.5)

    def test_spread_selection_rejects_unsupported_values_and_unanchored_half_degree(self):
        for value in (0, .02, .499, .501, np.inf, np.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.before_capture(value)
                with self.assertRaises(ValueError):
                    self.verify(True, anchored=True, window_spread_deg=value)
        with self.assertRaises(ValueError):
            self.verify(True, window_spread_deg=.5)

    def test_verification_cannot_change_the_pre_capture_limit(self):
        self.window['window_spread_deg'] = .01
        with self.assertRaises(ValueError):
            self.verify(True, anchored=True, window_spread_deg=.5)
        self.window['window_spread_deg'] = .5
        self.verify(True, anchored=True, window_spread_deg=.5)

    def test_separated_extrema_like_run_05_only_pass_in_opt_in_mode(self):
        self.rows[5].raw_state[6] = .008
        self.rows[170].raw_state[6] = -.003
        self.rows = self.rows[:241]
        self.verify(False)  # Backwards-compatible default checks the full range.
        result = self.verify(True, anchored=True)
        self.assertAlmostEqual(result['combined_spreads_deg'][6], .011)
        self.assertAlmostEqual(result['rolling_spreads_deg'][6], .008)
        self.assertAlmostEqual(result['snapshot_drift_deg'][6], .003)

    def test_slow_drift_from_nonzero_snapshot_even_after_recovery(self):
        # Return to the initial reading before verification. No 1.25 s interval
        # spans the full excursion, so the frozen reference must catch it.
        for i, row in enumerate(self.rows):
            row.raw_state[0] = 5.0 + max(0, 135-abs(i-265)) * .0105 / 135
        self.snapshot = deepcopy(self.rows[130])
        result = self.verify(False, anchored=True)
        self.assertLess(result['rolling_spreads_deg'][0], .010)
        self.assertGreater(result['snapshot_drift_deg'][0], .010)

    def test_rolling_window_catches_opposite_peaks_across_snapshot(self):
        self.rows[124].raw_state[2] = -.006
        self.rows[132].raw_state[2] = .006
        result = self.verify(False, anchored=True)
        self.assertAlmostEqual(result['rolling_spreads_deg'][2], .012)
        self.assertAlmostEqual(result['snapshot_drift_deg'][2], .006)

    def test_recovered_spike_and_original_pre_capture_window(self):
        self.rows[160].raw_state[4] = .011
        self.verify(False, anchored=True)
        self.rows[100].raw_state[4] = -.011
        self.assertIsNone(gate.quiet_window(self.rows[:126], after_s=9.99, now=11.25,
                                            duration_s=1.25))

    def test_speed_gripper_and_invalid_readings_anywhere_in_history(self):
        for i in (50, 140, 390):
            for channel, value in [(19, .001), (25, -.001), (7, 1), (32, 1), (55, np.nan)]:
                with self.subTest(sample=i, channel=channel):
                    self.rows[i].raw_state[channel] = value
                    self.verify(False, anchored=True)
                    self.rows[i].raw_state[channel] = 0

    def test_frozen_sample_must_match_time_sequence_and_entire_state(self):
        self.snapshot.sequence += 1
        self.verify(False, anchored=True)
        self.snapshot = deepcopy(self.rows[130])
        self.snapshot.received_at_s += .001
        self.verify(False, anchored=True)
        self.snapshot = deepcopy(self.rows[130])
        self.snapshot.raw_state[55] = 1
        self.verify(False, anchored=True)
        self.snapshot = self.rows[125]  # Valid sample, but no newer than the window.
        self.verify(False, anchored=True)

    def test_stale_future_missing_or_truncated_feedback(self):
        self.verify(False, now=14.06, anchored=True)
        self.verify(False, now=13.99, anchored=True)
        self.rows[150].sequence += 1
        self.verify(False, anchored=True)
        self.rows[150].sequence -= 1
        self.rows.pop(0)
        self.verify(False, anchored=True)

    def test_time_gap_despite_continuous_sequence_numbers(self):
        for row in self.rows[155:]:
            row.received_at_s += .06
        self.verify(False, anchored=True)

    def test_controller_must_still_be_ready_and_gripper_idle(self):
        self.controller.gripper_inflight = True
        self.verify(False, anchored=True)
        self.controller.gripper_inflight = False
        self.controller.between_chunks_ready = False
        self.verify(False, anchored=True)

    def verify_record_only(self, accepted=True, **options):
        result = self.verify(accepted, anchored=True, window_spread_deg=.5,
                             record_angles_only=True, **options)
        self.assertIs(result['record_angles_only'], True)
        self.assertEqual(result['angle_check'], 'record_only')
        return result

    def test_record_only_preserves_run_08_drift_as_evidence(self):
        # Synthetic readings chosen to reproduce the logged J6 spread and drift.
        for row in self.rows:
            row.raw_state[5] = 84.887
        self.snapshot = deepcopy(self.rows[130])
        self.rows[119].raw_state[5] = 84.891
        self.rows[152].raw_state[5] = 84.823
        self.verify(False, anchored=True, window_spread_deg=.5)
        result = self.verify_record_only()
        self.assertEqual(result['rolling_spreads_deg'][5], .06800079345703125)
        self.assertEqual(result['snapshot_drift_deg'][5], .06400299072265625)
        self.assertEqual(result['snapshot_drift_mdeg'][5], 64)
        self.assertIs(result['would_exceed_spread'], False)
        self.assertIs(result['would_exceed_snapshot'], True)

    def test_record_only_pre_capture_window_retains_speed_and_duration_requirements(self):
        def observe(rows):
            return gate.quiet_window(rows, after_s=9.99, now=11.25, duration_s=1.25,
                                     window_spread_deg=.5, record_angles_only=True)
        self.rows[75].raw_state[6] = -.75
        self.assertIsNone(self.before_capture(.5))
        self.assertEqual(observe(self.rows[:126])['max_spread_deg'], .75)
        self.assertIsNone(observe(self.rows[1:126]))
        self.rows[75].raw_state[25] = .001
        self.assertIsNone(observe(self.rows[:126]))

    def test_record_only_reports_each_reference_limit_independently(self):
        self.signed_float32_excursion(84.877)
        result = self.verify_record_only()
        self.assertIs(result['would_exceed_spread'], False)
        self.assertIs(result['would_exceed_snapshot'], False)
        self.rows[75].raw_state[6] = -.75
        result = self.verify_record_only()
        self.assertIs(result['would_exceed_spread'], True)
        self.assertIs(result['would_exceed_snapshot'], False)
        self.rows[180].raw_state[1] = .625
        result = self.verify_record_only()
        self.assertIs(result['would_exceed_spread'], True)
        self.assertIs(result['would_exceed_snapshot'], True)

    def test_record_only_rejects_speed_gripper_and_invalid_feedback(self):
        self.rows[150].raw_state[4] = .6
        for channel, value in [(19, -.001), (25, .001), (7, 1), (32, -1), (0, np.nan)]:
            with self.subTest(channel=channel):
                self.rows[175].raw_state[channel] = value
                self.verify_record_only(False)
                self.rows[175].raw_state[channel] = 0
        self.controller.gripper_inflight = True
        self.verify_record_only(False)

    def test_record_only_rejects_mismatched_snapshot_and_broken_history(self):
        self.snapshot.raw_state[4] = .001
        self.verify_record_only(False)
        self.snapshot = deepcopy(self.rows[130])
        self.verify_record_only(False, now=14.06)
        self.rows[165].sequence += 1
        self.verify_record_only(False)
        self.rows[165].sequence -= 1
        for row in self.rows[150:]:
            row.received_at_s += .06
        self.verify_record_only(False)

    def test_record_only_requires_attended_window_and_anchored_verification(self):
        with self.assertRaises(ValueError):
            gate.quiet_window(self.rows[:126], after_s=9.99, now=11.25,
                              duration_s=1.25, window_spread_deg=.01, record_angles_only=True)
        with self.assertRaises(ValueError):
            self.verify(True, window_spread_deg=.5, record_angles_only=True)
        with self.assertRaises(ValueError):
            self.verify(True, anchored=True, window_spread_deg=.01, record_angles_only=True)
