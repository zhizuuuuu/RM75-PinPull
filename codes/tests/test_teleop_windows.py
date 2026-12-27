"""Offline review windows. No device, SDK or trial data required."""
import unittest

from pinexp.rl_bridge.teleop_windows import analyze, row_index


def sample(n, pos, *, speed=0, code=0, joint=0):
    x = [0.]*56
    x[0], x[7], x[13], x[32], x[44] = joint, pos, 1, speed, 40
    return dict(seq=n, time_s=n*.011, state=x, packet_code=0, arm_mode=12,
                arm_errors={"err_len": 1, "err": ["0"]}, force_coordinate=0,
                joint_enabled=[True]*7, joint_errors=[0]*7, system=0,
                online_code=0, dof_error=0, dof_state=code)


def sequence():
    values = [1, 60, 80, 53, 18, 9, 7, 7, 7, 7, 7, 7, 4, 4, 4, 4, 4]
    return [sample(i, p, speed=int(0 < i < 6), code=2 if i >= 12 else 0,
                   joint=.2 if 6 <= i < 11 else .5 if i >= 11 else 0)
            for i, p in enumerate(values)]


def extract(rows, **kwargs):
    frames = {k: [dict(frame=i, capture=i+5, time_s=t) for i,t in enumerate(times)]
              for k, times in (("left", [.02, .111]), ("right", [.10]), ("hand", [.106, .12]))}
    return analyze(rows, 0, rows[-1]["time_s"], frames, **kwargs)


class TestTeleopWindows(unittest.TestCase):
    def test_flat_is_not_idle_or_contact(self):
        result = extract(sequence())
        w, = result["windows"]
        self.assertEqual(w["close_cross"]["seq"], 4)
        self.assertEqual(w["next_feedback"]["seq"], 5)
        self.assertEqual(w["flat_start"]["seq"], 6)
        self.assertEqual(w["flat_confirmed"]["seq"], 10)
        self.assertEqual(w["flat_confirmed"]["dof_state"], 0)
        self.assertEqual(w["idle_confirmed"]["seq"], 16)
        self.assertFalse(w["same_flat_to_idle"])
        self.assertNotIn("contact", w)
        self.assertNotIn("success", w)

    def test_asof_cameras_mask_old_and_future(self):
        w, = extract(sequence())["windows"]
        images = w["flat_confirmed"]["images"]
        self.assertIsNone(images["left"]["frame"])
        self.assertEqual(images["right"]["frame"], 0)
        self.assertEqual(images["hand"]["frame"], 0)
        self.assertEqual(w["clip"]["hand"]["last_frame"], 1)

    def test_motion_can_precede_confirmation(self):
        w, = extract(sequence())["windows"]
        small, large = w["joint_displacement"]
        self.assertEqual(small["from_cross"]["from_confirmation_ms"], -44)
        self.assertEqual(large["from_cross"]["feedback"]["seq"], 11)
        self.assertEqual(small["from_confirmation"]["elapsed_ms"], 11)

    def test_rejected_gap_missing_and_force_stop_block_pairing(self):
        for change in ("_rejected", "missing", "gap", "force_stop", "bad_joint"):
            with self.subTest(change):
                rows = sequence()
                if change == "_rejected":
                    rows[8] = dict(seq=8, time_s=.088, _rejected=True, diagnostic="4105")
                elif change == "missing":
                    del rows[8]
                elif change == "gap":
                    for r in rows[8:]:
                        r["time_s"] += .060
                elif change == "force_stop":
                    rows[8]["dof_state"] = 3
                else:
                    rows[8]["joint_enabled"][0] = False
                result = extract(rows)
                self.assertEqual(result["status"], "excluded_feedback")
                self.assertEqual(result["windows"], [])

    def test_zero_wrench_is_not_an_observation(self):
        rows = sequence()
        rows[10]["state"][13] = 0
        result = extract(rows)
        self.assertEqual(result["feedback"]["masked_wrench_seq"], [10])
        self.assertIsNone(result["windows"][0]["flat_confirmed"]["wrench"])

    def test_reopen_prevents_cross_attempt_settling(self):
        rows = sequence()
        rows[9]["state"][7] = 40
        result = extract(rows)
        first, second = result["windows"]
        self.assertIsNone(first["flat_confirmed"])
        self.assertLess(first["window_end_s"], second["open_cross"]["elapsed_s"])
        self.assertEqual(second["flat_confirmed"]["seq"], 16)
        index = list(row_index([dict(result, trial_id="a", kind="空载开合核对", target=None)]))
        self.assertEqual([r["attempt"] for r in index], [1, 2])
        self.assertFalse(any(r["eligible_for_rl"] for r in index))

    def test_speed_or_position_change_restarts_duration(self):
        for k in (7, 32):
            rows = sequence()
            rows[9]["state"][k] += 1
            w, = extract(rows)["windows"]
            self.assertEqual(w["flat_start"]["seq"], 12)
            self.assertEqual(w["flat_confirmed"]["seq"], 16)

    def test_unmarked_or_discarded_cannot_supply_a_window(self):
        self.assertEqual(extract(sequence(), discarded=True)["windows"], [])
        rows = sequence()
        rows[0]["state"][7] = 60
        self.assertEqual(extract(rows)["status"], "no_crossing")


if __name__ == "__main__":
    unittest.main()
