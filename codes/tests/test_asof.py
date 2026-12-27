"""Synthetic edge cases for offline review. No hardware imports."""
import math
import unittest
from pinexp.asof import causal_index, packet_ok


def packet(i, t):
    return dict(seq=i, time_s=t, state=[1.] * 56, arm_errors={"err_len":1, "err":["0"]},
                joint_errors=[0]*7, joint_enabled=[True]*7, packet_code=0, force_coordinate=0,
                online_code=0, system=0, dof_error=0, dof_state=2)


def cam(t):
    return [dict(frame=i, capture=i+10, time_s=v) for i,v in enumerate(t)]


def index(hand, fb, *, left=None, end=1, **kwargs):
    cams = dict(hand=cam(hand), left=cam(hand if left is None else left), right=cam(hand))
    return list(causal_index("pilot", 0, end, cams, fb, **kwargs))


class TestAsOf(unittest.TestCase):
    def test_no_pre_or_future(self):
        r = index([0,.04], [packet(1,-.01),packet(2,.025)], left=[-.005,.02,.041])
        self.assertIsNone(r[0]["feedback_seq"])
        self.assertIsNone(r[0]["left_frame"])
        self.assertEqual(r[1]["left_frame"],1)
        self.assertEqual(r[1]["feedback_seq"],2)
        self.assertTrue(r[1]["inputs_available"])

    def test_rejected_instantly_cancels_even_fresh_last_value(self):
        fault = dict(packet(2,.01),_rejected=True)
        r = index([0,.01,.02,.03],[packet(1,0),fault,packet(3,.03)])
        self.assertEqual([o["feedback_seq"] for o in r],[1,None,None,3])
        self.assertFalse(r[3]["wrench_history_valid"])

    def test_stale(self):
        r = index([.051],[packet(1,0)],left=[0])[0]
        self.assertFalse(r["inputs_available"])
        self.assertIsNone(r["left_frame"])
        self.assertIsNone(r["feedback_seq"])

    def test_zero_masks_only_wrench_and_its_history(self):
        ps = [packet(i,i/100) for i in range(81)]
        ps[20]["state"][13:19] = [0]*6
        rows = index([.2,.69,.72],ps)
        self.assertTrue(rows[0]["feedback_valid"])
        self.assertFalse(rows[0]["wrench_valid"])
        self.assertTrue(rows[1]["wrench_valid"])
        self.assertFalse(rows[1]["wrench_history_valid"])
        self.assertTrue(rows[2]["wrench_history_valid"])
        self.assertGreater(rows[2]["history_first_seq"],20)

    def test_no_crossing_gaps(self):
        ps = [packet(i,i/100) for i in range(71)]
        self.assertTrue(index([.7],ps)[0]["wrench_history_valid"])
        for part in (ps[:33]+ps[34:], ps[:33]+ps[49:]):
            self.assertFalse(index([.7],part)[0]["wrench_history_valid"])

    def test_cut(self):
        ps = [packet(i,i/100) for i in range(91)]
        ps[62]["arm_errors"]["err"] = ["4105"]
        r = index([.59,.60,.625,.89],ps)
        self.assertEqual(r[:2],index([.59,.60],ps[:61],end=.60))
        self.assertEqual(r[:3],index([.59,.60,.625],ps[:63],end=.625))
        self.assertIsNone(r[2]["feedback_seq"])

    def test_reject_unordered_or_duplicate(self):
        for fb in ([packet(1,0),packet(1,.1)],[packet(1,.1),packet(2,.1)],
                   [packet(1,.2),packet(2,.1)]):
            with self.assertRaises(ValueError):
                index([.12],fb)
        with self.assertRaises(ValueError):
            index([0,0],[])

    def test_invalid_native_state(self):
        for key, bad in (("state",[math.nan]*56),("state",[1]),("joint_enabled",[True]*6),
                         ("system",3),("dof_state",4),("packet_code",5),("error","reject")):
            self.assertFalse(packet_ok(dict(packet(1,0), **{key:bad})))

    def test_no_premature_decision_or_success_label(self):
        p = dict(packet(2,.2),dof_state=3,success=True)
        r = index([.2],[p])[0]
        self.assertTrue(r["feedback_valid"])
        self.assertNotIn("success",r)
        self.assertNotIn("action",r)
