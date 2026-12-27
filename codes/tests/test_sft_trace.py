"""Only synthetic archived sessions. No device, service, or camera required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pinexp.sft_trace import trace_session


class TraceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.write("completion", failure=None, cleanup_errors=[], sdk_workers_stopped=True)
        self.write("logging_status", dropped_events=0, writer_stopped=True, writer_error=None)
        self.write("feedback_status", episode_id="demo", invalid_callback_count=0, retained=4)
        self.write("control_timing", calls=[], active_calls=[], complete=True)
        self.write_events([])
        self.points(0, [1, 4, 10])
        seq = np.arange(1, 5)
        self.time = dict(sequence=seq, received_at_s=np.array([.5, .51, .52, .53]))
        self.state = np.ones((4, 56))
        self.state[:, 7] = [1, 2, 4, 3]
        self.signals()
        np.savez(self.d/"arm_modes.npz", **self.time, arm_mode=[0, 0, 5, 0])
        np.savez(self.d/"plus_status.npz", **self.time, dof_state=[2, 0, 2, 2],
                 online_code=[0]*4, dof_error=[0]*4, system=[0]*4)

    def signals(self):
        np.savez(self.d/"feedback.npz", **self.time, state=self.state)

    def write(self, name, **payload):
        (self.d/f"{name}.json").write_text(json.dumps(payload), encoding="utf8")

    def write_events(self, records):
        (self.d/"events.jsonl").write_text("".join(json.dumps(e)+"\n" for e in records),
                                            encoding="utf8")

    def points(self, block, targets):
        a = np.zeros((len(targets),13))
        a[:,7] = targets
        np.savez(self.d/f"{block:05}_actions.npz", actions=a)

    def read(self):
        r = trace_session(self.d)
        json.dumps(r, allow_nan=False)
        return r

    @staticmethod
    def step(j, target, t=.5):
        return dict(event="model_action", model_step=j, gripper_target=target,
                    monotonic_s=t, target_joints_deg=[0.]*7)

    @staticmethod
    def call():
        return dict(call_id=1, entered_at_s=.501, returned_at_s=.505, operation="command_gripper",
                    requested=4., mapped_target=4, sent=4, succeeded=True)

    @staticmethod
    def log():
        return dict(event="gripper_command", monotonic_s=.506, requested=4., sent=4)

    def test_zero_command_session(self):
        self.write_events([dict(event="stop")])
        self.write("completion", failure="preflight rejected")
        r = self.read()
        self.assertEqual([v["visited"] for v in r["steps"]], [False]*3)
        self.assertEqual(r["calls"],[])
        self.assertFalse(r["summary"]["complete"])
        self.assertEqual(r["summary"]["stop_reason"], "preflight rejected")
        self.assertIsNone(r["summary"]["sent_peak"])

    def test_full_block_and_settlement_only(self):
        self.write("control_timing", calls=[self.call()])
        result = dict(model_step=1,target=4,ack_s=.507,settled_s=.52,actual=4.)
        self.write_events([self.step(0,1),self.step(1,4,.501),self.log(),self.step(2,10,.53),
                           dict(event="chunk_complete",index=0,executed_steps=3,
                                coordination=dict(gripper_results=[result]))])
        before = {f.name:f.read_bytes() for f in self.d.iterdir()}
        r = self.read()
        self.assertEqual(before,{f.name:f.read_bytes() for f in self.d.iterdir()})
        self.assertEqual(r["issues"],[])
        self.assertTrue(r["summary"]["complete"])
        self.assertEqual(r["summary"]["visited_points"],3)
        self.assertEqual(r["summary"]["unknown_points"],0)
        self.assertIsNone(r["summary"]["unvisited_peak"])
        call, = r["calls"]
        self.assertEqual([call[k] for k in ("prior_readout","entered_at_s","returned_at_s",
                                          "event_s","ack_s","settled_s","settled_seq")],
                         [1,.501,.505,.506,.507,.52,3])
        self.assertNotIn("grasp_success",r["summary"])
        self.assertNotIn("closure_s",call)

    def test_short_prefix_and_partial_next_block(self):
        self.points(1, [18,42,59])
        self.write_events([self.step(0,1),self.step(1,4,.51),
                           dict(event="chunk_complete",index=0,executed_steps=2),
                           self.step(0,18,.52),dict(event="operator_stop", monotonic_s=.53)])
        r = self.read()
        self.assertEqual([v["visited"] for v in r["steps"]],[True,True,False,True,False,False])
        self.assertEqual(r["summary"]["visited_peak"],18)
        self.assertEqual(r["summary"]["unvisited_peak"],59)
        self.assertEqual(r["summary"]["operator_stop_s"],.53)
        self.assertFalse(r["summary"]["complete"])

    def test_controller_return_missing(self):
        call = self.call()
        for k in ("returned_at_s","succeeded","sent"):
            del call[k]
        self.write("control_timing",complete=False,active_calls=[call],calls=[])
        self.write_events([self.step(0,1),self.step(1,4,.501)])
        self.write("completion", failure="missing reply")
        r = self.read()
        self.assertEqual(r["summary"]["sent_count"],0)
        self.assertEqual(r["summary"]["pending_count"],1)
        c, = r["calls"]
        self.assertEqual(c["ack_status"],"no_return")
        self.assertIsNone(c["ack_s"])
        self.assertIsNone(c["settled_s"])
        self.assertIsNone(c["after_count"])

    def test_cancel_and_error_are_not_ack(self):
        for cancelled in (True,False):
            call = dict(self.call(),succeeded=False,error="abort",cancelled_before_call=cancelled)
            self.write("control_timing",calls=[call])
            r = self.read()
            self.assertEqual(r["summary"]["sent_count"],0)
            self.assertEqual(r["calls"][0]["ack_status"],"cancelled" if cancelled else "error")

    def test_event_alone_does_not_supply_call_time(self):
        (self.d/"control_timing.json").unlink()
        self.write_events([self.log()])
        c, = self.read()["calls"]
        self.assertEqual(c["ack_status"],"event_only")
        self.assertEqual(c["event_s"],.506)
        self.assertIsNone(c["entered_at_s"])
        self.assertIsNone(c["returned_at_s"])

    def test_feedback_at_stop_not_attributed_to_call(self):
        self.write("control_timing",calls=[self.call()])
        for stop,n in ((.503,0),(.52,1),(.53,2)):
            self.write_events([self.log(),dict(event="arm_stop_requested",monotonic_s=stop)])
            c, = self.read()["calls"]
            self.assertEqual(c["after_count"],n)
            self.assertIsNone(c["settled_s"])

    def test_no_stale_or_future_input(self):
        for t in (.49,.61):
            self.write("control_timing",calls=[dict(self.call(),entered_at_s=t,returned_at_s=t+.001)])
            c, = self.read()["calls"]
            self.assertIsNone(c["prior_readout"])
            self.assertIsNone(c["prior_seq"])

    def test_defective_wrench_and_missing_status(self):
        self.state[1,13:19] = 0
        self.state[2,15] = np.nan
        self.signals()
        (self.d/"arm_modes.npz").unlink()
        np.savez(self.d/"plus_status.npz",**dict(self.time,sequence=[2,3,4,5]),
                 dof_state=[0,0,0,0],online_code=[0]*4,dof_error=[0]*4,system=[0]*4)
        self.write("feedback_status",invalid_callback_count=10,error="mode rejected")
        r = self.read()
        self.assertEqual(r["summary"]["force_invalid_count"],2)
        self.assertEqual(r["summary"]["force_zero_count"],1)
        self.assertEqual(r["summary"]["feedback_invalid_count"],10)
        self.assertEqual(r["summary"]["feedback_error"],"mode rejected")
        self.assertIsNone(r["feedback"][1]["dof_state"])
        self.assertIsNone(r["feedback"][1]["arm_mode"])
        self.assertEqual(r["feedback"][1]["opening"],2)
        self.assertIsNone(r["feedback"][2]["fz"])
        self.assertEqual(r["summary"]["fz_min"],1)

    def test_mismatch_is_unknown(self):
        self.write_events([self.step(0,9),self.step(1,4,.51)])
        self.assertEqual(self.read()["summary"]["unknown_points"],3)
        self.write_events([self.step(0,1),self.step(2,10,.51)])
        self.assertEqual(self.read()["summary"]["unknown_points"],3)

    def test_incomplete_events_do_not_label_unexecuted(self):
        self.write_events([self.step(0,1)])
        self.write("logging_status",dropped_events=2,writer_stopped=True,writer_error=None)
        r = self.read()
        self.assertFalse(r["summary"]["log_complete"])
        self.assertEqual([v["visited"] for v in r["steps"]],[None]*3)
        self.assertEqual(r["summary"]["model_action_count"],1)
        self.assertEqual(r["summary"]["unvisited_points"],0)

    def test_missing_corrupt_inputs_stay_unknown(self):
        for f in ("feedback.npz","events.jsonl","completion.json","00000_actions.npz"):
            (self.d/f).write_bytes(b"broken")
        r = self.read()
        self.assertEqual(r["feedback"],[])
        self.assertEqual(r["steps"],[])
        self.assertFalse(r["summary"]["complete"])
        self.assertIsNone(r["summary"]["feedback_peak"])
        self.assertGreater(len(r["issues"]),3)
