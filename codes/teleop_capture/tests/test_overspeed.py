"""No hardware. Feed a synthetic UDP callback and inspect every mock command."""
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import time
import unittest
from unittest.mock import patch

from test_telemetry import CFG, packet
from test_feedback_worker import FeedbackWorker, Sticky, occupy
from test_session import make_session, session
import overspeed as o
import telemetry


class MockArm:
    def __init__(self, sim):
        self.sim = sim
        self.calls = 0
        self.errors = o.ALARM
        self.joints = [0]*7
        self.trajectory = 0
        self.response = 0
        self.recover = True
        self.during_check = None

    def rm_get_arm_current_trajectory(self):
        return dict(return_code=0, trajectory_type=self.trajectory)

    def rm_get_arm_all_state(self):
        return 0, dict(err=self.errors, joint_err_code=self.joints, joint_en_flag=[1]*7)

    def rm_get_current_arm_state(self):
        if self.during_check:
            self.during_check()
        return 0, dict(err=self.errors)

    def rm_clear_system_err(self):
        self.calls += 1
        if self.recover:
            self.errors = o.NORMAL[0]
            self.sim.feed(error=self.errors, count=24)
        return self.response


class TestClearing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.clock = 1000.
        clock = NS(perf_counter=lambda: self.clock, sleep=self.add_time)
        for module in (o, telemetry):
            ctx = patch.object(module, "time", clock)
            ctx.start()
            self.addCleanup(ctx.stop)
        self.device = telemetry.Telemetry(CFG, Path(tmp.name))
        self.device._active = True
        self.arm = self.device._robot = MockArm(self)
        self.feed(count=55)
        self.token = self.offer()
        self.assertEqual(self.token,1)

    def add_time(self, delta):
        self.clock += delta

    def offer(self):
        return self.device.summary()["clear_offer"]

    def feed(self, error=o.ALARM, count=1, mode=0, joint=0, speed=0, claw=0, enabled=True):
        p = packet()
        p.err.to_dict = lambda: error
        p.arm_current_status = mode
        p.joint_status.joint_err_code[2] = joint
        p.joint_status.joint_en_flag[2] = enabled
        p.joint_status.joint_speed = [speed]*7
        p.plus_state_info.speed[0] = claw
        for _ in range(count):
            self.add_time(.01)
            self.device._receive(p)

    def clear(self):
        return self.device.clear_4105(self.token, self.clock + .7)

    def test_normal_then_reappears_no_retry(self):
        self.assertIsNone(self.device.latest())
        self.assertEqual(self.device.summary()["invalid_count"],55)
        a = self.clear()
        self.assertTrue(a["ok"], a)
        self.assertEqual(a["before"],o.ALARM)
        self.assertIn(a["after"],o.NORMAL)
        self.assertTrue(self.device.latest())
        self.feed(count=60)
        self.assertIsNone(self.offer())
        self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,1)

    def test_udp_conditions_and_new_window_cannot_reuse_hold(self):
        for bad in (dict(mode=9),dict(mode=12),dict(mode=11),dict(mode=1),
                    dict(speed=0.12),dict(speed=float("nan")),dict(claw=1),dict(joint=2),
                    dict(enabled=False),dict(error={"err_len":2,"err":["4105","4109"]}),
                    dict(error={"err_len":1,"err":["4103"]}),dict(error=o.NORMAL[0])):
            self.feed(**bad)
            self.assertIsNone(self.offer(),bad)
            self.feed(count=55)
            self.assertIsNotNone(self.offer(),bad)
            self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,0)

    def test_stale_data_and_expired_request(self):
        self.assertFalse(self.device.clear_4105(self.token,self.clock-.01)["sent"])
        self.add_time(.11)
        self.assertIsNone(self.offer())
        self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,0)

    def test_live_check_changes(self):
        self.arm.during_check = lambda:self.feed(mode=12)
        self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,0)

    def test_tcp_rejects_conflicts(self):
        self.arm.trajectory = 1
        self.assertFalse(self.clear()["sent"])
        self.arm.trajectory = 0
        self.arm.joints[0] = 4
        self.assertFalse(self.clear()["sent"])
        self.arm.joints[0] = 0
        for err in (o.NORMAL[0], {"err_len":2,"err":["4105","4106"]}, {}):
            self.arm.errors = err
            self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,0)

    def test_timeout_no_retry_even_if_udp_recovers(self):
        self.arm.response=-2
        self.assertFalse(self.clear()["ok"])
        self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,1)

    def test_no_valid_feedback_after_success_rc(self):
        self.arm.recover=False
        result=self.clear()
        self.assertTrue(result["sent"])
        self.assertFalse(result["ok"])
        self.assertFalse(self.clear()["sent"])
        self.assertEqual(self.arm.calls,1)

    def test_new_tcp_fault_after_ack(self):
        orig=self.arm.rm_clear_system_err
        def fail():
            rc=orig()
            self.arm.errors=dict(err_len=1,err=["4109"])
            return rc
        self.arm.rm_clear_system_err=fail
        self.assertFalse(self.clear()["ok"])
        self.assertEqual(self.arm.calls,1)


class LocalReceiver(Sticky):
    def clear_4105(self, token, deadline):
        return dict(sent=True,ok=True,message="test",token=token)


class TestRouting(unittest.TestCase):
    def test_session_cannot_request_after_start_or_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            s=make_session(session.TYPES[1],"左上","正右",root=Path(tmp))
            self.assertFalse(s.request_clear(123))
            s.data["status"]="preroll"
            self.assertTrue(s.request_clear(123))
            self.assertFalse(s.request_clear(123))
            s.request_start()
            self.assertFalse(s.pending_start.is_set())
            s.request_end()
            s._process_clear(lambda kind,payload:self.assertFalse(payload["sent"]))
            self.assertFalse(s.request_clear(123))

    def test_worker_preroll_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with occupy(0) as sock:
                port=sock.getsockname()[1]
            worker=FeedbackWorker(dict(push_port=port),root,factory=LocalReceiver)
            try:
                worker.connect()
                for status in ("opening","preroll","recording","saving","saved"):
                    session.save(root/"record.json",dict(status=status,trial_id=root.name,start_s=None,end_s=None))
                    response=worker.clear_4105(123,time.perf_counter()+.5)
                    self.assertEqual(response["sent"],status=="preroll")
                    if response["sent"]:
                        self.assertEqual(response["token"],123)
            finally:
                worker.close()
            self.assertTrue(worker.summary()["receiver"]["port_released"])
