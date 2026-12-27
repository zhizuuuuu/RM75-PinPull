"""Deterministic feedback and fault injection. No robot or policy server."""
import unittest
from types import SimpleNamespace
import numpy as np

from client.coordinated import CoordinatedBlock
from client.execution import ExecutionConfig, ExecutionFault
from client.robot_io import RobotSnapshot, RM75StateBuffer, verify_arm_packet
from client.joint_feedback import JointRest, tracking_step
from tests.test_coordinated import IDLE, profile


def sample(i, t, q=10., moving=False):
    x = np.zeros(56)
    x[:7] = q
    x[7] = 100
    x[19] = int(moving)
    return RobotSnapshot(x, t, i, IDLE)


def block(**options):
    config = ExecutionConfig.from_mapping(profile(**options))
    actions = np.zeros((50, 13))
    actions[:, :7] = 10.
    actions[:, 7] = 100
    actions[:, 5] += np.linspace(.02, 1., 50)
    pose = sample(1, 0.)
    return CoordinatedBlock(actions, pose, pose, config, 0.)


class JointFeedbackTests(unittest.TestCase):
    def test_post_return_reports_only_no_old_zero_or_duplicate(self):
        rest = JointRest(.2)
        for i in range(1, 20):
            self.assertFalse(rest.update(sample(i, i*.01)))
        s = sample(21, .21)
        for _ in range(30):
            self.assertFalse(rest.update(s))
        self.assertFalse(rest.update(sample(22, .33)))
        for i in range(23, 32):
            self.assertFalse(rest.update(sample(i, .33+(i-22)*.01)))
        self.assertTrue(rest.update(sample(32, .44)))

    def test_intermediate_motion_missing_packet_and_feedback_time_regression(self):
        rest = JointRest(0.)
        history = [sample(i, i*.01, moving=i==7) for i in range(1,13)]
        self.assertFalse(rest.update(history[-1], history))
        self.assertEqual(rest.samples, 5)
        self.assertFalse(rest.update(sample(14, .14)))
        self.assertEqual(rest.samples, 1)
        with self.assertRaises(ExecutionFault):
            rest.update(sample(15, .13))

    def test_end_requires_motion_to_finish_and_target_to_arrive(self):
        b = block()
        t = 0.
        live = sample(1, t)
        for i in range(len(b.plan.joints_deg)):
            q, _ = b.next_target(live, t)
            b.joint_returned(t+.002, live)
            t += .01
            live = sample(i+2, t, q)
        last = q.copy()
        for n in range(1, 40):
            t += .01
            # Missed endpoint while stopped, followed by ongoing movement.
            live = sample(live.sequence+1, t, last-(n<=15)*.7, moving=15<n<=32)
            q, step = b.next_target(live, t)
            np.testing.assert_array_equal(last, q)
            b.joint_returned(t+.001, live)
            self.assertIsNone(step)
        for n in range(10):
            t += .01
            live = sample(live.sequence+1, t, last)
            q, _ = b.next_target(live, t)
            if q is None:
                break
        self.assertIsNone(q)
        self.assertGreaterEqual(b.endpoint_feedback['samples'], 11)
        self.assertEqual(b.endpoint_feedback['max_error_deg'], 0.)

    def test_duplicate_packet_holds_target_and_clock(self):
        b = block()
        first = sample(1, .01)
        q, _ = b.next_target(first, .01)
        b.joint_returned(.012, first)
        for i in range(3):
            same, step = b.next_target(first, .02 + i*.01)
            np.testing.assert_array_equal(same, q)
            self.assertIsNone(step)
        self.assertEqual((b.tick, b.reused_feedback_ticks), (0, 3))
        b.next_target(sample(2, .05), .05)
        self.assertEqual(b.tick, 1)

    def test_motionless_robot_cannot_fake_arrival_or_run_forever(self):
        b = block(max_observation_age_s=.25)
        with self.assertRaisesRegex(ExecutionFault, 'endpoint not settled'):
            for i in range(240):
                q, _ = b.next_target(sample(i+1, .01*i), .01*i)
                self.assertIsNotNone(q)
                b.joint_returned(i*.01+.001, sample(i+1, .01*i))

    def test_slow_stop_during_execution_cannot_trigger_another_write(self):
        b = block()
        s = sample(1, 0.)
        b.next_target(s, 0.)
        b.joint_returned(.001, s)
        stopping = RobotSnapshot(s.raw_state, .01, 2, IDLE, 10)
        with self.assertRaisesRegex(ExecutionFault, 'arm mode'):
            b.next_target(stopping, .01)

    def test_approaching_then_still_moving_cannot_extend_window_forever(self):
        b = block(max_observation_age_s=.25)
        s = sample(1, 0.)
        for i in range(len(b.plan.joints_deg)):
            q, _ = b.next_target(s, i*.01)
            b.joint_returned(i*.01+.001, s)
            s = sample(i+2,(i+1)*.01,q)
        t = s.received_at_s
        for k in range(80):
            # Far for 180ms, then oscillating in and out of tolerance.
            stamp = t+k*.01
            s = sample(s.sequence+1,stamp,q-(.6 if k<18 or k%2 else 0.),moving=True)
            try:
                b.next_target(s,stamp)
            except ExecutionFault as exc:
                self.assertIn('endpoint not settled', str(exc))
                self.assertTrue(43 <= k <= 44)
                return
            b.joint_returned(stamp+.001,s)
        self.fail('Oscillating feedback renewed the deadline')

    def test_pacing_never_reverses_changes_direction_or_overtakes(self):
        cfg = ExecutionConfig.from_mapping(profile())
        last = np.zeros(7)
        desired = np.arange(-3, 4)*.1
        measured = np.zeros(7)
        measured[0] = .1
        self.assertIs(tracking_step(last, desired, measured, cfg), desired)
        measured[0] = 4.
        q = tracking_step(last, desired, measured, cfg)
        self.assertTrue(0 < q[-1] < desired[-1])
        np.testing.assert_allclose(q, desired*(q[-1]/desired[-1]))
        np.testing.assert_array_equal(tracking_step(last, -desired, measured, cfg), -desired)
        measured[0] = 4.99
        np.testing.assert_array_equal(tracking_step(last, desired, measured, cfg), last)

    def test_fault_or_wrong_source_latched_before_another_valid_packet(self):
        good = dict(errCode=0, arm_ip=b'arm', arm_current_status=0,
                    err=SimpleNamespace(to_dict=lambda: dict(err_len=1,err=['0'])),
                    joint_status=SimpleNamespace(joint_err_code=[0]*7, joint_en_flag=[True]*7))
        for code in (0,5,10):
            verify_arm_packet(SimpleNamespace(**{**good,'arm_current_status':code}), 'arm')
        for fault in [dict(errCode=-3),dict(arm_ip=b'other'),dict(arm_current_status=9),
                      dict(err=SimpleNamespace(to_dict=lambda: dict(err_len=1,err=['4105']))),
                      dict(joint_status=SimpleNamespace(joint_err_code=[0]*7,joint_en_flag=[False]*7))]:
            buf = RM75StateBuffer(verify_arm_ip='arm')
            buf.callback(SimpleNamespace(**{**good,**fault}))
            with self.assertRaises(RuntimeError):
                buf.get_state(0., .1)


class VerifiedArmTests(unittest.TestCase):
    """Use real-time simulated feedback and real workers. No hardware."""

    def make(self,mode):
        from client.execution import ExecutionController
        from tests.test_coordinated import ProbeIO
        from shared import clock

        robot = ProbeIO()
        robot.modes = mode
        robot.history = []
        robot.state_buffer = SimpleNamespace(recent=lambda:tuple(robot.history[-32:]))
        robot.sequence = 18
        now = clock.monotonic()
        for i in range(1,19):
            robot.history.append(RobotSnapshot(robot.raw,now-(19-i)*.01,i,IDLE,mode))
        read = robot.get_state
        def receive(timeout_s,max_age_s):
            original = read(timeout_s,max_age_s)
            s = RobotSnapshot(original.raw_state,original.received_at_s,original.sequence,IDLE,robot.modes)
            robot.history.append(s)
            return s
        robot.get_state = receive
        log = []
        ctrl = ExecutionController(robot, None, profile(), log.append,
                                   retire_stopped_observation=True, synchronized_probe=True)
        self.addCleanup(ctrl.stop)
        return ctrl,robot,log

    def test_no_spurious_stop_at_idle_start_or_cancellation_before_dispatch(self):
        ctrl,robot,log = self.make(0)
        ctrl.start()
        ctrl.freeze_for_observation()
        self.assertTrue(ctrl.between_chunks_ready)
        result = ctrl.stop()
        self.assertFalse(result['arm_stop_attempted'])
        self.assertFalse(result['arm_stop_succeeded'])
        self.assertFalse(robot.stops)
        self.assertFalse(robot.commands)
        self.assertEqual(log[0]['event'],'verified_idle_start')

    def test_preexisting_stop_busy_or_missing_history_cannot_unlock_first_send(self):
        for code in (5,9,10,0):
            ctrl,robot,_ = self.make(code)
            if code == 0:
                robot.history.clear()
            with self.assertRaisesRegex(ExecutionFault,'idle arm'):
                ctrl.start()
            self.assertFalse(robot.commands)
            self.assertFalse(robot.stops)

    def test_stop_after_dispatch_remains_active(self):
        from shared import clock
        from tests.test_execution import actions
        ctrl,robot,_ = self.make(0)
        joint = robot.command_joints
        def abort(target):
            joint(target)
            ctrl.request_stop()
        robot.command_joints = abort
        ctrl.start()
        s = ctrl.freeze_for_observation()
        with self.assertRaises(ExecutionFault):
            ctrl.execute_chunk(actions(),s,clock.monotonic())
        ctrl.stop()
        self.assertEqual(len(robot.commands),1)
        self.assertEqual(robot.stops,['slow_stop'])
