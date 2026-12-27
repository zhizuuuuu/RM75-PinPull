"""Arm-idle handoff and supervised SFT profile. Software-only tests."""
from unittest.mock import Mock,patch
import unittest
import time
import numpy as np
from client.execution import ExecutionFault
from tests import test_joint_feedback as feedback
from tests import test_sync_trial as sync
from tests.test_execution import actions
from shared import clock


class IdleEndpoint(unittest.TestCase):
    def make(self):
        helper=feedback.VerifiedArmTests()
        self.addCleanup(helper.doCleanups)
        return helper.make(0)

    def play(self,ctrl):
        s=ctrl.freeze_for_observation()
        a=actions()
        a[:,:7]=s.joints+np.arange(1,51)[:,None]*.01
        return ctrl.execute_chunk(a,s,clock.monotonic())

    def test_idle_endpoint_twice_without_false_stop_ack(self):
        c,r,log=self.make()
        c.start()
        for _ in range(2):
            result=self.play(c)
            self.assertFalse(result['stop_acknowledged'])
            self.assertTrue(c.between_chunks_ready)
            self.assertGreaterEqual(result['idle_report']['samples'],3)
            self.assertEqual(result['executed_steps'],50)
        self.assertFalse(c.stop()['arm_stop_attempted'])
        self.assertFalse(r.stops)
        self.assertEqual(sum(row['event']=='verified_idle_endpoint' for row in log),2)

    def test_active_passthrough_gets_real_slow_stop(self):
        c,r,log=self.make()
        write=r.command_joints
        def run(q):
            write(q)
            r.modes=5
        r.command_joints=run
        c.start()
        result=self.play(c)
        self.assertTrue(result['stop_acknowledged'])
        self.assertNotIn('idle_report',result)
        c.stop()
        self.assertEqual(r.stops,['slow_stop'])

    def test_cancellation_in_endpoint_check_stops_before_another_block(self):
        c,r,log=self.make()
        confirm=c._confirm_endpoint_idle
        def cancel(b):
            c.request_stop()
            return confirm(b)
        c._confirm_endpoint_idle=cancel
        c.start()
        with self.assertRaises(ExecutionFault):
            self.play(c)
        c.stop()
        self.assertEqual(r.stops,['slow_stop'])
        self.assertFalse(c.between_chunks_ready)


class FullTrial(unittest.TestCase):
    def setUp(self):
        helper=sync.SyncTrialTests()
        self.addCleanup(helper.doCleanups)
        helper.setUp()
        self.helper=helper
        case=self.case=helper.case
        self.profile=case.config['manual_trial']
        del self.profile['free_space_confirmed']
        self.profile.update(mode='attended_sft_feedback',max_chunks=40,contact_supervised=True,stop_on_force=True)
        self.case.args.chunks=40

    def test_profile_cannot_be_elevated_from_empty_or_without_supervision(self):
        for options in [dict(contact_supervised=False),dict(free_space_confirmed=True),
                        dict(stop_on_force=False),dict(mode='attended_sync_probe'),dict(max_chunks=2)]:
            with patch.dict(self.profile,options),self.assertRaises(ValueError):
                self.helper.run_probe()
        self.assertFalse(self.case.rig.observations)

    def test_full_mode_accepts_then_stops_on_third_observation_request(self):
        m=self.helper.attendant
        def progress(i,message):
            if i==3:
                m.stop_requested=True
                m.attach.call_args.args[0]()
                raise RuntimeError('simulated stop')
        m.progress.side_effect=progress
        with patch.object(sync.linked,'data',side_effect=sync.sample),self.assertRaisesRegex(RuntimeError,'simulated stop'):
            self.helper.run_probe()
        events,_=self.case.read_result()
        self.assertEqual([e['executed_steps'] for e in events if e['event']=='chunk_complete'],[50,50])
        self.assertEqual(len(self.case.rig.observations),2)
        self.assertEqual(sum(e['event']=='operator_stop' for e in events),1)


class EndpointRest(unittest.TestCase):
    def test_j7_one_nonzero_packet_restarts_quiet_period_without_another_target(self):
        from types import SimpleNamespace
        from client.robot_io import RobotSnapshot
        from tests.test_coordinated import IDLE
        helper=feedback.VerifiedArmTests()
        self.addCleanup(helper.doCleanups)
        ctrl,robot,events=helper.make(0)
        raw=robot.raw.copy()
        raw[7]=1
        endpoint=SimpleNamespace(last=SimpleNamespace(arm_mode=5),tolerance=.30)
        sync=SimpleNamespace(last_target=raw[:7].copy(),grip_actual=1.,endpoint=endpoint,endpoint_feedback={})
        playback=SimpleNamespace(coordinated=sync)
        received=[]
        def read():
            i=len(received)+1
            raw[25]=.12 if i==14 else 0.
            packet=RobotSnapshot(raw,i*.01,i,IDLE,5 if i<8 else 0)
            received.append(packet)
            return packet
        with patch.object(ctrl,'_read_state',read),patch.object(ctrl,'_recent_feedback',return_value=()), \
                patch.object(ctrl._stop_event,'wait',return_value=False), \
                patch('client.execution.clock.monotonic',side_effect=lambda:len(received)*.01):
            self.assertTrue(ctrl._confirm_endpoint_idle(playback))
        self.assertGreaterEqual(playback.idle_report['since_s'],.15)
        self.assertGreaterEqual(playback.idle_report['feedback_s'],.25)
        self.assertFalse(robot.commands or robot.stops)


class MergeOneCount(unittest.TestCase):
    def test_uses_measured_position_without_chaining_or_fake_ack(self):
        from client.execution import ExecutionConfig
        from client.coordinated import CoordinatedBlock
        from tests.test_coordinated import profile
        snapshot=feedback.sample(1,0.)
        a=actions()
        a[:5,7]=[101,100,99,100,101]
        a[5:,7]=102
        for merge,index in ((False,0),(True,5)):
            block=CoordinatedBlock(a,snapshot,snapshot,ExecutionConfig.from_mapping(profile()),0.,
                                   merge_one_count=merge)
            q=snapshot.raw_state[:7]
            for i in range(30):
                state=feedback.sample(i+1,.01*i,q)
                q,step=block.next_target(state,i*.01)
                block.joint_returned(.01*i+.001,state)
                if block.grip_requested is not None:
                    break
            self.assertEqual(block.grip_requested.index,index)
            self.assertEqual(block.grip_requests,1)
            self.assertEqual(block.grip_replies,0)
            self.assertEqual(block.grip_actual,100.)
            self.assertEqual(len(block.merged_gripper_steps),index)


class LateResponse(unittest.TestCase):
    def setUp(self):
        from dataclasses import replace
        from client.execution import ExecutionConfig
        import run_client
        self.module = run_client
        self.snapshot = replace(feedback.sample(1, 10.), arm_mode=0)
        self.current = replace(feedback.sample(202, 12.02), arm_mode=0)
        self.response = {'actions': actions(), 'client_timing': {'response_received_at_s': 11.994}}
        self.c = Mock(config=ExecutionConfig.from_mapping(run_client.full_horizon_execution()),
                      gripper_inflight=False, between_chunks_ready=True)
        self.c.robot.get_state.return_value = self.current
        self.session = Mock()

    def check_late(self, retries=0):
        with patch.object(self.module, 'clock') as fake:
            fake.monotonic.return_value = 12.027
            return self.module.discard_late_prediction(
                self.c, self.snapshot, self.response, self.session, 2, retries)

    def test_arm_or_hand_fault_is_never_a_retry(self):
        from dataclasses import replace
        for s in (replace(self.current, arm_mode=9), replace(self.current, arm_mode=None),
                  replace(self.current, plus_status=replace(self.current.plus_status, dof_state=3)),
                  replace(feedback.sample(202, 12.02, moving=True), arm_mode=0), self.snapshot):
            self.c.robot.get_state.return_value = s
            with self.assertRaises(ExecutionFault):
                self.check_late()
        self.session.emit.assert_not_called()

    def test_expired_budget_archives_and_aborts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as d:
            self.session.path = Path(d)
            for i in range(3):
                for suffix in ('observation.npz','actions.npz','prediction.json'):
                    (Path(d)/('00002_'+suffix)).write_text(str(i))
                if i == 2:
                    with self.assertRaisesRegex(ExecutionFault, 'Three late'):
                        self.check_late(i)
                else:
                    self.assertTrue(self.check_late(i))
                self.assertEqual((Path(d)/'discarded'/f'00002-{i+1}'/'00002_actions.npz').read_text(),str(i))
                self.assertFalse((Path(d)/'00002_actions.npz').exists())
            self.assertEqual(self.session.emit.call_count,3)
            self.c.execute_chunk.assert_not_called()

    def test_new_frames_and_one_execution_after_a_late_reply(self):
        from dataclasses import replace
        case = FullTrial()
        case.setUp()
        self.addCleanup(case.doCleanups)
        panel = case.helper.attendant
        original = self.module.discard_late_prediction
        def simulated_delay(c, snapshot, response, session, index, retries):
            if retries or index:
                return original(c, snapshot, response, session, index, retries)
            # This fixture usually supplies no SDK mode. Supply idle reports
            # and simulate an expired observation at this pre-submit check only.
            old = replace(snapshot, received_at_s=snapshot.received_at_s-2., arm_mode=0)
            state = replace(c.robot.get_state(timeout_s=0, max_age_s=.1), arm_mode=0)
            proxy = Mock(wraps=c, config=c.config, between_chunks_ready=c.between_chunks_ready,
                         gripper_inflight=c.gripper_inflight)
            proxy.robot.get_state.return_value = state
            return original(proxy, old, response, session, index, retries)
        def stop_at_second(i, message):
            if i==2:
                panel.stop_requested=True
                panel.attach.call_args.args[0]()
                raise RuntimeError('end simulation')
        panel.progress.side_effect=stop_at_second
        with patch.object(sync.linked,'data',side_effect=sync.sample), \
                patch.object(self.module,'discard_late_prediction',side_effect=simulated_delay), \
                self.assertRaisesRegex(RuntimeError,'end simulation'):
            case.helper.run_probe()
        events,_=case.case.read_result()
        frames=[e for e in events if e['event']=='observation_frames']
        self.assertEqual([e['index'] for e in frames], [0,0])
        self.assertGreater(min(frames[1]['frame_received_s'].values()),max(frames[0]['frame_received_s'].values()))
        self.assertEqual(sum(e['event']=='discarded_late_prediction' for e in events),1)
        self.assertEqual([e['index'] for e in events if e['event']=='chunk_complete'], [0])
        self.assertEqual(sum(e['event']=='model_action' for e in events),50)
        self.assertEqual(len(case.case.rig.observations),2)
