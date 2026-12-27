"""Real controller loops driven solely by synthetic measurements. No live I/O."""
from dataclasses import replace
import threading
import unittest
from unittest.mock import patch
import numpy as np

from client.handoff import check_transition
from client.execution import ExecutionConfig, ExecutionFault
from client.robot_io import RM75StateBuffer
from client.coordinated import CoordinatedBlock
from tests import test_joint_feedback as jf, test_sync_trial as sync, test_sft_feedback as sf
from tests.test_coordinated import profile, actions
from shared import clock


class TransitionTests(unittest.TestCase):
    def setUp(self):
        self.src = replace(jf.sample(1,0.,moving=True),arm_mode=5)
        self.idle = replace(jf.sample(2,.72),arm_mode=0)
        self.cfg = ExecutionConfig.from_mapping(profile())
        self.a = actions()

    def test_no_moving_start_or_implicit_opt_in(self):
        with self.assertRaisesRegex(ExecutionFault,'observed_moving'):
            CoordinatedBlock(self.a,self.src,self.idle,self.cfg,.73)
        block=CoordinatedBlock(self.a,self.src,self.idle,self.cfg,.73,anchor=self.idle)
        self.assertEqual(block.snapshot.raw_state[19],1.)
        with self.assertRaisesRegex(ExecutionFault,'Expected idle arm'):
            block.next_target(replace(jf.sample(3,.74,moving=True),arm_mode=5),.75)

    def test_stale_drift_and_reversal_never_qualify(self):
        for when,q,why in [(2.01,10.,'observation_stale'),(.85,11.5,'observation_drift'),
                           (.85,10.6,'reverse_after_coast')]:
            s=replace(jf.sample(5,when-.005,q),arm_mode=0)
            self.assertEqual(check_transition(self.src,s,self.a,self.cfg,when),why)
        self.a[0,:7]=12.
        self.assertEqual(check_transition(self.src,self.idle,self.a,self.cfg,.73),'observed_first_gap')

    def test_force_stop_is_latched_even_after_idle(self):
        b=RM75StateBuffer(64,verify_plus=True)
        for code in [2,3,2]:b.callback(sync.sample(code))
        self.assertEqual(b.stats()['invalid_callback_count'],1)
        with self.assertRaisesRegex(RuntimeError,'force stop'):
            b.get_state(0,.1)

    def test_stop_while_predicting(self):
        helper=jf.VerifiedArmTests()
        self.addCleanup(helper.doCleanups)
        c,robot,log=helper.make(0)
        c.start()
        snap=c.freeze_for_observation()
        trigger=[]
        def preview(state,t):
            self.assertIs(threading.current_thread(),threading.main_thread())
            self.assertEqual(len([e for e in log if e['event']=='model_action']) in (49,50),True)
            trigger.append(t)
            c.request_stop()
        with self.assertRaises(ExecutionFault):
            c.execute_chunk(self.a,snap,clock.monotonic(),on_endpoint=preview)
        c.stop()
        self.assertEqual(len(trigger),1)
        self.assertEqual(robot.stops,['slow_stop'])
        self.assertFalse(c.between_chunks_ready)


class IntegratedHandoff(unittest.TestCase):
    def run_case(self, *, reject=False, late=False):
        case=sf.FullTrial()
        case.setUp()
        self.addCleanup(case.doCleanups)
        case.profile.update(endpoint_inference=True)
        panel=case.helper.attendant
        rig=case.case.rig
        def stop(i,msg):
            if i==3:
                panel.stop_requested=True
                panel.attach.call_args.args[0]()
                raise RuntimeError('end test')
        panel.progress.side_effect=stop
        helper=jf.VerifiedArmTests()
        self.addCleanup(helper.doCleanups)
        _,robot,_=helper.make(0)
        robot.close=lambda:None
        def connect():
            # Test-only UDP history begins at fake connect. Windows may take
            # longer than an entire sample window to import camera modules.
            now=clock.monotonic()
            robot.history[:]=[replace(s,received_at_s=now-(19-s.sequence)*.01)
                              for s in robot.history]
        robot.connect=connect
        robot.state_buffer.history=lambda:robot.history
        robot.state_buffer.stats=lambda:dict(valid_callback_count=len(robot.history))
        robot.read_gripper_identity=lambda:case.helper.identity
        write=robot.command_joints
        def follow(q):
            write(q)
            robot.raw[19]=1.2 if q[0]<10.4999 or 10.51<q[0]<10.97 else 0.
        robot.command_joints=follow
        policy=rig.policy_factory('test',timeout_s=1,checkpoint_step=135000)
        orig=policy.infer
        def infer(obs):
            response=orig(obs)
            if reject and not late and len(rig.observations)==2:
                response['actions'][0,0]+=1.5
            return response
        policy.infer=infer
        hits=[]
        def checked(*args,**opts):
            if late and not opts.get('reserve'):
                hits.append(1)
                if len(hits)==3: # construction checks both anchors; first tick retires candidate
                    return 'reverse_after_coast'
            return check_transition(*args,**opts)
        with patch('client.handoff.check_transition',side_effect=checked), \
             patch('client.robot_io.RM75Robot',return_value=robot), \
             patch('run_client.PolicyClient',return_value=policy), \
             self.assertRaisesRegex(RuntimeError,'end test'):
            case.helper.run_probe()
        events,_=case.case.read_result()
        self.assertEqual(sum(e['event']=='model_action' for e in events),100)
        self.assertEqual(sum(e['event']=='early_accepted' for e in events),int(not reject or late))
        self.assertEqual(sum(e['event']=='unsubmitted_plan_retired' for e in events),int(late))
        self.assertEqual(sum(e['event']=='early_discard' for e in events),int(reject))
        # Two executions plus one pending prediction and one possible rejected prediction.
        self.assertEqual(len(rig.observations),3+int(reject))
        self.assertGreater(rig.observations[1]['observation.state'][19],0)
        if reject:self.assertEqual(rig.observations[2]['observation.state'][19],0)
        order=[e['event'] for e in events]
        self.assertLess(order.index('early_observation'),order.index('verified_idle_endpoint'))
        self.assertLess(order.index('verified_idle_endpoint'),order.index('handoff_check'))
        self.assertEqual(sum(e['event']=='operator_stop' for e in events),1)

    def test_early_input_verified_idle_then_execute(self):
        self.run_case()

    def test_bad_candidate_fresh_picture_then_execute_once(self):
        self.run_case(reject=True)

    def test_last_feedback_changed_no_first_write_then_reacquire(self):
        self.run_case(reject=True,late=True)
