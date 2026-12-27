"""Full trial orchestration with the actual controller and simulated I/O only."""
from unittest.mock import Mock,patch
import unittest
import numpy as np

import run_client
from client.execution import ExecutionFault
from tests import test_linked_trial_integration as linked
from tests.test_capture import data


def sample(code=2):
    packet = data()
    packet.update(rm_plus_state=0)
    packet['plus_state_info'].update(sys_state=0, dof_state=[code]*6, dof_err=[0]*6)
    return packet


class SyncTrialTests(unittest.TestCase):
    def setUp(self):
        case = self.case = linked.LinkedTrialTests()
        self.addCleanup(case.doCleanups)
        self.identity = dict(mode=115200, manu='ZX', type=1, id=1, dof=1, sv='V1.154')
        original = linked.SettlingRig.robot_factory
        def with_tool(rig, *args, **kwargs):
            robot = original(rig, *args, **kwargs)
            robot.read_gripper_identity = Mock(return_value=self.identity)
            return robot
        fixture = patch.object(linked.SettlingRig, 'robot_factory', with_tool)
        fixture.start()
        self.addCleanup(fixture.stop)
        case.setUp()
        case.config['manual_trial'].update(
            mode='attended_sync_probe', angle_check='after_stop_ack',
            max_chunks=2, playback_steps=50, preview_steps=50,
            confirmation='operator_click_on_site', free_space_confirmed=True)
        case.config['execution'] = run_client.full_horizon_execution()
        case.config['robot'].update(record_plus_status=True, gripper_setting_ack=True)
        self.attendant = Mock(stop_requested=False)

    def run_probe(self):
        c = self.case
        run_client.hardware(c.config, c.args, before_playback=c.guard, attendant=self.attendant)

    def test_profile_does_not_escalate_or_enable_other_modes(self):
        c = self.case
        bad = [('robot', {'gripper_setting_ack':False}), ('robot', {'record_plus_status':False}),
               ('manual_trial', {'max_chunks':40}), ('manual_trial', {'mode':'attended_full'}),
               ('manual_trial', {'free_space_confirmed':False}),
               ('manual_trial', {'angle_check':'cached_after_ack'}),
               ('manual_trial', {'confirmation':None})]
        for section, value in bad:
            with self.subTest(value=value), patch.dict(c.config[section],value), self.assertRaises(ValueError):
                self.run_probe()
        self.assertFalse((c.args.capture_dir / c.args.episode_id).exists())

    def test_two_new_observations_after_feedback_and_sidecar(self):
        c = self.case
        with patch.object(linked,'data',side_effect=sample):
            self.run_probe()
        events, error = c.read_result()
        self.assertIsNone(error)
        checks = [e for e in events if e['event']=='rm_plus_check']
        self.assertEqual([e['tool'] for e in checks], [self.identity])
        self.assertEqual(checks[0]['feedback']['online_code'], 0)
        self.assertEqual([e['executed_steps'] for e in events if e['event']=='chunk_complete'], [50,50])
        self.assertTrue(all(not o['observation.state'][19:26].any() for o in c.rig.observations))
        self.assertEqual(len(c.rig.observations),2)
        self.assertEqual([e['model_step']for e in events if e['event']=='model_action'],list(range(50))*2)
        session, = (c.args.capture_dir / c.args.episode_id).iterdir()
        with np.load(session/'plus_status.npz')as plus,np.load(session/'feedback.npz')as states:
            np.testing.assert_array_equal(plus['sequence'], states['sequence'])
            self.assertTrue(np.all(plus['dof_state']==2))
            self.assertEqual(states['state'].shape[1],56)

    def test_force_stopped_or_missing_status_prevents_motion(self):
        with patch.object(linked,'data',side_effect=lambda: sample(3)):
            with self.assertRaisesRegex(ExecutionFault, 'RM\\+'):
                self.run_probe()
        events, error = self.case.read_result()
        self.assertFalse(self.case.rig.observations)
        self.assertFalse(any(e['event'] in ('gripper_command','model_action')for e in events))
        self.assertIn('RM+',error)

    def test_disabled_protocol_prevents_probe_before_dispatch(self):
        self.identity.update(mode=0)
        with patch.object(linked,'data',side_effect=sample):
            with self.assertRaisesRegex(ExecutionFault, 'protocol is off'):
                self.run_probe()
        self.assertFalse(self.case.rig.observations)
        self.assertFalse(self.case.guard.called)
