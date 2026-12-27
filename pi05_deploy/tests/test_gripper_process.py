"""Real spawn/IPC tests with fake devices only; never import the native SDK."""
from pathlib import Path
import json
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from client.gripper_process import GripperProcess, GripperProcessError
from client.execution import ExecutionController
from shared import clock
from tests.test_execution import FakeRobot, actions, configuration


# This is deliberately process-local, like the native SDK's global lock. It
# would block the parent arm if the fake gripper were run in the same process.
FAKE_SDK_LOCK = threading.Lock()


class SpawnFakeGripper:
    """Module-level factory is importable by native Windows spawn."""
    def __init__(self, config):
        self.config = config

    def record(self, event, **fields):
        with open(self.config['trace'], 'a', encoding='utf-8') as stream:
            stream.write(json.dumps(dict(event=event, pid=os.getpid(),
                                         at_s=clock.monotonic(), **fields)) + '\n')

    def connect(self):
        self.record('connect')
        if self.config.get('fail_connect'):
            raise RuntimeError('fake connection refused')

    def command_gripper(self, target):
        with FAKE_SDK_LOCK:
            self.record('command_enter', target=target)
            entered = self.config.get('entered')
            if entered is not None:
                entered.set()
            if 'exit_code' in self.config:
                os._exit(self.config['exit_code'])
            release = self.config.get('release')
            if release is not None and not release.wait(5):
                raise RuntimeError('fake test release timed out')
            time.sleep(self.config.get('delay_s', 0))
            if self.config.get('fail_command'):
                raise RuntimeError('fake SDK return code 7')
            sent = min(1000, max(1, int(round(target))))
            self.record('command_return', sent=sent)
            return sent

    def close(self):
        self.record('close')
        if self.config.get('fail_close'):
            raise RuntimeError('fake handle close failed')


class LockingFakeArm(FakeRobot):
    def __init__(self):
        super().__init__()
        self.sent_at = []

    def command_joints(self, target):
        with FAKE_SDK_LOCK:
            super().command_joints(target)
            self.sent_at.append(clock.monotonic())


class GripperProcessTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.trace = Path(self.directory.name) / 'child.jsonl'
        self.context = multiprocessing.get_context('spawn')

    def tearDown(self):
        self.directory.cleanup()

    def adapter(self, *, timeout_s=2., **options):
        return GripperProcess(dict(trace=str(self.trace), **options),
                              robot_factory=SpawnFakeGripper,
                              timeout_s=timeout_s, startup_timeout_s=15.)

    def events(self):
        return [json.loads(line) for line in self.trace.read_text(encoding='utf-8').splitlines()]

    def test_spawn_has_different_pid_mapping_roundtrip_and_no_release_on_close(self):
        gripper = self.adapter()
        self.assertIsNone(gripper.status()['pid'])
        self.assertFalse(self.trace.exists())
        try:
            gripper.connect()
            status = gripper.status()
            self.assertNotEqual(status['pid'], os.getpid())
            self.assertEqual(status['start_method'], 'spawn')
            self.assertEqual(status['sdk_thread_mode'], 'dual')
            self.assertFalse(status['realtime_push'])
            self.assertEqual([gripper.command_gripper(x) for x in (0., 55.6, 1008.)], [1, 56, 1000])
        finally:
            gripper.close()
        gripper.close()  # Idempotent, never sends a release target.
        events = self.events()
        self.assertEqual([e['target'] for e in events if e['event'] == 'command_enter'], [0., 55.6, 1008.])
        self.assertEqual([e['event'] for e in events],
                         ['connect', 'command_enter', 'command_return', 'command_enter',
                          'command_return', 'command_enter', 'command_return', 'close'])
        self.assertEqual({e['pid'] for e in events}, {status['pid']})
        self.assertFalse(gripper.status()['alive'])
        self.assertEqual(gripper.status()['exitcode'], 0)
        with self.assertRaises(GripperProcessError):
            gripper.command_gripper(200.)

    def test_connection_failure_reaches_parent_and_child_closes(self):
        gripper = self.adapter(fail_connect=True)
        try:
            with self.assertRaisesRegex(GripperProcessError, 'fake connection refused'):
                gripper.connect()
        finally:
            with self.assertRaisesRegex(GripperProcessError, 'fake connection refused'):
                gripper.close()
        self.assertEqual([e['event'] for e in self.events()], ['connect', 'close'])
        self.assertFalse(gripper.status()['alive'])

    def test_sdk_failure_reaches_parent_without_resending(self):
        gripper = self.adapter(fail_command=True)
        try:
            gripper.connect()
            with self.assertRaisesRegex(GripperProcessError, 'fake SDK return code 7'):
                gripper.command_gripper(123.)
            with self.assertRaisesRegex(GripperProcessError, 'not accepting'):
                gripper.command_gripper(123.)
        finally:
            with self.assertRaisesRegex(GripperProcessError, 'fake SDK return code 7'):
                gripper.close()
        self.assertEqual([e['target'] for e in self.events() if e['event'] == 'command_enter'], [123.])
        self.assertEqual(self.events()[-1]['event'], 'close')

    def test_timeout_does_not_retry_and_native_call_finishes_before_close(self):
        gripper = self.adapter(timeout_s=.15, delay_s=.6)
        try:
            gripper.connect()
            with self.assertRaisesRegex(GripperProcessError, 'timed out'):
                gripper.command_gripper(200.)
            with self.assertRaisesRegex(GripperProcessError, 'not accepting'):
                gripper.command_gripper(201.)
            with self.assertRaisesRegex(GripperProcessError, 'shutdown incomplete'):
                gripper.close()
            self.assertTrue(gripper.status()['alive'])
            self.assertNotIn('close', [e['event'] for e in self.events()])
        finally:
            # Only wait for this fake's finite delay; no terminate/kill path.
            gripper._process.join(3.)
            gripper.close()
        self.assertEqual([e['event'] for e in self.events()],
                         ['connect', 'command_enter', 'command_return', 'close'])
        self.assertEqual(gripper.status()['requests_dispatched'], 1)
        self.assertFalse(gripper.status()['alive'])

    def test_close_during_inflight_waits_without_deleting_active_handle(self):
        entered, release = self.context.Event(), self.context.Event()
        gripper = self.adapter(entered=entered, release=release)
        call_errors, close_errors = [], []
        def command():
            try:
                gripper.command_gripper(321.)
            except GripperProcessError as exc:
                call_errors.append(str(exc))
        def close():
            try:
                gripper.close()
            except Exception as exc:
                close_errors.append(str(exc))
        gripper.connect()
        sender = threading.Thread(target=command)
        closer = threading.Thread(target=close)
        try:
            sender.start()
            self.assertTrue(entered.wait(3.))
            closer.start()
            time.sleep(.05)
            self.assertTrue(closer.is_alive())
            self.assertNotIn('close', [e['event'] for e in self.events()])
            release.set()
            sender.join(3.)
            closer.join(3.)
            self.assertFalse(sender.is_alive())
            self.assertFalse(closer.is_alive())
            self.assertEqual(close_errors, [])
            self.assertEqual(len(call_errors), 1)  # Canceled result, never retried.
        finally:
            release.set()
            sender.join(3.)
            if closer.ident is not None:
                closer.join(3.)
            gripper.close()
        self.assertEqual([e['event'] for e in self.events()],
                         ['connect', 'command_enter', 'command_return', 'close'])

    def test_cleanup_error_is_reported_after_child_exits(self):
        gripper = self.adapter(fail_close=True)
        gripper.connect()
        with self.assertRaisesRegex(GripperProcessError, 'fake handle close failed'):
            gripper.close()
        self.assertFalse(gripper.status()['alive'])
        self.assertTrue(gripper.status()['closed'])

    def test_abrupt_child_exit_faults_parent_without_retry(self):
        gripper = self.adapter(exit_code=17)
        gripper.connect()
        try:
            with self.assertRaises(GripperProcessError):
                gripper.command_gripper(555.)
            with self.assertRaisesRegex(GripperProcessError, 'not accepting'):
                gripper.command_gripper(556.)
        finally:
            with self.assertRaisesRegex(GripperProcessError, 'code=17'):
                gripper.close()
        self.assertEqual(gripper.status()['exitcode'], 17)
        self.assertEqual([e['target'] for e in self.events() if e['event'] == 'command_enter'], [555.])

    def test_one_second_child_sdk_lock_does_not_block_40_point_arm_playback(self):
        gripper = self.adapter(delay_s=1.)
        robot, log = LockingFakeArm(), []
        # Test-host scheduling allowance is not a production configuration.
        controller = ExecutionController(robot, gripper,
            configuration(execute_steps=40, stop_between_chunks=True,
                          motion_thresholds_enabled=False, gripper_clip_to_range=True,
                          max_command_lag_s=.3, max_state_age_s=.5,
                          thread_join_timeout_s=3.), log.append)
        try:
            gripper.connect()
            controller.start()
            snapshot = controller.freeze_for_observation()
            result = controller.execute_chunk(actions(), snapshot, clock.monotonic())
            self.assertEqual(result['executed_steps'], 40)
            self.assertTrue(result['stop_acknowledged'])
            self.assertFalse(result['physical_stop_confirmed'])
        finally:
            controller.stop()
            gripper.close()
        events = self.events()
        start, = [e['at_s'] for e in events if e['event'] == 'command_enter']
        end, = [e['at_s'] for e in events if e['event'] == 'command_return']
        self.assertGreaterEqual(end - start, 1.)
        self.assertGreater(sum(start < stamp < end for stamp in robot.sent_at), 20)
        self.assertEqual([e['model_step'] for e in log if e['event'] == 'model_action'], list(range(40)))
        self.assertEqual(robot.stops, ['slow_stop', 'slow_stop'])
        self.assertTrue(controller.shutdown_complete)
        self.assertIsNone(controller.timing_report()['execution_fault'])

    def test_zero_exit_without_cleanup_ack_is_not_success(self):
        gripper = self.adapter(exit_code=0)
        gripper.connect()
        try:
            with self.assertRaises(GripperProcessError):
                gripper.command_gripper(99.)
        finally:
            with self.assertRaisesRegex(GripperProcessError, 'without cleanup acknowledgement'):
                gripper.close()
        self.assertEqual(gripper.status()['exitcode'], 0)
        self.assertFalse(gripper.status()['alive'])


if __name__ == '__main__':
    unittest.main()
