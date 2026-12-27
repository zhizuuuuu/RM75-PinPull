"""Integration with real state machine, deployment planner, no devices."""
from __future__ import annotations
import json
import tempfile
from pathlib import Path
from threading import Event
from time import perf_counter, sleep
from unittest import TestCase
import numpy as np

from .controller import Controller, CORRECT
from .review import review
from .simulation import Simulation


class Trial(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.app = Controller(lambda: Simulation(self.root))
        self.addCleanup(self.finish)

    def finish(self):
        if self.app.live.is_set():
            if self.app.job:
                self.app.submit('stop')
                self.wait(error=True)
            self.app.submit('finish')
            self.wait(error=True)

    def wait(self,error=False,timeout=10.):
        until = perf_counter()+timeout
        while perf_counter()<until:
            v = self.app.view()
            if not v['busy']:
                if not error:
                    self.assertFalse(v['error'],v['note'])
                return v
            sleep(.01)
        self.fail(self.app.view()['note'])

    def do(self,action,error=False,**kwargs):
        if action in CORRECT:
            kwargs.update(confirmed=True,ref_id=self.app.view()['ref_id'])
            if action!='reference':
                kwargs.setdefault('speed',2)
        self.assertTrue(self.app.submit(action,**kwargs), self.app.view()['note'])
        return self.wait(error)

    def connect(self):
        self.do('connect')
        self.d = self.app.device
        for _ in range(100):
            if 'mark' in self.app.view()['allowed']:
                break
            sleep(.01)
        self.assertFalse(self.d.folder.exists())

    def begin(self):
        self.connect()
        self.do('mark', reset_batch='day1-01')
        self.assertFalse(self.app.motion.calls)

    def take(self):
        self.begin()
        self.assertTrue(self.app.submit('coarse',confirmed=True))
        for _ in range(250):
            self.app.view()
            if self.app.motion.calls:
                break
            sleep(.008)
        self.assertTrue(self.app.motion.calls)
        self.assertTrue(self.app.submit('manual'))
        self.assertFalse(self.app.submit('manual'))
        self.assertFalse(self.app.submit('coarse',confirmed=True))
        self.assertEqual(self.wait()['stage'],'人工判断中')

    def records(self):
        return [json.loads(line) for line in (self.d.folder/'decisions.jsonl').read_text(
            encoding='utf8').splitlines()]

    def test_preview_only(self):
        self.connect()
        self.do('finish')
        self.assertEqual(list(self.root.iterdir()),[])

    def test_human_wins_and_grasp(self):
        self.take()
        left = self.d.latest()['state'][0]
        self.assertIn('右',self.app.view()['prediction'])
        self.do('translate',axis='X',amount=-5)
        self.assertAlmostEqual(self.d.latest()['state'][0],left-1,places=5)
        self.do('rotate',axis='Z',amount=.002)
        self.do('grip',target=300,grasp=False)
        self.do('grip',target=295,grasp=False)
        self.assertEqual(self.app.motion.calls,[])
        self.assertEqual(self.d.latest()['state'][7],300)
        end = self.do('grip',target=1,grasp=True)
        self.assertEqual(end['stage'],'首抓结束')
        self.assertFalse(CORRECT & end['allowed'])
        self.do('finish')
        self.do('label',outcome='夹住')
        records = self.records()
        self.assertEqual(sum(e['event']=='handover' for e in records),1)
        self.assertEqual(sum(e['event']=='first_grasp' for e in records),1)
        self.assertEqual(records[-1]['phase'],'ended')
        self.assertFalse(records[0]['autonomous'])
        self.do('delete')
        self.assertFalse(self.d.folder.exists())
        self.do('undo')
        self.assertTrue(self.d.folder.exists())
        report = review(self.d.folder)
        self.assertFalse(report['admitted_for_training'])
        self.assertEqual(len(report['manual_steps']),4)
        self.assertTrue(report['first_grasp'])
        self.assertEqual(report['reported_outcome'],'夹住')
        path = self.d.folder/'action'/report['manual_steps'][0]['after']
        path.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError,'快照校验'):
            review(self.d.folder)

    def test_late_cloud_response_and_expiry(self):
        self.begin()
        entered, resume = Event(), Event()
        old = self.d.infer
        def later(p):
            entered.set()
            resume.wait(2.)
            return old(p)
        self.d.infer = later
        self.assertTrue(self.app.submit('coarse',confirmed=True))
        self.assertTrue(entered.wait(2.))
        self.assertTrue(self.app.submit('manual'))
        resume.set()
        v = self.wait()
        self.assertFalse(self.app.motion.calls)
        self.assertFalse(self.app.submit('reference',confirmed=True,ref_id='stale'))
        self.app.ref['expires']=0.
        self.assertTrue(self.do('reference',error=True)['error'])
        self.assertFalse(self.app.motion.calls)
        self.do('refresh')
        self.assertNotEqual(self.app.view()['ref_id'],v['ref_id'])
        opening=self.d.latest()['state'][7]
        self.do('reference')
        self.assertEqual(self.d.latest()['state'][7],opening)
        self.assertTrue(self.app.motion.calls)

    def test_sdk_error_locks_and_no_replay(self):
        self.take()
        sent = []
        def lost(q,speed):
            sent.append(q)
            raise RuntimeError('lost acknowledgement')
        self.d.movej = lost
        v=self.do('translate',error=True,axis='Y',amount=5)
        self.assertEqual(v['allowed'],{'finish'})
        self.assertEqual(len(sent),1)
        self.assertEqual(self.app.motion.calls[-1]['kind'],'slow_stop')
        self.do('finish')
        self.assertEqual(self.records()[-1]['phase'],'locked')

    def test_handover_waits_for_delayed_opening_without_reissuing(self):
        self.begin()
        sent = []
        opening, original = self.d.grip, self.d.latest
        arrived = Event()

        def delayed(target):
            sent.append((target, perf_counter()))
            self.assertTrue(self.app.submit('manual'))

        def feedback():
            with self.d._lock:
                if sent and not arrived.is_set() and perf_counter()-sent[0][1] > .22:
                    opening(sent[0][0])
                    arrived.set()
                return original()

        self.d.grip, self.d.latest = delayed, feedback
        self.assertTrue(self.app.submit('coarse', confirmed=True))
        self.assertEqual(self.wait()['stage'], '人工判断中')
        self.assertTrue(arrived.is_set())
        self.assertEqual(len(sent),1)
        self.assertEqual(self.app.motion.calls[-1]['kind'],'grip')
        self.assertEqual(self.app.view()['opening'],sent[0][0])

    def test_no_motion_and_retry(self):
        self.connect()
        self.d.motion = False
        original = self.d.infer
        self.d.infer = lambda p: np.zeros((2,3))
        v = self.do('mark',error=True,reset_batch='check')
        self.assertTrue(v['error'])
        self.d.infer = original
        v = self.do('refresh')
        self.assertFalse(v['allowed'] & (CORRECT|{'coarse','manual'}))
        self.assertFalse(self.app.submit('coarse',confirmed=True))
        self.do('finish')
        self.assertFalse(any(r['event']=='dispatch' for r in self.records()))

    def test_lost_terminal_photo_never_allows_second_grasp(self):
        from .motion import Wait
        self.take()
        self.do('grip',target=90,grasp=False)
        original = self.app._fresh
        def sensor(since):
            if self.app.phase=='grasp':
                raise Wait('终态缺图')
            return original(since)
        self.app._fresh = sensor
        v = self.do('grip',target=1,grasp=True,error=True)
        self.assertEqual(v['allowed'],{'finish'})
        self.do('finish')
        self.assertTrue(review(self.d.folder)['incomplete'])

    def test_temporary_prediction_failure_retains_manual_control(self):
        self.take()
        original = self.d.infer
        def failed(p):
            raise TimeoutError('simulated delay')
        self.d.infer = failed
        self.do('refresh',error=True)
        self.assertNotIn('reference',self.app.view()['allowed'])
        self.assertIn('refresh',self.app.view()['allowed'])
        self.d.infer = original
        self.do('refresh')
        self.assertIn('translate',self.app.view()['allowed'])

    def test_stop_during_gripper_call_prevents_auto_resume(self):
        self.take()
        entered, resume = Event(), Event()
        old = self.d.grip
        def hold(target):
            entered.set()
            resume.wait(2)
            old(target)
        self.d.grip = hold
        self.assertTrue(self.app.submit('grip',confirmed=True,ref_id=self.app.view()['ref_id'],
                                      speed=2,target=100,grasp=False))
        self.assertTrue(entered.wait(2.))
        self.app.submit('stop')
        resume.set()
        self.assertEqual(self.wait(error=True)['allowed'],{'finish'})
        self.assertEqual(len(self.app.motion.calls),1)
