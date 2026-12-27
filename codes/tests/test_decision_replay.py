"""Synthetic examples only, separate from any field evidence."""
from copy import deepcopy
import unittest

from pinexp.mbrl import replay
from pinexp.mbrl.rounds import START, SKILLS, after_check, fit_round


def artificial():
    versions = dict(base='toy', perception='toy-camera', skills='toy-skills', protocol='toy-v1')
    cfg = dict(versions=versions, synthetic=True, probe_s=1, min_action_s=2, min_count=1,
               horizon_s=6, training_batches=['toy'], held_out_batches=['reserved'])
    rows = []
    for before in (0, 1):
        for action in SKILLS:
            step = dict(episode_id=f'toy-{before}-{action}', condition='natural', batch='toy',
                        split='train', action=action, before=before, dispatched=True, independent=True,
                        propensity=1/3, synthetic=True, collector=START, round=0, complete=True,
                        assisted=False, versions=versions)
            if action == 'check':
                step.update(done=False, after=before, evidence=before, elapsed_s=1)
            else:
                step.update(done=True, success=before == int(action=='advance'), elapsed_s=2)
            rows.append(step)
    return cfg, rows


def make_record(cfg):
    r = replay.template()
    r.update(episode_id='toy-test', source='autonomous', synthetic=True, batch='toy',
             split='train', condition='natural', source_ref='toy/log', collector=START,
             round=0, closure_status='first_close_confirmed')
    d = r['decision']
    d.update(cutoff_s=4, closure_s=3.95, closure_ref='toy/close', remaining_s=4,
             first_close_confirmed=True, controller_ready_ref='toy/free',
             versions=cfg['versions'].copy(), calibrated_by='toy-only',
             allowed=list(SKILLS), belief=[.5,.5,0,0])
    for channel, s in d['signals'].items():
        s.update(first_s=3.9, last_s=4, ref='toy/'+channel, first_index=0, last_index=1, valid=True)
    r['execution'].update(selected='regrasp', source='toy-random', propensity=1/3,
                          dispatched=True, actual='regrasp', dispatch_s=4.1, elapsed_s=2,
                          dispatch_ref='toy/log/4')
    r['review'].update(before=0, done=True, success=True, complete=True, assisted=False,
                       independent=True, witness_ref='toy/witness')
    return r


class DecisionReplayTests(unittest.TestCase):
    def setUp(self):
        self.cfg, self.rows = artificial()
        self.snapshot = fit_round(self.cfg, self.rows)
        self.row = make_record(self.cfg)
        self.input = self.row["decision"]

    def advise(self):
        return replay.replay(self.snapshot, self.input, synthetic=True)

    def test_advice_can_differ_from_realized_random_assignment(self):
        self.row['advice'] = self.advise()
        self.assertEqual(self.row['advice']['first'], 'check')
        self.assertEqual(self.row['execution']['actual'], 'regrasp')
        self.assertEqual(replay.audit(self.row), [])
        self.row['execution']['actual'] = 'advance'
        self.assertIn('selection_dispatch_mismatch', replay.audit(self.row))

    def test_advice_never_becomes_dispatch(self):
        self.row['execution'] = replay.template()['execution']
        prev = deepcopy(self.row)
        self.assertEqual(self.advise()['first'], 'check')
        self.assertEqual(self.row, prev)
        self.assertIn('no_verified_dispatch', replay.audit(self.row))

    def test_only_past_inputs_and_no_unknown_keys(self):
        for channel in replay.CHANNELS:
            with self.subTest(channel=channel):
                s = self.input['signals'][channel]
                s['last_s'] = 4.00001
                with self.assertRaises(ValueError):
                    self.advise()
                s['last_s'] = 4
                s['valid'] = False
                with self.assertRaises(ValueError):
                    self.advise()
                s['valid'] = True
        self.input['signals']['wrench']['success'] = True
        with self.assertRaises(ValueError):
            self.advise()

    def test_label_isolation(self):
        before = self.advise()
        self.row['review'].update(before=1, success=False, assisted=True)
        self.assertEqual(self.advise(), before)
        self.input['review'] = self.row['review']
        with self.assertRaises(ValueError):
            self.advise()

    def test_missing_close_or_no_time_between_close_and_action(self):
        self.row['closure_status'] = 'no_measured_closing'
        self.row['execution']['dispatch_s'] = 4
        reasons = replay.audit(self.row)
        self.assertIn('no_confirmed_decision_boundary', reasons)
        self.assertIn('not_before_dispatch', reasons)
        for v in (None, 4.01, 5):
            self.input['closure_s'] = v
            with self.assertRaises(ValueError):
                self.advise()

    def test_locator_alone_is_not_a_decision_boundary(self):
        self.input['first_close_confirmed'] = False
        with self.assertRaises(ValueError):
            self.advise()
        self.input['first_close_confirmed'] = True
        self.input['controller_ready_ref'] = None
        with self.assertRaises(ValueError):
            self.advise()

    def test_reject_mixed_versions_and_sources(self):
        with self.assertRaises(ValueError):
            replay.replay(self.snapshot, self.input, synthetic=False)
        self.input['versions']['skills'] = 'future'
        with self.assertRaises(ValueError):
            self.advise()

    def test_refuse_unseen_belief_or_missing_ability(self):
        self.input['belief'] = [.5, .49, .01, 0]
        answer = self.advise()
        self.assertEqual(answer['first'], 'help')
        self.assertIn('outside_constrained_support', replay.audit(self.row))
        self.input['belief'] = [.5, .5, 0, 0]
        self.input['allowed'] = []
        self.assertEqual(self.advise()['first'], 'help')
        self.assertIn('selection_not_allowed', replay.audit(self.row))
        self.input['calibrated_by'] = ''
        with self.assertRaises(ValueError):
            self.advise()

    def test_check_may_be_terminal_or_lead_to_new_evidence(self):
        a = self.advise()
        self.assertEqual(after_check(a, 0, 1, allowed=SKILLS, terminal=False), 'regrasp')
        self.assertEqual(after_check(a, 1, 1, allowed=SKILLS, terminal=False), 'advance')
        self.assertEqual(after_check(a, 1, 1, allowed=[], terminal=False), 'help')
        self.assertEqual(after_check(a, None, .5, allowed=[], terminal=True), 'stop')
        self.row['execution'].update(selected='check', actual='check', elapsed_s=1)
        self.row['review'].update(after=0, evidence=4, done=False, success=None)
        self.assertEqual(replay.audit(self.row), [])
        self.row['review']['success'] = False
        self.assertIn('missing_or_invalid_outcome', replay.audit(self.row))

    def test_no_false_negatives_from_incomplete_evidence(self):
        self.row['review'].update(assisted=True, success=None, independent=False)
        self.row['execution'].update(propensity=None)
        reasons = replay.audit(self.row, duplicate=True)
        for missing in ('assisted','missing_or_invalid_outcome','no_independent_witness',
                        'missing_propensity','duplicate_episode'):
            self.assertIn(missing, reasons)
        self.assertIsNone(self.row['review']['success'])

    def test_existing_fit_refuses_corrupt_synthetic_examples(self):
        for change in [dict(dispatched=False), dict(assisted=True), dict(success=None),
                       dict(versions={}), dict(episode_id=self.rows[1]['episode_id']),
                       dict(batch='reserved'), dict(propensity=None), dict(independent=False)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fit_round(self.cfg, [self.rows[0] | change] + self.rows[1:])


if __name__ == '__main__':
    unittest.main()
