"""Archived synthetic transactions only. No device adapters or field authorizations."""
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp.design import digest, load_json, require
from pinexp.mbrl import rounds
from pinexp.rl_bridge import runtime, training
from pinexp.v3 import contact
from tests.test_bridge_capture import capture
from tests.test_bridge_port import bind
from tests.test_bridge_runtime import ToyPort, inputs, review
from tests.test_mbrl_rounds import config as toy_config


FRONT = digest({'synthetic': True, 'fixture': 'v3-front'})
PROTOCOL = 'synthetic-contact-v3'


def make_config(front_version, protocol, *, training_batches=None, held_out_batches=None,
                base='mock-135000', horizon_s=6):
    cfg = toy_config(horizon_s=horizon_s)
    cfg['versions'].update(base=base, protocol=contact.protocol_id(front_version, protocol))
    if training_batches is not None:
        cfg['training_batches'] = list(training_batches)
    if held_out_batches is not None:
        cfg['held_out_batches'] = list(held_out_batches)
    return cfg


def episode(folder, config, *, episode_id, batch, state, draw=0, snapshot=None, deadline_s=6.25,
            split='train', score=None, evidence=None):
    """Deterministic artificial oracle and toy port. Return the unlabelled online row."""
    require(config['synthetic'] is True and state in (0,1), 'synthetic fixture only')
    require(Path(episode_id).name == episode_id and episode_id not in ('.','..'), 'invalid episode')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    toy = ToyPort(episode_id, (.8 if state else .2) if score is None else score,
                  state if evidence is None else evidence)
    _, toy.opening['signals'] = capture(toy, folder)
    options = inputs(toy, snapshot=snapshot, split=split, draw=draw)
    options.update(config=deepcopy(config), batch=batch, deadline_s=deadline_s)
    options['release']['versions'] = deepcopy(config['versions'])
    bind(toy, options)
    if snapshot is not None:
        training.save(snapshot, folder/'snapshot.json')
    raw = runtime.run(folder/'bridge.jsonl', **options)
    if split == 'train':
        labels = review(raw, state)['review']
        labels['evidence'] = raw['trace']['legs'][0]['result']['evidence']
        training.save(dict(episode_id=episode_id, seal=raw['trace']['seal'],
                           provenance='synthetic_oracle', review=labels), folder/'annotation.json')
    return raw


def initial(root, cfg):
    dirs = []
    for state in (0, 1):
        for j, action in enumerate(rounds.SKILLS):
            key = f'initial-{state}-{action}'
            episode(root/key, cfg, episode_id=key, batch='train-0', state=state, draw=j)
            dirs.append(root/key)
    return dirs


class ContactTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.cfg = make_config(FRONT, PROTOCOL)

    def fit(self, paths, previous=None):
        return contact.fit(self.cfg, paths, front_version=FRONT, protocol=PROTOCOL, previous=previous)

    def one(self, key='one', **kwargs):
        p = self.root/key
        options = dict(episode_id=key, state=1, batch='train-0')
        episode(p, self.cfg, **(options | kwargs))
        return p

    def test_two_rounds_freeze_and_replay(self):
        paths = initial(self.root, self.cfg)
        first = self.fit(paths)
        self.assertEqual(first['snapshot']['n'], 6)
        contact.save(first, self.root/'bundle.json')
        stored = contact.load(self.root/'bundle.json')
        self.assertEqual(first, stored)
        extra = [self.one(f'new-{i}', state=i, score=.5, snapshot=stored['snapshot'], batch='train-1')
                 for i in (0, 1)]
        child = self.fit(extra, stored)
        self.assertEqual(child['snapshot']['n'], 8)
        self.assertEqual(child['snapshot']['parent'], first['snapshot']['version'])
        self.assertEqual(child['report']['rows'][:6], first['report']['rows'])
        self.assertEqual([r['action'] for r in child['report']['rows'][6:]], ['check', 'check'])
        self.assertEqual(contact.replay(child), child)
        path = self.root/'export.json'
        contact.freeze(child, path)
        self.assertEqual(load_json(path), child['snapshot'])
        with self.assertRaises(FileExistsError):
            contact.save(first, path)
        self.assertEqual(load_json(path), child['snapshot'])
        with (paths[0]/(paths[0].name+'.npz')).open('ab') as f:
            f.write(b'corruption')
        with self.assertRaisesRegex(ValueError, 'replay'):
            contact.freeze(child, self.root/'invalid.json')
        with self.assertRaisesRegex(ValueError, 'replay'):
            self.fit([self.root/'absent'], first)

    def test_bound_before_collection(self):
        p = self.one()
        for front, protocol in ((digest('other'),PROTOCOL), (FRONT, 'changed')):
            with self.assertRaisesRegex(ValueError, 'locked'):
                contact.fit(self.cfg, [p], front_version=front, protocol=protocol)
            cfg = make_config(front, protocol)
            blocked = contact.fit(cfg, [p], front_version=front, protocol=protocol)
            self.assertIsNone(blocked['snapshot'])
            self.assertIn('experiment_config_changed', blocked['history'][0]['sources'][0]['reasons'])
        with self.assertRaisesRegex(ValueError, 'digest'):
            contact.protocol_id('front', 'normal')
        old = self.fit([p])
        self.cfg['versions']['skills'] = 'new'
        with self.assertRaisesRegex(ValueError, 'experiment'):
            self.fit([p], old)

    def test_rejections_kept_even_for_an_empty_round(self):
        p = self.one()
        (p/'annotation.json').unlink()
        rejected = self.fit([p])
        self.assertIn('missing annotation.json', contact.summary(rejected)['excluded_by_reason'])
        self.assertIsNone(contact.verify(rejected))
        with self.assertRaisesRegex(ValueError, 'no eligible'):
            contact.freeze(rejected, self.root/'invalid.json')
        self.assertFalse((self.root/'invalid.json').exists())
        wrong = self.one('reuse')
        q = self.one('other', batch='train-1')
        valid = self.fit([wrong, q], rejected)
        self.assertEqual(valid['snapshot']['n'], 1)
        self.assertEqual(valid['snapshot']['round'], 0)
        self.assertEqual(valid['report']['rows'][0]['episode_id'], 'other')
        self.assertIn('reused_batch', valid['history'][1]['sources'][0]['reasons'])
        no_new = self.fit([q], valid)
        self.assertIsNone(no_new['snapshot'])
        self.assertEqual(len(no_new['report']['rows']), 1)
        self.assertEqual(contact.replay(no_new), no_new)

    def test_corrupt_journal_self_review_and_unknown_label(self):
        missing, changed, own, unknown, valid = [self.one(k) for k in ('m','x','o','u','v')]
        (missing/'bridge.jsonl').write_text('', encoding='utf8')
        (changed/'x.npz').write_bytes(b'broken')
        for folder in (own,unknown):
            p = folder/'annotation.json'
            ann = load_json(p)
            if folder == own:
                ann['provenance'] = 'self_review'
            else:
                ann['review']['success'] = None
            p.unlink()
            training.save(ann, p)
        result = self.fit([missing, changed, own, unknown, valid])
        self.assertEqual([r['episode_id'] for r in result['report']['rows']], ['v'])
        errors = contact.summary(result)['excluded_by_reason']
        self.assertIn('missing_or_invalid_outcome', errors)
        self.assertIn('self review is not independent', errors)
        self.assertEqual(contact.replay(result), result)

    def test_duplicate_invalid_alias_disqualifies_first(self):
        p = self.one()
        q = self.one('duplicate', episode_id='one')
        (q/'annotation.json').unlink()
        result = self.fit([p, q])
        self.assertIsNone(result['snapshot'])
        self.assertIn('duplicate_episode', contact.summary(result)['excluded_by_reason'])

    def test_eval_and_wrong_parent_rejected(self):
        base = self.fit(initial(self.root,self.cfg))
        p = self.one('evaluation', snapshot=base['snapshot'], split='eval', batch='locked')
        q = self.one('update', snapshot=base['snapshot'], batch='train-1')
        (q/'snapshot.json').write_text('{}')
        blocked = self.fit([p,q], base)
        self.assertIsNone(blocked['snapshot'])
        self.assertIn('wrong archived parent snapshot', contact.summary(blocked)['excluded_by_reason'])
        self.assertEqual(len(blocked['report']['rows']), 6)

    def test_forged_policy_with_new_checksums_rejected(self):
        bundle = self.fit([self.one()])
        snap = bundle['snapshot']
        snap['model']['table']['advance'][1]['wins'] = []
        for obj in (snap,bundle['report']):
            obj.pop('version')
            obj['version'] = digest(obj)
        bundle['history'][0].update(policy_version=snap['version'],report_version=bundle['report']['version'])
        bundle.pop('version')
        bundle['version'] = digest(bundle)
        with self.assertRaisesRegex(ValueError, 'refit'):
            contact.verify(bundle)

    def test_real_mode_rejects_synthetic_trial_and_teleop(self):
        p = self.one()
        trial = self.root/'teleop'
        trial.mkdir()
        training.save(dict(kind='遥操作抓拔'), trial/'record.json')
        self.cfg['synthetic'] = False
        blocked = self.fit([p,trial])
        self.assertIsNone(blocked['snapshot'])
        self.assertEqual(contact.summary(blocked)['excluded_by_reason']['field_intake_failed'], 2)
        self.assertEqual(contact.replay(blocked), blocked)

    def test_cli_export_and_report(self):
        p = self.one()
        training.save(self.cfg, self.root/'cfg.json')
        model, out, report = [str(self.root/k) for k in ('bundle.json','model.json','report.json')]
        with redirect_stdout(StringIO()):
            contact.main(['fit','--config', str(self.root/'cfg.json'), '--front-version', FRONT,
                          '--protocol', PROTOCOL, '--out', model, str(p)])
            contact.main(['verify',model])
            contact.main(['replay',model])
            contact.main(['freeze',model,'--out',out])
            contact.main(['report',model,'--out',report])
        self.assertEqual(load_json(out), load_json(report)['snapshot'])
        self.assertEqual(load_json(out)['n'], 1)


if __name__ == '__main__':
    unittest.main()
