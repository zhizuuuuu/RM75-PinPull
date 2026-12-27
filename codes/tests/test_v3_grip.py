"""Artificial scores on manufactured state56 windows. No device or field labels."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from pinexp.design import digest
from pinexp.v3 import grip
from tests.test_bridge_runtime import ToyPort
from tests.test_bridge_capture import capture, packets


def config():
    return dict(synthetic=True, versions=dict(base='toy-base',front='toy-front',tool='toy-tool',
                constraint='toy-gate',protocol='toy-protocol'),
                closure=ToyPort('fixture').opening['proof']['config'],
                batches=dict(model=['M'], calibration=['C'], validation=['V'], constraint=['G']),
                max_age_s=.20,bins=2,min_count=1,max_brier=.1,max_gap=.3)


def sample(folder, eid, batch, relation):
    p = ToyPort(eid)
    frames, states = packets(p)
    for i,state in enumerate(states):
        if i >= 9:
            state.raw_state[44] = 2. if relation else .25
            state.raw_state[13] = 3. if relation else 1.
    capture(p,folder,(frames,states))
    path = folder/(eid+'.npz')
    return dict(episode_id=eid,synthetic=True,batch=batch,versions=config()['versions'],
                archive=str(path),sha256=sha256(path.read_bytes()).hexdigest(),
                proof=p.opening['proof'],constraint=p.opening['observation']['constraint'],
                score_s=.33,cutoff_s=.34)


def fixture(folder):
    c, rows = config(), []
    for split in grip.SPLITS:
        batch, = c['batches'][split]
        for i in range(4):
            eid = batch+str(i)
            s = sample(folder,eid,batch,i%2)
            label = dict(episode_id=eid, input_digest=digest(s), independent=True,
                         provenance='synthetic_oracle', witness_ref=eid+'/oracle',relation=i%2)
            rows.append(dict(input=s, split=split,label=label))
    return c,rows


class GripTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg,self.rows = fixture(self.root)

    def test_score_calibrate_and_resolve(self):
        b = grip.fit(self.cfg,self.rows)
        self.assertEqual(b['calibration']['failures'],[])
        b = json.loads(json.dumps(b))
        for i in (0,1):
            v = grip.resolve(b,sample(self.root,'fresh'+str(i),'unseen',i))
            self.assertEqual(v['belief'][2:],[0.,0.])
            self.assertEqual(v['belief'][1],(.25,.75)[i])
            self.assertEqual(v['calibrated_by'],b['calibration']['version'])
            self.assertEqual(v['observation']['perception'],b['model']['version'])

    def test_no_label_leakage_or_development_reuse(self):
        b = grip.fit(self.cfg,self.rows)
        s = sample(self.root,'new','N',0)
        for candidate in [dict(s,relation=1),dict(s,synthetic=False),dict(s,score_s=.35),
                          dict(s,cutoff_s=.31),dict(s,batch='V'),dict(s,episode_id='M0'),
                          dict(s,versions=dict(s['versions'],tool='other')),
                          dict(s,constraint=dict(s['constraint'],independent=False)),
                          dict(s,constraint=dict(s['constraint'],at_s=.55))]:
            with self.assertRaises(ValueError):
                grip.resolve(b,candidate)
        b['model']['w'][0] += 1
        with self.assertRaisesRegex(ValueError,'changed'):
            grip.resolve(b,s)

    def test_wrong_review_and_batch(self):
        for update in [dict(relation=None),dict(provenance='operator'),dict(independent=False),
                       dict(witness_ref='C0/oracle'),dict(witness_ref='M0/socket'),
                       dict(input_digest='other')]:
            rows = deepcopy(self.rows)
            rows[0]['label'].update(update)
            with self.assertRaises(ValueError):
                grip.fit(self.cfg,rows)
        with self.assertRaises(ValueError):
            grip.fit(self.cfg,self.rows+self.rows[:1])
        self.cfg['batches']['validation'].append('M')
        with self.assertRaises(ValueError):
            grip.fit(self.cfg,self.rows)

    def test_corrupt_or_disordered_archive(self):
        b = grip.fit(self.cfg,self.rows)
        s = sample(self.root,'fresh','new',1)
        p = Path(s['archive'])
        with np.load(p,allow_pickle=False) as archive:
            raw = dict(archive)
        for field in ('sequence','received_at_s','state56','input_cutoff_s'):
            altered = deepcopy(raw)
            if field=='state56':
                altered[field][7,7] += 1
            elif field=='input_cutoff_s':
                altered[field] = np.asarray(.38)
            else:
                altered[field][3] = altered[field][2]
            np.savez(p,**altered)
            with self.assertRaises(ValueError):
                grip.resolve(b,dict(s,sha256=sha256(p.read_bytes()).hexdigest()))

    def test_failed_validation_abstains_without_changing_training(self):
        first = grip.fit(self.cfg,self.rows)
        for r in self.rows:
            if r['split']=='validation':
                r['label']['relation'] = 1-r['label']['relation']
        bad = grip.fit(self.cfg,self.rows)
        self.assertEqual(first['model'],bad['model'])
        self.assertIn('validation_brier',bad['calibration']['failures'])
        with self.assertRaisesRegex(ValueError,'validation'):
            grip.resolve(bad,sample(self.root,'z','N',1))


if __name__=='__main__':
    unittest.main()
