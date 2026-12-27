"""Integration with the real candidate reader, synthetic bridge and evaluation."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from copy import deepcopy
import numpy as np

from pinexp.design import digest, load_json
from pinexp.v3 import contact, flow, front, rounds, session, cycle
from pinexp.rl_bridge import runtime
from tests.test_bridge_port import bind
from tests.test_bridge_runtime import ToyPort, inputs
from tests.test_bridge_capture import capture
from tests import test_v3_front as local, test_v3_contact as rear

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'v3-toy'
CRITERIA = dict(hold_s=.5, retries=1, horizon_s=6.25, protocol=PROTOCOL)


class ReplayOwner:
    """Deterministic feedback tape for a known supported synthetic alignment."""
    synthetic = True

    def __init__(self, path, c, eid, *, error=None):
        self.episode, self.config, self.path = eid, c, path
        self.data = session.read(path, c)
        self.index, self.aborted, self.retired = 0, False, False
        self.error = error

    def _input(self, s):
        data = session._read(self.path/f'{self.index:04d}-input.npz',s['ref'])
        p = local.packet(s['time_s'],s['seq'],0,s['options'],opening=s['opening'])
        p.update(error=s['error'],state56=data['state56'],reference=data['reference'])
        self.time=s['time_s']
        return p

    def capture(self):
        return self._input(self.data['initial'])

    def check_latch(self):
        if self.aborted or self.error=='stop':
            raise ValueError('stopped')

    def clock(self):
        return self.time+(1 if self.error=='late' else 0)

    def execute(self, item):
        assert not self.retired and not self.aborted
        i=self.index
        step = self.data['steps'][i]
        receipt=load_json(self.path/f'{i:04d}-receipt.json')
        assert receipt['actual']==item['proposal']
        receipt['id']=item['id']
        self.index+=1
        if self.error=='timeout':
            raise TimeoutError('unknown ack')
        cmd,fb=(session._read(self.path/f'{i:04d}-{label}s.npz' if label=='command'
                              else self.path/f'{i:04d}-feedback.npz', step['receipt'][label+'_ref'])
                for label in ('command','feedback'))
        cmd['id']=item['id']
        return receipt,cmd,fb,self._input(step['after'])

    def retire(self):
        self.retired=True

    def abort(self):
        self.aborted=True


def run_test_episode(out, c, snap, cfg, posterior, eid, tape):
    owner = ReplayOwner(tape,c,eid)
    trace = cycle.run(out/'front-test',owner=owner,config=c,episode_id=eid,batch='locked',
                      split='eval',deadline_s=6.25,snapshot=snap)
    assert owner.retired and not owner.aborted
    toy = ToyPort(eid,.8,1)
    folder=out/'rear-test'
    folder.mkdir()
    _, toy.opening['signals']=capture(toy,folder)
    transfer = cycle.transfer(trace,protocol=PROTOCOL,capture=toy.capture,posterior_config=cfg)
    toy.capture = transfer.pop('capture')
    opts = inputs(toy,snapshot=posterior,split='eval')
    opts.update(transfer,config=deepcopy(cfg))
    opts['release']['versions']=deepcopy(cfg['versions'])
    bind(toy,opts)
    session.save(folder/'snapshot.json',posterior)
    runtime.run(folder/'bridge.jsonl',**opts)
    return flow.join(out/'front-test',snap,folder,PROTOCOL,parent=posterior)


def combined(out, *, full=False):
    """No hardware or learning from historical outcomes. Use isolated, invented worlds."""
    out = Path(out)
    out.mkdir(exist_ok=False)
    c = local.config()
    session.save(out/'config.json', c)
    paths = local.batch(out,c)
    first = rounds.fit(c,paths)
    session.save(out/'front-0.json', first)
    other = local.batch(out,c,snapshot=first['snapshot'])
    second = rounds.fit(c,other,previous=first)
    session.save(out/'front-1.json', second)
    snap = rounds.export(second)
    session.save(out/'front.json',snap)
    metrics = {}
    if full:
        hybrid = rounds.fit(c,paths,algorithm='hybrid-iql',iterations=320)
        session.save(out/'hybrid.json',hybrid)
        h = rounds.export(hybrid)
        for i,side in [(0,'left'),(4,'right')]:
            s = session.read(paths[i],c)['initial']
            metrics[side] = {m['model']['algorithm']:front.choose(m,s) for m in (snap,h)}
    params = dict(front_version=snap['version'],protocol=PROTOCOL)
    cfg = rear.make_config(**params)
    session.save(out/'rear-config.json',cfg)
    dirs = rear.initial(out,cfg)
    b0 = contact.fit(cfg,dirs,**params)
    contact.save(b0,out/'contact-0.json')
    subsequent = []
    for state in (0,1):
        eid = 'update-'+str(state)
        rear.episode(out/eid,cfg,episode_id=eid,batch='train-1',state=state,
                     score=.5,snapshot=b0['snapshot'])
        subsequent.append(out/eid)
    b1 = contact.fit(cfg,subsequent,previous=b0,**params)
    contact.save(b1,out/'contact-1.json')
    posterior = contact.freeze(b1,out/'posterior.json')
    manifest = flow.freeze(snap,b1,**CRITERIA)
    session.save(out/'criteria.json',CRITERIA)
    session.save(out/'frozen.json',manifest)
    eid = 'joined'
    linked = run_test_episode(out,c,snap,cfg,posterior,eid,other[1])
    session.save(out/'joined.json',linked)
    start = dict(episode_id=eid,batch='locked',synthetic=True,freeze=manifest['version'],
                 eligible=True,reason=None,front=True,first='held',handoff=True,posterior=True,
                 assisted=False,correct=True,out=True,held_s=.8,elapsed_s=5.,retries=0,ref='invented-1')
    starts = [start,dict(start,episode_id='never-closed',ref='invented-2',first='not_closed',
                         handoff=False,posterior=False,correct=None,out=False,held_s=None),
              dict(start,episode_id='unknown',ref='invented-3',first='unknown',
                   handoff=False,posterior=False,out=None,held_s=None)]
    session.save(out/'starts.json',starts)
    evaluation = flow.evaluate(manifest,starts)
    session.save(out/'evaluation.json',evaluation)
    report = dict(synthetic=True, hardware_access=False, front_rounds=[rounds.summary(x) for x in (first,second)],
                  contact_rounds=[contact.summary(x) for x in (b0,b1)], decisions=metrics,
                  joined=linked, evaluation=evaluation)
    session.save(out/'results.json',report)
    return report


class FlowCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)/'exercise'
        cls.result=combined(cls.root)
        cls.front=load_json(cls.root/'front.json')
        cls.frozen=load_json(cls.root/'frozen.json')

    def test_joint_replay(self):
        self.assertEqual(self.result['joined']['deadline_s'],6.25)
        self.assertEqual(self.result['joined']['actual'],['check','advance'])
        self.assertEqual(self.result['evaluation']['success_bounds'],[1/3,2/3])
        self.assertEqual(self.result['front_rounds'][1]['total_steps'],18)
        self.assertEqual(self.result['contact_rounds'][1]['cumulative_accepted'],8)

    def test_no_retry_or_unauthorized_field(self):
        c=local.config()
        for why, calls in [('timeout',1), ('late',0), ('stop',0)]:
            owner=ReplayOwner(self.root/'newright0',c,'aborted',error=why)
            with self.assertRaises((ValueError,TimeoutError)):
                cycle.run(self.root/why,owner=owner,config=c,episode_id='aborted',
                          batch='locked',split='eval',deadline_s=6.25,snapshot=self.front)
            self.assertTrue(owner.aborted)
            self.assertEqual(owner.index,calls)
            self.assertTrue((self.root/why/'interrupted.json').exists())
        owner.synthetic=False
        c['synthetic']=False
        owner.release={}
        with self.assertRaisesRegex(ValueError,'field release'):
            cycle.run(self.root/'field',owner=owner,config=c,episode_id='aborted',
                      batch='locked',split='eval',deadline_s=6.25,snapshot=self.front)
        self.assertFalse((self.root/'field').exists())

    def test_wrong_protocol(self):
        with self.assertRaisesRegex(ValueError,'unbound'):
            flow.join(self.root/'front-test',self.front,self.root/'rear-test','wrong',
                      parent=load_json(self.root/'posterior.json'))

    def test_split_and_unknown(self):
        start=load_json(self.root/'starts.json')[0]
        for pair in ([start,start],[dict(start,batch='f0')],[dict(start,synthetic=False)]):
            with self.assertRaises(ValueError):
                flow.evaluate(self.frozen,pair)
        for k,v in [('held_s',0),('elapsed_s',6.26),('retries',2),('assisted',True)]:
            self.assertEqual(flow.evaluate(self.frozen,[dict(start,**{k:v})])['totals']['failure'],1)
        self.assertIsNone(flow.evaluate(self.frozen,[dict(start,eligible=False,reason='preflight')])['success_bounds'])

    def test_no_data(self):
        with TemporaryDirectory() as td:
            path=Path(td)
            report=rounds.fit(local.config(),[path])
            with self.assertRaises(ValueError):
                rounds.export(report)
            with self.assertRaises(ValueError):
                rounds.fit(local.config(),[path],previous=report)

    def test_disallow_history_rewrite(self):
        report=load_json(self.root/'front-0.json')
        report['history'][0]['audit'][0]['count']=100
        with self.assertRaises(ValueError):
            rounds.replay(report)

    def test_real_reader_toy_candidate(self):
        pattern='work/offline/20261225-19-v3-transition/results/synthetic/SIM_preclose/*_run_*'
        folders=list(ROOT.glob(pattern))
        if len(folders)!=1:
            self.skipTest('archived fixture absent')
        result = preview(folders[0],self.front,self.root/'preview')
        self.assertFalse(result['dispatched'])
        self.assertTrue(result['original_reference_retired'])
        self.assertEqual(result['decision']['action'],local.HI)


class Identity:
    """Toy kinematics; test wiring only."""
    def fk(self,q):
        return np.eye(4)


def preview(folder,snap,out):
    from pinexp.v3.transition import load_candidate
    example=load_candidate(folder)
    projections,center,axis={},{},{}
    for k, shift in zip(session.VIEWS, (-.1,0.,.1)):
        matrix=np.eye(3,4)
        matrix[0,3]=shift
        matrix[2,3]=1
        projections[k]=matrix.tolist()
        center[k]=[shift+.001,0.]
        axis[k]=[shift+.002,0.]
    views=dict(episode_id=example['episode_id'],seq=example['record']['feedback_seq'],
               perception='toy',tool='unit-frame',target='pull_out_lu',projection=projections,
               centers=center,axes=axis,min_angle_rad=.01,max_reprojection_px=.001,history_version=None)
    return flow.preview(folder,snap,deadline_s=example['cutoff_s']+6.19,tool=Identity(),
                        views=views,options=[local.LO,local.HI,local.LOOK,local.CLOSE],
                        length=1,history_model=None,audit_dir=out)
