"""Synthetic software tests. Identical wrist images and contradictory side views."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from pinexp.design import digest
from pinexp.v3 import front, visual, session, rounds
from tests.test_v3_front import config as original


def config():
    c = original()
    for name in ('scale','near'):
        del c[name]
    c['reward']['potential'] = 0
    c.update(schema=visual.SCHEMA,limit=[1.]*7,action_radius=0.,radius=.18,
             visual=dict(segment_length=2, pose_scale_deg=[1.]*7,reference_scale_deg=[1.]*7,
                         views={k:dict(size_wh=[224,224],crop_xyxy=[0,0,224,224])
                                for k in visual.VIEWS},catalog_deg=[[-.4]+[0.]*6,[.4]+[0.]*6]))
    c['versions'].update(perception=digest(c['visual']),tool='toy-rig-1')
    return c


def options(c):
    return [visual.choice('refine',d) for d in c['visual']['catalog_deg']]+[
        visual.choice('observe'),visual.choice('close')]


def packet(c, t, seq, side, choices, q=0., opening=101):
    frames={k:np.full((224,224,3),10 if k=='hand' else side,np.uint8) for k in visual.VIEWS}
    state=np.zeros(56)
    state[0],state[7]=q,opening
    ref=np.zeros((2,13))
    ref[:,0]=q
    return dict(time_s=t,feedback_s=t,frame_s=dict.fromkeys(visual.VIEWS,t),frames=frames,
                state56=state,seq=seq,target='pull_out_lu',reference=ref,timing_score=None,
                options=choices,profile=c['versions']['perception'],timing_version=None)


def trial(path,c,which,draw,*,wrong=False,snap=None):
    assert c['synthetic'] is True
    eid=path.name
    first=packet(c,.06,4,(20,230)[which],options(c))
    s=session.Session(path,c,episode_id=eid,batch='f1' if snap else 'f0',split='train',
                      deadline_s=6.25,initial=first,source='autonomous',snapshot=snap)
    q=0.
    for j in range(2):
        item=s.propose(draw=draw if j==0 else 0)
        act=item['proposal']
        close, move=act['mode']=='close', act['mode']=='refine'
        q+=act['delta'][0]
        lo,hi=(8,16) if close else (5,6)
        dispatch,ack=(.125,.13) if close else (.065,.07)
        receipt=dict(id=item['id'],dispatch_s=dispatch,ack_s=ack,actual=act,accepted=True,
                     first_seq=lo,last_seq=hi,start_s=(lo-1)/50,end_s=(hi-1)/50,
                     settled=True,closed=close,protected=False,assisted=False)
        joints=np.zeros((int(move),7))
        commands=dict(id=item['id'],mode=act['mode'],delta=act['delta'],joints_deg=joints,
                      returned_s=[ack] if move else [],gripper=[1] if close else [],
                      gripper_s=[ack] if close else [])
        if move:
            joints[0,0]=q+int(wrong)
            commands['planned_joints_deg']=joints
        seq=np.arange(lo,hi+1)
        state=np.zeros((len(seq),56))
        state[:,0]=q
        state[:,7]=[68,24]+[1]*7 if close else [101]*2
        end=packet(c,.3,16,120,[],q,1) if close else packet(c,.1,6,(20,230)[which],[visual.choice('close')],q)
        s.record(receipt,commands,dict(seq=seq,received_s=(seq-1)/50,state56=state),end)
        if close:
            break
    review=dict(independent=True, complete=True, protected=False, assisted=False,ref=eid+'/oracle',
                first='held' if q==(-.4,.4)[which] else 'empty')
    session.save(path/'review.json',dict(seal=digest(session.read(path,c)),review=review,
                                         provenance='synthetic_oracle'))
    return path


def run(out, hybrid=False):
    out.mkdir()
    c=config()
    session.save(out/'config.json',c)
    raw=[trial(out/f'pilot-{i}-{j}',c,i,j) for i in range(2) for j in range(4)]
    first=rounds.fit(c,raw)
    session.save(out/'fit.json',first)
    trained=rounds.export(first)
    more=[trial(out/f'new-{i}',c,i,0,snap=trained) for i in range(2)]
    last=rounds.fit(c,more,previous=first)
    session.save(out/'update.json',last)
    snap=rounds.export(last)
    session.save(out/'front.json',snap)
    models=[snap]
    if hybrid:
        h=rounds.fit(c,raw,algorithm='hybrid-iql',iterations=320)
        session.save(out/'hybrid.json',h)
        models.append(rounds.export(h))
    report=dict(synthetic=True,metric_depth=False,unit='joint_deg',hardware=False,
                initial=rounds.summary(first),update=rounds.summary(last),choices={})
    for model in models:
        report['choices'][model['model']['algorithm']]=[
            front.choose(model,session.read(d,c)['initial']) for d in more]
    session.save(out/'results.json',report)
    return report


class VisualTest(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.path=Path(t.name)
        self.c=config()

    def test_masked_choices(self):
        report=run(self.path/'out')
        self.assertEqual(report['update']['total_steps'],18)
        for i,r in enumerate(report['choices']['masked-fqi']):
            self.assertEqual(r['action'],options(self.c)[i])

    def test_joint_evidence(self):
        with self.assertRaisesRegex(ValueError,'endpoint disagrees'):
            trial(self.path/'bad',self.c,0,0,wrong=True)
        self.assertIsNone(session.fit(self.c,[self.path/'bad'])['snapshot'])

    def test_forbid_metric_reward_and_mixed_actions(self):
        with self.assertRaises(ValueError):
            front.vector(self.c,front.action('close'))
        with self.assertRaises(ValueError):
            front.vector(self.c,visual.choice('refine',[.1]*7))
        self.c['reward']['potential']=1
        with self.assertRaises(ValueError):
            front.config(self.c)

    def test_replay_and_unknown(self):
        path=trial(self.path/'a',self.c,0,0)
        snap=rounds.export(rounds.fit(self.c,[path]))
        s=session.read(path,self.c)['initial']
        self.assertNotIn('error',s)
        self.assertEqual(front.choose(snap,s)['action'],options(self.c)[0])
        s['visual']=[255]*visual.FEATURES
        self.assertIsNone(front.choose(snap,s)['action'])
        f=path/'0000-input.npz'
        f.write_bytes(f.read_bytes()+b'x')
        self.assertIsNone(session.fit(self.c,[path])['snapshot'])

    def test_crop_and_timestamp(self):
        for issue in ('frame','cutoff','profile'):
            p=packet(self.c,.06,4,20,options(self.c))
            if issue=='frame':
                p['frames']['left']=p['frames']['left'][:4]
            if issue=='cutoff':
                p['frame_s']['right']=.07
            if issue=='profile':
                p['profile']='mismatch'
            with self.assertRaises(ValueError):
                session.observation(self.path,len(list(self.path.iterdir())),p,6.25,config=self.c)


    def test_conflicting_outcomes_do_not_depend_on_file_order(self):
        act=visual.choice('close')
        scores=[]
        for order in ([0,1,2],[2,1,0],[1,0,2]):
            rows=[dict(batch=('a','a','b')[i],action=act,x=[0.]) for i in order]
            values=np.asarray([(-1.,1.,1.)[i] for i in order])
            k=front._kernel(self.c,rows,np.zeros(1),act)
            scores.append(front._value(k,values))
        self.assertEqual(scores,[.5,.5,.5])

    def test_no_arbitrary_first_option(self):
        paths=[trial(self.path/str(i),self.c,0,i) for i in range(2)]
        snap=rounds.export(rounds.fit(self.c,paths))
        snap['model']['q']=[1.]*len(snap['rows'])
        snap['version']=digest({k:v for k,v in snap.items() if k!='version'})
        s=session.read(paths[0],self.c)['initial']
        for options_list in (s['options'],s['options'][::-1]):
            result=front.choose(snap,dict(s,options=options_list))
            self.assertIsNone(result['action'])
            self.assertEqual(result['reason'],'ambiguous')
