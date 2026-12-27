"""Small artificial trajectories, deliberately not equipment parameters."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from pinexp.design import digest, load_json
from pinexp.v3 import front, session, flow, geometry

LO, HI = front.action('refine', [-.001, 0., 0., 0.]), front.action('refine', [.001, 0., 0., 0.])
LOOK, CLOSE = front.action('observe'), front.action('close')


def config():
    return dict(schema=front.SCHEMA, synthetic=True,
                versions=dict(base='mock-135000', perception='toy', tool='unit-frame',
                              controller='no-hardware', protocol='demo-1'),
                batches=dict(train=['f0','f1','train-0','train-1'],dev=['dev'],eval=['locked']),
                horizon_s=6.25, limit=[.002]*4, near=[.005]*4, scale=[.001]*4, age_s=.12,
                neighbors=1, radius=.2, action_radius=.1, timing_version=None, gamma=.98,
                reward=dict(first=1., miss=.7, potential=.02, time=.01, effort=.02))


def packet(t, seq, x, opts, opening=101):
    raw = [0.]*56
    raw[7] = opening
    return dict(time_s=t, feedback_s=t, frame_s=dict.fromkeys(session.VIEWS, t),
                frames={k:np.full((4,4,3),i+seq,np.uint8) for i,k in enumerate(session.VIEWS)},
                seq=seq, target='pull_out_lu', state56=raw, error=[x,0.,0.,0.],
                reference=np.zeros((2,13)), actual_tcp=np.eye(4), base_tcp=np.eye(4),
                timing_score=None, options=opts, calibration='unit-frame', timing_version=None)


def episode(path, c, eid, *, x=.001, draw=1, snapshot=None, batch='f0', split='train'):
    assert c['synthetic'] is True
    s = session.Session(path, c, episode_id=eid, batch=batch, split=split, deadline_s=6.25,
                        initial=packet(.06, 4, x, [LO, HI, LOOK, CLOSE]), source='autonomous',
                        snapshot=snapshot)
    for j in range(2):
        intent = s.propose(draw=draw if j==0 else 0)
        a = intent['proposal']
        x -= a['delta'][0]
        closed = a['mode']=='close'
        move = a['mode']=='refine'
        end = packet(.3,16,x,[],1) if closed else packet(.1,6,x,[CLOSE])
        first, last = (8,16) if closed else (5,6)
        dispatch, ack = (.125,.13) if closed else (.065,.07)
        r = dict(id=intent['id'], dispatch_s=dispatch, ack_s=ack, accepted=True, actual=a,
                 first_seq=first, last_seq=last, start_s=(first-1)/50, end_s=(last-1)/50,
                 settled=True, closed=closed, protected=False, assisted=False)
        commands = dict(id=r['id'], mode=a['mode'], delta=a['delta'],
                        joints_deg=np.zeros((int(move),7)), returned_s=[ack] if move else [],
                        gripper=[1] if closed else [], gripper_s=[ack] if closed else [])
        if move:
            commands.update(planned_tcp=geometry.offset(np.eye(4), a['delta']),planned_joints_deg=[0.]*7)
        seq = np.arange(first,last+1)
        state = np.zeros((len(seq),56))
        state[:,7] = [68,24]+[1]*7 if closed else [101]*2
        s.record(r, commands, dict(seq=seq, received_s=(seq-1)/50, state56=state), end)
        if closed:
            break
    ep = session.read(path,c)
    review = dict(first='held' if abs(x)<1e-10 else 'empty', independent=True, ref=eid+'/oracle',
                  complete=True, assisted=False, protected=False)
    session.save(path/'review.json',dict(seal=digest(ep),provenance='synthetic_oracle',review=review))
    return session.reviewed(path,c)


def batch(root, c, *, snapshot=None):
    paths=[]
    for x, side in ((-.001,'left'),(.001,'right')):
        for d in range(4 if snapshot is None else 1):
            name = ('pilot' if snapshot is None else 'new')+side+str(d)
            episode(root/name, c, name, x=x, draw=d, snapshot=snapshot,
                    batch='f0' if snapshot is None else 'f1')
            paths.append(root/name)
    return paths


class FrontCase(unittest.TestCase):
    def setUp(self):
        td=TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root=Path(td.name)
        self.c=config()
        self.ep=episode(self.root/'one',self.c,'one')

    def test_first_only(self):
        rows=front.transitions(self.c,self.ep)
        self.assertTrue(rows[0]['discount'] > 0 and not rows[0]['done'])
        self.assertEqual(rows[1]['discount'],0)
        self.assertTrue(rows[1]['reward']>.9)
        self.ep['review']['first']='empty'
        self.assertLess(front.transitions(self.c,self.ep)[1]['reward'],0)

    def test_exclude(self):
        for part, key, val in [('review','first','unknown'), ('review','independent',False),
                ('review','assisted',True), ('receipt','ack_s',1.), ('receipt','actual',LOOK),
                ('receipt','closed',True), ('receipt','protected',True), ('receipt','first_seq',1),
                ('initial','received_s',.07), ('initial','remaining_s',1.), ('initial','error',None),
                ('initial','time_s',float('nan')), ('ep','config_hash','changed'),('ep','source','teleop'),
                ('ep','synthetic',False),('ep','split','eval'),('initial','target','wrong')]:
            e=deepcopy(self.ep)
            {'ep':e, 'receipt':e['steps'][0]['receipt'], 'initial':e['initial'],
             'review':e['review']}[part][key] = val
            with self.subTest(part=part,key=key):
                self.assertIsNone(front.update(self.c,[e])['snapshot'])

    def test_split(self):
        bad=deepcopy(self.ep)
        bad.update(split='eval',episode_id='eval-test')
        for other in (self.ep,bad):
            self.assertIsNone(front.update(self.c,[self.ep,other])['snapshot'])
        self.c['batches']['eval'].append('f0')
        with self.assertRaises(ValueError):
            front.config(self.c)

    def test_replay(self):
        file=self.root/'one/0000-commands.npz'
        file.write_bytes(file.read_bytes()+b'x')
        res=session.fit(self.c,[self.root/'one'])
        self.assertIn('changed',res['audit'][0]['reason'])
        self.assertIsNone(res['snapshot'])

    def test_witness(self):
        for k, v in [('provenance','self_review'),('seal','fake')]:
            f=self.root/'one/review.json'
            old=f.read_text()
            rec=load_json(f)
            rec[k]=v
            import json
            f.write_text(json.dumps(rec))
            self.assertIsNone(session.fit(self.c,[f.parent])['snapshot'])
            f.write_text(old)

    def test_fqi(self):
        paths=batch(self.root,self.c)
        snap=session.fit(self.c,paths)['snapshot']
        for i,a in ((0,LO),(4,HI)):
            self.assertEqual(front.choose(snap,session.read(paths[i],self.c)['initial'])['action'],a)
        s=deepcopy(self.ep['initial'])
        s['error'][1]=.002
        self.assertIsNone(front.choose(snap,s)['action'])
        new=batch(self.root,self.c,snapshot=snap)
        trained=session.fit(self.c,new,previous=snap)['snapshot']
        self.assertEqual((trained['round'],trained['parent'],len(trained['rows'])),(1,snap['version'],18))
        self.assertIsNone(session.fit(self.c,new,previous=trained)['snapshot'])
        trained['rows'][0]['reward']=10
        with self.assertRaises(ValueError):
            front.verify(trained)

    def test_iql(self):
        try:
            import torch
        except ImportError:
            self.skipTest('research extra needed')
        paths=batch(self.root,self.c)
        snap=session.fit(self.c,paths,algorithm='hybrid-iql',iterations=5)['snapshot']
        self.assertEqual(snap['model']['algorithm'],'hybrid-iql')
        out=front.choose(snap,self.ep['initial'])
        self.assertIn(out['action'],self.ep['initial']['options'])
        self.assertTrue(np.isfinite(out['values']).all())

    def test_record_only(self):
        d=self.root/'pending'
        s=session.Session(d,self.c,episode_id='interrupted',batch='f0',split='train',
                          deadline_s=6.25,source='autonomous',initial=packet(.06,4,.001,[HI]))
        s.propose()
        with self.assertRaises(ValueError):
            s.propose()
        s.interrupt('no receipt')
        self.assertIsNone(session.fit(self.c,[d])['snapshot'])

    def test_rotation(self):
        t=geometry.offset(np.eye(4),[0,0,0,np.pi/2])
        b=geometry.offset(t,[.01,0,0,.2])
        self.assertTrue(np.allclose(b[:3,3],[0,.01,0]))
        self.assertTrue(np.allclose(geometry.relative(t,b),[.01,0,0,.2]))
        for a in (0, .2, 3.14, np.pi):
            m=geometry.offset(t,[.01,0,0,a])
            self.assertTrue(np.allclose(m,geometry._from_pose(geometry._to_pose(m))))

    def test_geometry(self):
        cams=[np.eye(3,4),np.eye(3,4)]
        cams[1][0,3]=-1
        kw=dict(min_angle_rad=.1,max_reprojection_px=.01)
        out=geometry.alignment(np.eye(4),cams,[[0,0],[-1,0]],[[1,0],[0,0]],**kw)
        self.assertTrue(np.allclose(out['error'],[0,0,1,0]))
        for pixels in ([[0,0],[0,0]],[[0,0],[1,0]],[[0,0],[-1,1]]):
            with self.assertRaises(ValueError):
                geometry.triangulate(cams,pixels,**kw)


if __name__=='__main__':
    unittest.main()
