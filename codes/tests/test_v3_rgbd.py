"""Optional causal wrist-depth observations. All fixtures are synthetic."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from tests import test_v3_visual as toy
from pinexp.v3 import front, visual, rgbd, session, rounds
from pinexp.design import digest

def config():
    c=toy.config()
    camera=dict(K=[[50,0,112],[0,50,112],[0,0,1]],D=[0]*5,wh=[224,224],model='toy')
    c['visual']['depth']=dict(color=camera,depth=camera,serial='fixture',depth_scale_m=.001,
                              align='rs.align(color)',fps=30,normalize_m=1.,max_skew_s=.01,
                              depth_to_color=dict(rotation_column_major=np.eye(3).ravel().tolist(),
                                                  translation_m=[0]*3))
    c['versions']['perception']=digest(c['visual'])
    return front.config(c)

def paired(*args,**kw):
    packet=original(*args,**kw)
    packet.update(depth_id=packet['seq'],color_id=packet['seq']+2,
                  depth_version=digest(args[0]['visual']['depth']),
                  depth_received_s=packet['time_s'],rgbd_skew_s=.005,
                  aligned_z16=np.full((224,224),400,np.uint16))
    return packet

original=toy.packet


class RGBDTest(TestCase):
    def setUp(self):
        d=TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)
        self.c=config()
        self.data=paired(self.c,.06,4,20,toy.options(self.c))

    def test_ingest(self):
        p=self.data
        p['aligned_z16'][:50,:]=0
        state=session.observation(self.path,0,p,6.25,config=self.c)
        self.assertEqual(state['depth'][:2],[0.,0.])
        self.assertEqual(state['depth'][-2:],[.4,1.])
        self.assertEqual(len(front.state(self.c,state)),visual.FEATURES+17+rgbd.DIM)

    def test_exclusions(self):
        for i,(k,v) in enumerate([('depth_id',-3),('rgbd_skew_s',.025),
                           ('aligned_z16',np.zeros((224,224),np.uint16)),
                           ('aligned_z16',np.ones((220,224),np.uint16)),
                           ('depth_version','old'),('depth_received_s',.061)]):
            p=dict(self.data)
            p[k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):
                s=session.observation(self.path,i,p,6.25,config=self.c)
                front.state(self.c,s)
        with self.assertRaises(ValueError):
            rgbd.new_pair(self.data,deepcopy(self.data))

    def test_causal_archive(self):
        p=self.c['visual']['depth']
        m=dict(p,stamps=[dict(depth_domain='a',color_domain='a',color=5,depth=3,
                             depth_ms=400,color_ms=405,host_received_s=.25)])
        frames=dict(aligned_z16=[self.data['aligned_z16']])
        self.assertEqual(rgbd.from_archive(m,frames,0,p)['rgbd_skew_s'],.005)
        m['stamps'][0]['depth_domain']='b'
        with self.assertRaises(ValueError):
            rgbd.from_archive(m,frames,0,p)

    def test_training_replay(self):
        with patch.object(toy,'packet',paired):
            paths=[toy.trial(self.path/str(i),self.c,i,i) for i in (0,1)]
            snapshot=rounds.export(rounds.fit(self.c,paths))
            self.assertEqual(len(snapshot['rows']),4)
            self.assertEqual(len(snapshot['rows'][-1]['y']),len(snapshot['rows'][0]['x']))
            for i,folder in enumerate(paths):
                s=session.read(folder,self.c)['initial']
                self.assertEqual(front.choose(snapshot,s)['action'],toy.options(self.c)[i])

