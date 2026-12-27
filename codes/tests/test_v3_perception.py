import unittest
from pathlib import Path
import numpy as np
from pinexp.v3 import perception, geometry, front, session, flow, cycle
from tests.test_v3_front import config, packet, HI, episode
from tempfile import TemporaryDirectory
from tests.test_bridge_closure import synthetic_proof


class Cases(unittest.TestCase):
    def test_moving_camera(self):
        c=config()
        names=session.VIEWS
        K=[[80,0,80],[0,80,60],[0,0,1]]
        cameras={}
        centers, axes = {}, {}
        for k,x in zip(names,[-.2,0.,.2]):
            pose=np.eye(4)
            pose[0,3]=x
            pose[2,3]=-1
            cameras[k]=dict(size_wh=[160,120],K=K,D=[0.]*5,parent='tcp' if k=='hand' else 'base',
                            parent_T_camera=pose.tolist())
            centers[k]=[80+80*(.001-x),60]
            axes[k]=[80+80*(.021-x),60]
        cal=dict(synthetic=True,cameras=cameras,flange_T_tcp=np.eye(4).tolist(),evidence='toy',
                 min_angle_rad=.01,max_reprojection_px=.05,max_skew_s=.04)
        from pinexp.v3.calibration import check
        record=dict(sample='one',synthetic=True,evidence='recheck',flange=np.eye(4).tolist(),
                    base_point_m=[.001,0.,0.],pixels=centers,measured_tcp_m=[0.,0.,0.])
        result=check(cal,[record])
        self.assertLess(result['maxima']['position_error_mm'],1e-6)
        with self.assertRaises(ValueError):
            check(cal,[dict(record,synthetic=False)])
        rgb={k:np.zeros((120,160,3),np.uint8) for k in names}
        candidate=dict(episode_id='toy',synthetic=True,cutoff_s=1.,
                       record=dict(feedback_seq=5,phase='preclose',stage='captured'),
                       frames=rgb,frame_times_s=dict.fromkeys(names,.98),feedback_time_s=.99,
                       state56=np.zeros(56),remaining=np.zeros((5,13)))
        d=dict(centers=centers,axes=axes,synthetic=True,seq=5,episode_id='toy',
               version='toy',pixel_convention='raw_rgb_zero_based_pixel_center_xy')
        class Tool:
            def fk(self,q):return np.eye(4)
        views=perception.calibrated(candidate,d,cal,current_tcp=np.eye(4),history_version=None)
        c['versions']['tool']=perception.calibration_version(cal)
        p=flow.local_input(candidate,tool=Tool(),views=views,options=[HI],history_model=None,config=c,length=2)
        self.assertTrue(np.allclose(p['error'],[.001,0,0,0]))
        d['seq']=7
        with self.assertRaises(ValueError):
            perception.calibrated(candidate,d,cal,current_tcp=np.eye(4),history_version=None)
        d['seq']=5
        candidate['frame_times_s']['hand']=.70
        with self.assertRaises(ValueError):
            perception.calibrated(candidate,d,cal,current_tcp=np.eye(4),history_version=None)

    def test_undistort(self):
        self.assertTrue(np.allclose(perception.rectify([202.5,100],[[200,0,100],[0,200,100],[0,0,1]],
                                                      [.1,0,0,0,0]),[200,100],atol=.01))

    def test_zero(self):
        tool=object.__new__(geometry.OfflineRM75)
        q=np.arange(7)/10
        result=tool.local_preview(q,[0]*4,position_tol_m=.00001,rotation_tol_rad=.0001,joint_tol_deg=1.)
        self.assertEqual(result['joints_deg'],q.tolist())

    def test_small_mismatch(self):
        c=config()
        with TemporaryDirectory() as d:
            ep=episode(Path(d)/'good',c,'x')
            ep['steps'][0]['after']['received_s']-=.001
            after=ep['steps'][0]['after']
            self.assertLess(after['received_s'],after['feedback_s'])
            rows=front.transitions(c,ep)
            x=np.array(rows[0]['x'])
            a=front.action('refine',[.0011,0,0,0])
            self.assertIsNotNone(front._kernel(c,rows,x,a,continuous=True))
            self.assertIsNone(front._kernel(c,rows,x,a))
            ep['steps'][0]['after']['received_s']=.061
            with self.assertRaises(ValueError):
                front.transitions(c,ep)

    def test_unavailable_timing(self):
        c=config()
        c['timing_version']='different'
        with TemporaryDirectory() as d:
            s=packet(.06,4,.001,[HI])
            with self.assertRaises(ValueError):
                session.Session(Path(d)/'incompatible',c,episode_id='x',batch='f0',split='train',
                                deadline_s=6.25,source='autonomous',initial=s)

    def test_cross_stage_mismatch(self):
        with TemporaryDirectory() as d:
            root=Path(d)/'case'
            ep=episode(root,config(),'test')
            step=ep['steps'][-1]
            proof=synthetic_proof()
            cycle.verify_closure(root,1,step,proof)
            for e in proof['events']:
                if e.get('seq')==8:e['opening']=69
            with self.assertRaisesRegex(ValueError,'trajectory mismatch'):
                cycle.verify_closure(root,1,step,proof)

    def test_bind_only_successful_controller_read(self):
        from pinexp.v3.calibration import bind_controller
        from pinexp.design import load_json
        import copy
        raw=Path(__file__).resolve().parents[1]/'work/bench/20261225-22-coordinate-read/raw'
        report=load_json(raw/'frames-125149.json')
        cal=dict(synthetic=False,cameras={k:{} for k in session.VIEWS},flange_T_tcp=np.eye(4).tolist(),
                 evidence='unit-test',min_angle_rad=.01,max_reprojection_px=.4,max_skew_s=.04)
        result=bind_controller(cal, report)
        self.assertEqual(result['dh'], report['queries']['rm_get_DH_data'][1])
        self.assertNotIn('dh',cal)
        self.assertNotEqual(perception.calibration_version(cal),perception.calibration_version(result))
        with self.assertRaises(ValueError):
            bind_controller(cal,load_json(raw/'frames-125134.json'))
        with self.assertRaises(ValueError):
            bind_controller(dict(cal,synthetic=True),report)
        damaged=copy.deepcopy(report)
        damaged['queries']['rm_get_DH_data'][1]['d'].pop()
        with self.assertRaises(ValueError):
            bind_controller(cal,damaged)
