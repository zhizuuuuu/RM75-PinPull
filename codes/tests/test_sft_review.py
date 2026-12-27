"""Offline integration of the saved-session report with the solo review CSV."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from pinexp.sft_review import build_report, CHECKS, REVIEW_FIELDS, save_table, save_json, marks_from_observations


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.d=self.root/'raw'/'SIM_A'/'saved'
        self.d.mkdir(parents=True)
        self.out=self.root/'analysis'
        self.write('config',manual_trial=dict(episode_id='SIM_A',task='pull_out_lu'))
        self.write('completion',failure=None,cleanup_errors=[],sdk_workers_stopped=True)
        self.write('server_metadata',checkpoint_step=135000)
        self.write('logging_status',dropped_events=0,writer_stopped=True,writer_error=None)
        self.write('feedback_status',episode_id='SIM_A',invalid_callback_count=0,retained=4)
        self.write('control_timing',calls=[],active_calls=[],complete=True)
        context=dict(episode_id='SIM_A',target='pull_out_lu',checkpoint_step=135000)
        save_json(self.root/'registration.json',dict(context,batch='SIM-B01'))
        save_json(self.root/'field_context.json',dict(context,reset_batch='SIM-B01',orientation='未知',source='simulation'))
        self.events()
        self.time=dict(sequence=np.arange(1,5),received_at_s=np.array([.50,.51,.52,.53]))
        self.state=np.ones((4,56))
        self.state[:,7]=[4,21,12,10]
        np.savez(self.d/'feedback.npz',**self.time,state=self.state)
        a=np.zeros((3,13))
        a[:,7]=[1,4,10]
        np.savez(self.d/'00000_actions.npz',actions=a)
        self.obs={f'observation.images.{k}_camera':np.full((224,224,3),[120,130,140],np.uint8)
                  for k in ('hand','left','right')}
        np.savez(self.d/'00000_observation.npz',**self.obs,**{'observation.state':self.state[0]})
        self.meta=dict(state_sequence=1,state_received_at_s=.5,frame_sequences={k:1 for k in self.obs},
                       frame_received_s={k:.5 for k in self.obs},image_skew_s=0.,state_image_skew_s=0.)
        self.write('00000_prediction',observation_timing=self.meta)

    def write(self,filename,**obj):
        save_json(self.d/(filename+'.json'),obj)

    def events(self,*items):
        records=[dict(event='observation_frozen',sequence=1,monotonic_s=.522),*items]
        (self.d/'events.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in records))

    def steps(self):
        return [dict(event='model_action',model_step=i,gripper_target=target,
                     target_joints_deg=[0.]*7,monotonic_s=.5+.01*i) for i,target in enumerate((1,4,10))]

    def table(self,name):
        with (self.out/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))

    def test_empty_command_preserves_unknown_and_origin(self):
        self.write('completion',failure='preflight <script>bad</script>')
        original={p:p.read_bytes() for p in self.d.iterdir()}
        r=build_report(self.d,self.out)
        self.assertEqual(original,{p:p.read_bytes() for p in self.d.iterdir()})
        self.assertEqual(r['summary']['visited_points'],0)
        self.assertEqual(self.table('calls'),[])
        self.assertEqual(r['summary']['state_matches'],1)
        self.assertEqual(r['summary']['linked_camera_inputs'],0)
        self.assertNotIn('<script>bad</script>',(self.out/'index.html').read_text())
        row,=self.table('first_grasp_review')
        self.assertEqual(list(row),REVIEW_FIELDS)
        self.assertEqual((row['reset_batch'],row['trial_id'],row['version']),('SIM-B01','SIM_A','135000'))
        self.assertTrue(all(row[k]=='unknown' for k in CHECKS))
        self.assertEqual(row['closure_s'],'')
        self.assertTrue((self.out/'first_grasp_review.html').is_file())
        self.assertTrue(any('录像缺失' in issue for issue in r['issues']))

    def test_normal_completion_without_hold_inference(self):
        self.events(*self.steps(),dict(event='chunk_complete',index=0,executed_steps=3))
        r=build_report(self.d,self.out)
        self.assertTrue(r['summary']['complete'])
        self.assertEqual(r['summary']['visited_points'],3)
        self.assertFalse(r['boundary']['high_level_choice_verified'])
        self.assertIsNone(r['boundary']['verified_closure_s'])
        self.assertIn('回落至 20',str(self.table('markers')))
        self.assertNotIn('grasp_success',r['summary'])

    def test_stop_and_missing_return(self):
        self.write('control_timing',calls=[],active_calls=[dict(call_id=1,operation='command_gripper',
                   requested=4,mapped_target=4,entered_at_s=.511)],complete=False)
        self.events(*self.steps()[:2],dict(event='operator_stop',monotonic_s=.513))
        r=build_report(self.d,self.out)
        self.assertEqual(r['summary']['unvisited_points'],1)
        self.assertEqual(r['summary']['pending_count'],1)
        self.assertEqual(self.table('calls')[0]['returned_at_s'],'')
        self.assertEqual(r['summary']['stop_reason'],'现场停止')

    def test_no_lookahead_on_video_and_rgb(self):
        import av
        v=self.d/'video'
        v.mkdir()
        for k in ('hand','left','right'):
            (v/f'{k}_camera_frames.csv').write_text('monotonic_time_s,video_frame_index,capture_index\n.5,0,0\n.52,1,1\n.53,2,2\n')
            with av.open(str(v/f'{k}_camera.mp4'),'w') as c:
                stream=c.add_stream('mpeg4',rate=30)
                stream.width=stream.height=64
                stream.pix_fmt='yuv420p'
                for i in range(3):
                    frame=av.VideoFrame.from_ndarray(np.full((64,64,3),i*60,np.uint8),format='rgb24')
                    for packet in stream.encode(frame):c.mux(packet)
                for packet in stream.encode():c.mux(packet)
        r=build_report(self.d,self.out)
        self.assertEqual(r['summary']['linked_camera_inputs'],3)
        row,=self.table('inputs')
        self.assertEqual((row['hand_frame'],row['log_hand_frame']),('0','1'))
        self.assertAlmostEqual(float(row['view_delta_ms']),20)
        with Image.open(self.out/row['hand_input']) as img:
            np.testing.assert_array_equal(np.asarray(img),self.obs['observation.images.hand_camera'])
        for marker in self.table('markers'):
            self.assertLessEqual(float(marker['hand_s']),float(marker['time_s']))

    def test_bad_camera_clock_or_skew(self):
        v=self.d/'video'
        v.mkdir()
        for k in ('hand','left','right'):
            (v/f'{k}_camera_frames.csv').write_text('monotonic_time_s,video_frame_index,capture_index\n.5,0,0\n')
        self.write('00000_prediction',observation_timing=dict(self.meta,image_skew_s=.3))
        build_report(self.d,self.out)
        row,=self.table('inputs')
        self.assertEqual(row['hand_frame'],'')
        self.assertTrue((self.out/row['hand_input']).is_file())

    def test_absent_state_and_timing(self):
        (self.d/'00000_prediction.json').unlink()
        (self.d/'feedback.npz').write_bytes(b'truncated')
        r=build_report(self.d,self.out)
        self.assertEqual(r['summary']['state_matches'],0)
        self.assertEqual(r['summary']['feedback_count'],0)
        self.assertEqual(self.table('inputs')[0]['log_s'],'')
        self.assertTrue(any('缺少可读预测时间表' in x for x in r['issues']))

    def test_folder_and_overwrite_guards(self):
        with self.assertRaises(ValueError):build_report(self.d,self.d/'tmp')
        build_report(self.d,self.out)
        with self.assertRaises(FileExistsError):build_report(self.d,self.out)
        save_json(self.d/'record.json',{})
        with self.assertRaises(ValueError):build_report(self.d,self.root/'other')

    def test_mismatched_id_and_batch(self):
        for reg in [dict(episode_id='OTHER'),dict(episode_id='SIM_A',batch='OTHER'),
                    dict(episode_id='SIM_A',checkpoint_step=30000),dict(episode_id='SIM_A',target='wrong')]:
            save_json(self.root/'registration.json',reg)
            with self.assertRaises(ValueError):build_report(self.d,self.out)
            self.assertFalse(self.out.exists())

    def test_submit_review_only_annotates_human_time(self):
        build_report(self.d,self.out)
        row,=self.table('first_grasp_review')
        path=self.root/'manual.csv'
        save_table(path,[dict(row,closure_s='.511',next_skill_s='.527',closed='yes')],REVIEW_FIELDS)
        r=build_report(self.d,self.root/'with_review',review=path)
        b=r['boundary']
        self.assertEqual(b['human_marks']['closure_s_prior_feedback']['seq'],2)
        self.assertEqual(b['human_marks']['next_skill_s_prior_feedback']['seq'],3)
        self.assertIsNone(b['actual_skill_dispatch'])
        self.assertIsNone(b['verified_closure_s'])
        self.assertEqual(b['fit_rows'],0)
        self.assertEqual(path.read_bytes(),(self.root/'with_review/submitted_review.csv').read_bytes())

    def test_invalid_manual_review(self):
        build_report(self.d,self.out)
        row,=self.table('first_grasp_review')
        for i,change in enumerate([dict(trial_id='bad'),dict(reset_batch='other'),dict(first_hold='x'),
                                   dict(closure_s='.55',closed='yes'),dict(closure_s='.52'),
                                   dict(closure_s='.52',closed='yes',next_skill_s='.51'),
                                   dict(next_skill_s='NaN'),dict(next_skill_s='Inf')]):
            path=self.root/f'manual{i}.csv'
            save_table(path,[dict(row,**change)],REVIEW_FIELDS)
            with self.assertRaises(ValueError):build_report(self.d,self.root/'bad_output',review=path)
            self.assertFalse((self.root/'bad_output').exists())

    def test_joint_reference_never_uses_future_feedback(self):
        np.savez(self.d/'joint_commands.npz',returned_at_s=[.511,.514,.518],state_sequence=[2,4,9],
                 target_joints_deg=np.ones((3,7)),overwritten=0,errors=0)
        result=build_report(self.d,self.out)
        self.assertEqual(result['summary']['joint_returns'],3)
        self.assertEqual(result['summary']['joint_linked'],1)
        self.assertEqual([r['referenced_feedback_s'] for r in self.table('joint_commands')],['0.51','',''])
        self.assertEqual(float(self.table('steps')[0]['predicted_j7_deg']),0)
        self.assertEqual(float(self.table('feedback')[0]['actual_j7_deg']),1)

    def test_without_archived_id_do_not_bind_a_directory(self):
        self.write('config',manual_trial=dict(task='pull_out_lu'))
        self.write('feedback_status',retained=4)
        with self.assertRaises(ValueError):build_report(self.d,self.out)

    def test_no_crossing_during_dropout(self):
        rows=[dict(seq=i,time_s=t,opening=v,dof_state=None,wrench_valid=False)
              for i,t,v in [(1,.5,24),(3,.51,14),(4,.52,25),(5,1.,18)]]
        markers=marks_from_observations(dict(feedback=rows,steps=[],calls=[]))
        self.assertTrue(all('回落' not in r['marker'] for r in markers))


if __name__=='__main__':
    unittest.main()
