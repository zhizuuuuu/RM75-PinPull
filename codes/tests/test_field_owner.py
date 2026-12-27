"""Isolated controller, simulated sensors and calls. No driver, transport or UI."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock, Thread
from time import perf_counter
import json
import shutil
import subprocess
import sys
import unittest

import numpy as np

CODES = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path[:0] = [str(Path.cwd()), str(CODES)]

from pinexp.design import digest, load_json
from pinexp.v3 import cycle, session, visual, field_fit
from pinexp.v3.field_controller import LocalChannel, local_chunk
from pinexp.v3.field_input import FieldInput, WristTap
from pinexp.v3.field_owner import FieldOwner, verify_run
from tests.test_field_input import Writer
from tests.test_v3_rgbd import config


def isolated(output=None, cases=('ok', 'coupled', 'camera', 'no_reply', 'wrong_reply', 'force',
                                 'drift','arm_fault','late_reply')):
    with TemporaryDirectory() as temp:
        path = Path(temp)
        deploy = CODES.parent/'pi05_deploy'
        source = deploy/'client/execution.py'
        baseline = load_json(CODES/'work/offline/20261222-04-field-kit/templates/sources.json')
        for part in ('client', 'shared', 'configs'):
            (path/part).mkdir()
            for f in (deploy/part).glob('*.json' if part == 'configs' else '*.py'):
                expected = baseline.get('pi05_deploy/'+part+'/'+f.name)
                if expected and sha256(f.read_bytes()).hexdigest() != expected:
                    raise ValueError('unexpected controller dependency '+f.name)
                shutil.copyfile(f, path/part/f.name)
        patch = CODES/'pinexp/v3/execution_local.patch'
        subprocess.run(['patch','-s','--batch','--fuzz=0','-p1','-i',str(patch)], cwd=path,check=True)
        edited = sha256((path/'client/execution.py').read_bytes()).hexdigest()
        root = Path(output).resolve() if output else path/'temporary'
        assert 'bench' not in root.parts
        root.mkdir(exist_ok=False)
        run = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()), str(root), *cases],
                             cwd=path,capture_output=True,text=True,timeout=45)
        if run.returncode:
            raise AssertionError(run.stdout+'\n'+run.stderr)
        return dict(synthetic=True, hardware=False, controller=edited,
                    original=sha256(source.read_bytes()).hexdigest(), cases=json.loads(run.stdout))


class Fixture:
    synthetic = True

    def __init__(self, c, fault):
        self.fault = fault
        self.done = Event()
        self.last_read = None
        self.repeat_reads = 0
        self.callback = Thread(target=self._callbacks, daemon=True)
        self.lock = RLock()
        self.state_buffer = self
        self.x = np.zeros(56, np.float32)
        self.x[7] = 1
        self.x[13] = 1
        self.rows, self.arm, self.grips, self.stops = [], [], [], []
        self.idx = self.requests = 0
        self.wrist_tap = WristTap(Writer())
        self.wrist_tap.start(dict(c['visual']['depth'],temporal_filter=False,hole_filling=False))
        t = perf_counter()
        for i in range(14,0,-1):
            self.append(t-i*.01)

    def append(self, t):
        from client.robot_io import RobotSnapshot, PlusStatus
        code = 3 if self.fault == 'force' and len(self.grips)>1 else 2
        row = RobotSnapshot(self.x, t, len(self.rows)+1, PlusStatus(0,code,0,0), 0, len(self.grips)+1)
        self.rows.append(row)
        return row

    def _callbacks(self):
        while not self.done.wait(.01):
            with self.lock:
                self.append(perf_counter())

    def get_state(self, **kw):
        with self.lock:
            row = self.rows[-1]
            self.repeat_reads += int(self.last_read==row.sequence)
            self.last_read = row.sequence
            return row

    def recent(self):
        with self.lock:
            return self.rows[-64:]

    def history(self):
        with self.lock:
            return self.rows[:]

    def command_joints(self, target):
        with self.lock:
            if self.fault=='arm_fault' and self.idx and target[0] > 0:
                raise OSError('fixture arm fault')
            self.arm.append(target.copy())
            self.x[:7] = target

    def command_gripper(self, target):
        with self.lock:
            self.grips.append(round(target))
            if len(self.grips)>1 and self.fault == 'no_reply':
                raise OSError('fixture missing reply')
            if len(self.grips)>1 and self.fault == 'late_reply':
                self.stopped.set()
                self.done.wait(.065)
            self.x[7] = round(target)
            return int(self.x[7]) + int(len(self.grips)>1 and self.fault=='wrong_reply')

    def stop_arm(self, mode):
        self.stops.append(mode)

    def read_frames(self, timeout_s):
        from client.cameras import CameraFrame
        self.idx += 1
        if self.fault == 'camera' and self.idx==2:
            raise OSError('fixture missing frame')
        i, t = self.idx, perf_counter()
        views = {'observation.images.'+k+'_camera':CameraFrame(
            np.full((224,224,3), i*35, np.uint8), t, i) for k in visual.VIEWS}
        depth = np.full((224,224), 390, np.uint16)
        depth.flags.writeable = False
        stamp = dict(host_received_s=t,color_domain='test',depth_domain='test',
                     depth_ms=i*30.,color_ms=i*30.,color=i,depth=i)
        self.wrist_tap.submit(views['observation.images.hand_camera'].rgb,depth,depth,stamp)
        self.last_views = views
        return dict(views,depth=(depth,.001))

    def infer(self, request):
        self.requests += 1
        if self.fault=='drift' and self.idx==3:
            with self.lock:
                self.x[0] += 2
            self.done.wait(.03)
        actions = np.zeros((50,13),np.float32)
        actions[:,0] = 1.5   # sentinel tail, never to be sent
        actions[:2,0] = [.03,.06]
        actions[:,7] = 1      # would close, must not be used on refine
        return dict(request_id='toy-'+str(self.requests), actions=actions,
                    client_timing=dict(response_received_at_s=perf_counter()))


def posterior(root, trace, snap, fixture, gate, buffer):
    """Run the actual transaction and join, replacing only sensors and the skill robot."""
    from pinexp.v3 import flow
    from pinexp.rl_bridge import capture, runtime
    from tests.test_bridge_runtime import ToyPort, inputs
    from tests.test_bridge_port import bind
    from tests.test_v3_contact import make_config, PROTOCOL
    from copy import deepcopy

    toy = ToyPort(trace.ep['episode_id'], .8)
    opts = inputs(toy)
    cfg = make_config(snap['version'], PROTOCOL)
    ready = gate['ready_s']
    states = [r for r in fixture.history() if ready-.16 < r.received_at_s <= ready]
    def freeze(proof):
        _, signals = capture.freeze(root/'sensor.npz',
            {k:[v] for k,v in fixture.last_views.items()}, states, episode_id=toy.episode,
            synthetic=True, cutoff_s=ready, max_gap_s=.05, max_image_skew_s=.05,
            max_state_image_skew_s=.05)
        obs = deepcopy(toy.opening['observation'])
        for part in ('grip','constraint'):
            obs[part]['at_s'] = ready+.001
        toy.now = ready+.002
        guard = toy.guard()
        return dict(guard=guard, signals=signals, observation=obs, cutoff_s=toy.now)
    args = buffer.transfer(trace,folder=root,protocol=PROTOCOL,posterior_config=cfg,
                           gate=gate,capture=freeze)
    toy.capture = args.pop('capture')
    toy.now = ready
    opts.update(args,config=cfg)
    opts['release'].update(versions=cfg['versions'],closure=load_json(trace.folder/'retired.json')['release']['thresholds'])
    aborts = bind(toy,opts)
    runtime.run(root/'bridge.jsonl',**opts)
    joined = flow.join(trace.folder,snap,root,PROTOCOL)
    session.save(root/'joined.json',joined)
    assert not aborts and joined['actual']==['advance'] and joined['deadline_s']==trace.ep['deadline_s']
    return len(toy.commands)


def exercise(root, fault):
    from client.execution import ExecutionController, ExecutionFault
    from client.feedback_capture import CommandTrace
    c = config()
    c['age_s'] = .8
    fixture = Fixture(c,fault)
    stop = fixture.stopped = Event()
    deadline = perf_counter()+c['horizon_s']
    folder, views = root/'front', root/'inputs'
    episode = 'coupled-'+fault
    source = FieldInput(c, episode_id=episode, evidence_dir=views, client=fixture)
    session.save(root/'config.json',c)
    ch = LocalChannel(c, episode_id=episode, close_target=1, stopped=stop,
            guard=lambda:dict(assisted=False,protected=False,exclusive=True),
            implementation=sha256(Path('client/execution.py').read_bytes()).hexdigest(),
            thresholds=dict(min_open_counts=40,min_close_counts=30,max_gap_s=.05),deadline_s=deadline)
    cfg = load_json('configs/deployment.json')['execution']
    cfg.update(execute_steps=50)
    control = ExecutionController(fixture, fixture, cfg, local=ch, command_trace=CommandTrace(),
                                  synchronized_probe=True, merge_one_count=True,
                                  retire_stopped_observation=True)
    def options(frames, sample):
        sequence = [visual.choice('refine', c['visual']['catalog_deg'][1]),
                    visual.choice('observe'), visual.choice('close')]
        a = sequence[fixture.idx-1]
        return dict(at_target=True,seq=sample.sequence,ref='fixture/cue',options=[a])
    owner = FieldOwner(folder, channel=ch, source=source, rig=fixture, availability=options)
    snap = load_json(root.parent/'ok/fit.json')['snapshot'] if fault=='coupled' else None
    result = dict(case=fault, synthetic=True)
    fixture.callback.start()
    control.start()
    try:
        start = control.freeze_for_observation()
        approach = np.zeros((50,13))
        approach[:,7] = [101,101]+[1]*48
        approach[2:,0] = .95
        if fault=='edge':
            approach[:,7] = 101
            approach[:,0] = 0.
            first = control.execute_chunk(approach,start,perf_counter())
            assert first['executed_steps']==50 and not ch.cut
            start = control.freeze_for_observation()
            approach[:,7] = 1
        executed = control.execute_chunk(approach,start,perf_counter())
        assert executed['executed_steps']==(0 if fault=='edge' else 2) and fixture.grips==[101]
        assert max(q[0] for q in fixture.arm)==0.
        prior = len(fixture.arm)
        result.update(retained=executed['executed_steps'], discarded=ch.cut['discarded'])
        try:
            trace = cycle.run(folder,owner=owner,config=c,episode_id=episode,
                              batch='train-0' if snap else 'f0',snapshot=snap,
                              split='train',deadline_s=deadline)
        except (ExecutionFault, ValueError, OSError) as exc:
            if fault in ('ok','coupled','edge'):
                raise
            assert owner.phase=='aborted' and stop.is_set()
            assert (folder/'interrupted.json').exists() and not (folder/'front.json').exists()
            error = str(exc)
            expected = dict(camera='missing frame',no_reply='missing reply',
                            wrong_reply='position reply changed',force='force stop',
                            drift='arm drift',arm_fault='fixture arm fault',late_reply='latched stop')
            assert expected[fault] in error, error
            native, = list(folder.glob('*-interrupted-native.json'))
            calls = load_json(native)
            if fault=='camera':
                assert calls['joints'] and calls['joints'][-1]['returned_s'] and fixture.grips==[101]
            elif fault=='no_reply':
                assert calls['gripper'][0]['returned_s'] is None
            shutdown = load_json(folder/'shutdown.json')
            assert shutdown['status']['workers_stopped'] and not shutdown['physical_stop_confirmed']
            if fault=='late_reply':
                assert calls['gripper'][0]['returned_s'] is None
                assert shutdown['final_native']['gripper'][0]['sent']==1
            if fault=='arm_fault':
                assert fixture.stops==['slow_stop'] and calls['joints'][-1]['returned_s'] is None
            if fault=='drift':
                assert fixture.grips==[101]
            result.update(interrupted=True,error=error,record=native.name,shutdown=shutdown['status'])
        else:
            assert fault in ('ok','coupled','edge') and owner.phase=='retired'
            assert fixture.requests==3 and fixture.idx==4 and fixture.grips==[101,1]
            assert all(np.array_equal(q,j['target']) for q,j in zip(fixture.arm[prior:],
                       load_json(folder/'0000-native.json')['joints'], strict=True))
            assert abs(fixture.arm[-1][0]-.46)<1e-7 and max(q[0] for q in fixture.arm)<.47
            try:
                control.freeze_for_observation()
            except ValueError:
                pass
            else:
                raise AssertionError('SFT reentered')
            buffer,gate = owner.handoff(visual_s=owner._packet['frame_s']['hand'],
                                      closure_ref='fixture/visual',at_target=True)
            rear = root/'rear'
            rear.mkdir()
            posterior_calls = 0
            if snap:
                posterior_calls = posterior(rear,trace,snap,fixture,gate,buffer)
            else:
                buffer.archive_only(trace,gate=gate,folder=rear)
            assert (rear/'handoff.json').exists()
            ep = verify_run(folder,views,c)
            assert [r['proposal']['mode'] for r in ep['steps']]==['refine','observe','close']
            assert not session.fit(c,[folder])['snapshot']
            review = dict(first='held',independent=True,complete=True,protected=False,
                          assisted=False,ref='fixture/oracle')
            session.save(folder/'review.json',dict(review=review,provenance='synthetic_oracle',seal=digest(ep)))
            fit = session.fit(c,[folder],previous=snap)
            assert fit['snapshot'], fit['audit']
            session.save(root/'fit.json',fit)
            result.update(interrupted=False,steps=len(ep['steps']),version=fit['snapshot']['version'],
                          initial=ep['initial']['seq'],last=ep['steps'][-1]['after']['seq'],
                          handoff_archived=True, posterior_dispatches=posterior_calls)
        assert fixture.repeat_reads
        result.update(repeated_feedback_reads=fixture.repeat_reads, gripper=fixture.grips,local_arm_calls=len(fixture.arm)-prior,
                      reference_calls=fixture.requests)
    finally:
        fixture.done.set()
        fixture.callback.join(timeout=1)
        control.stop()
    return result


class FieldOwnerTests(unittest.TestCase):
    def test_first_one_count_jitter_is_not_a_closing_tail(self):
        from types import SimpleNamespace
        from pinexp.v3.field_controller import inward_boundary
        def boundary(actual, targets, peak=None):
            return inward_boundary([SimpleNamespace(target=t,send=True) for t in targets],actual,
                                    min_close_counts=5, prior_peak=peak)
        self.assertEqual(boundary(1,[2,1,2,1]),4)
        self.assertEqual(boundary(1,[2,1,101,1]),3)
        self.assertEqual(boundary(101,[1,1,1]),0)
        self.assertEqual(boundary(1,[3,2,1]),3)
        self.assertEqual(boundary(55,[58,58,57,58,65,70]),6)
        self.assertEqual(boundary(23,[20,21,22,28,32]),5)
        self.assertEqual(boundary(101,[100,99,98,96,95]),0)
        self.assertEqual(boundary(98,[97,96,95],101),0)
        self.assertEqual(boundary(1,[2,3,4,5,6,7,8]),7)

    def test_short_prefix(self):
        ref = np.zeros((2,13))
        ref[:,7]=[100,1]
        ref[1,0]=.2
        chunk = local_chunk(ref,[.4]+[0]*6,101)
        self.assertFalse(chunk.flags.writeable)
        np.testing.assert_allclose(chunk[:,0], [.2]+[.6]*49)
        self.assertTrue((chunk[:,7]==101).all())
        ref[0,9] = 1
        with self.assertRaises(ValueError):
            local_chunk(ref,[0]*7,101)

    def test_pacing_requires_fresh_measured_feedback(self):
        from types import SimpleNamespace
        from pinexp.v3.field_controller import expected_tick
        dep = str(CODES.parent/'pi05_deploy')
        sys.path.insert(0,dep)
        self.addCleanup(sys.path.remove,dep)
        cfg = SimpleNamespace(max_tracking_error_deg=5.,max_joint_step_deg=1.,
                              max_joint_speed_deg_s=30.,command_hz=100)
        plan = np.array([[0.]*7,[.3]*7])
        last = dict(tick=0,input_seq=9,feedback_s=1.,target=[0.]*7)
        row = dict(tick=0,input_seq=10,feedback_s=1.01,measured_deg=[-4.]*7)
        step = expected_tick(plan,last,row,cfg)
        self.assertTrue(np.all((step>0)&(step<.3)))
        last = dict(row, target=step.tolist())
        np.testing.assert_array_equal(expected_tick(plan,last,row,cfg),step)
        with self.assertRaisesRegex(ValueError,'advanced'):
            expected_tick(plan,last,dict(row,tick=1),cfg)

    def test_unreleased(self):
        with self.assertRaisesRegex(ValueError,'no accepted field release'):
            LocalChannel(dict(config(),synthetic=False),episode_id='blocked',close_target=1,
                     stopped=Event(),guard=None,implementation='test',deadline_s=20.,
                     thresholds=dict(min_open_counts=40,min_close_counts=30,max_gap_s=.05))

    def test_evidence_is_required_and_replayed(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'test'
            isolated(path, cases=('ok','camera'))
            src = path/'ok'
            dep = str(CODES.parent/'pi05_deploy')
            sys.path.insert(0,dep)
            self.addCleanup(sys.path.remove,dep)
            cfg = load_json(src/'config.json')
            report = field_fit.fit(cfg,[src,path/'camera'])
            audits = report['rounds']['history'][0]['audit']
            self.assertEqual([e['count'] for e in audits],[3,0])
            self.assertEqual(len(field_fit.replay(report)['rows']),3)
            native = src/'front/0000-native.json'
            raw = load_json(native)
            raw['joints'][0]['entered_s'] += .01
            native.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,'native record changed'):
                field_fit.replay(report)
            with self.assertRaisesRegex(ValueError,'native record changed'):
                field_fit.fit(cfg,[src])

    def test_unsubmitted_close_at_next_block(self):
        row = isolated(cases=('edge',))['cases'][0]
        self.assertEqual((row['retained'],row['discarded'],row['gripper']),(0,50,[101,1]))

    def test_native_controller(self):
        result = isolated()
        self.assertEqual([c['interrupted'] for c in result['cases']], [False, False]+[True]*7)


if __name__=='__main__':
    print(json.dumps([exercise(Path(sys.argv[1])/k,k) for k in sys.argv[2:]]))
