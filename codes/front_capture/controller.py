"""Single operator event loop. Button clicks never accumulate in a dispatch queue."""
from __future__ import annotations

from threading import Event, RLock, Thread
from time import perf_counter as now, sleep

import numpy as np

from shared.contract import validate_actions, validate_state
from jog_capture_v2.preflight import check_sample
from .evidence import Journal, label
from .motion import Motion, SHORT, TOLERANCE, Wait, Stopped, close_pose, quiet
from .recorder import RetryFrame, VIEWS


ACTIVE = {'coarse', 'reference', 'translate', 'rotate', 'grip'}
CORRECT = ACTIVE - {'coarse'}
STAGE = dict(idle='等待连接', preview='仅预览', ready='记录中 · 待启动',
             coarse='SFT 粗接近', handover='正在交接', manual='人工判断中',
             grasp='首抓留观', ended='首抓结束', locked='本轮已锁定', saved='已收尾')


def valid_packet(packet, settings, since):
    row = packet['row']
    t = now()
    stamps = [packet['times'][key] for key in VIEWS]
    cfg = settings['observation']
    if (not all(since <= s <= t for s in [row['time_s'], *stamps])
            or t - min(stamps) > cfg['max_frame_age_s']
            or max(stamps)-min(stamps) > cfg['max_image_skew_s']
            or max(abs(row['time_s']-s) for s in stamps) > cfg['max_state_image_skew_s']
            or t-row['time_s'] > settings['execution']['max_state_age_s']):
        return False
    check_sample(row,t,idle=False)
    validate_state(row['state'])
    z = packet['depth']
    if z.dtype != np.uint16 or z.shape != packet['hand'].shape[:2] or not 0 < packet['scale'] < 1:
        raise ValueError("腕深度格式或尺度异常")
    return quiet(row,0.) and z.any()


class Controller:
    def __init__(self, factory):
        self.factory = factory
        self.lock = RLock()
        self.sensors = RLock()
        self.stop, self.takeover = Event(), Event()
        self.live = Event()
        self.device = factory()
        self.job = self.journal = self.ref = self.packet = self.completed = self.deleted = None
        self.since = self.manual_s = 0.
        self.heartbeat = now()
        self.failure = self.frame_note = ''
        self.blocks = 0
        self.labeled = False
        self._set('idle','预览不写文件。左上销钉朝右，标记后才开始保存。')

    def _set(self, phase, note, error=False):
        with self.lock:
            self.phase, self.note, self.error = phase, note, error

    def _allowed(self):
        if self.job:
            if self.job in ('finish','delete','undo','label'):
                return set()
            if self.job == 'coarse' and not self.takeover.is_set() and not self.stop.is_set():
                return {'manual','stop'}
            return {'stop'}
        if self.phase in ('idle','saved'):
            ops = {'connect'}
            if self.completed:
                ops.add('delete')
                if self.device.motion and not self.labeled:
                    ops.add('label')
            if self.deleted:
                ops.add('undo')
            return ops
        ops = {'finish'}
        if self.phase in ('ended','locked','grasp') or self.stop.is_set() or self.failure:
            return ops
        ops.add('stop')
        if self.phase=='preview':
            if self.packet:
                ops.add('mark')
        elif self.phase in ('ready','manual','handover'):
            ops.add('refresh')
            if self.device.motion:
                if self.phase=='ready' and self.blocks:
                    ops.add('manual')
                p = self.packet
                if (self.ref and p and now()-min(p['times'].values()) <= .5
                        and now()-p['row']['time_s'] <= .15):
                    if self.phase=='ready' and self.blocks < 40:
                        ops.add('coarse')
                    elif self.phase=='manual':
                        ops |= CORRECT
        return ops

    def rendered(self):
        self.heartbeat = now()

    def view(self):
        with self.lock:
            p = self.packet
            frames, opening = {}, None
            stale = p is not None and now()-min(p['times'].values()) > .5
            if p is not None and not stale:
                frames = {k:p[k] for k in VIEWS}
                opening = round(p['row']['state'][7])
            note = self.failure or ('画面未刷新，请等待重新取图' if stale else '') or self.note
            ref = self.ref
            text = ref['description'] if ref else ''
            if ref and self.phase=='manual' and now() >= ref['expires']:
                text += ' · 短段已过期，可人工修正'
            folder = self.completed or (self.device.folder if self.journal else None)
            return dict(mode=self.device.mode, stage=STAGE[self.phase], note=note,
                        error=bool(self.failure or stale or self.error), frames=frames, opening=opening,
                        allowed=self._allowed(), busy=bool(self.job), max_speed=self.device.max_speed,
                        trial=folder.name if folder else '', simulated=self.device.simulated,
                        ref_id=ref['id'] if ref else None, prediction=text)

    def submit(self, action, **args):
        with self.lock:
            if action not in self._allowed():
                return False
            if action == 'stop':
                self.stop.set()
                self._set('locked','已请求停止。请核实实停，夹爪已发设置不可撤回。',True)
                return True
            if action == 'manual':
                self.manual_s = now()
                self.takeover.set()
                self._set('handover','不再发送后续点，等待控制器、机械臂和夹爪确认停稳。')
                if self.job == 'coarse':
                    return True
                action = 'refresh'
            if action in ACTIVE and args.get('confirmed') is not True:
                return False
            if action in CORRECT and args.get('ref_id') != self.ref['id']:
                self._set('manual','显示的参考已变化，本次未发送。请看当前画面重新选择。',True)
                return False
            self.job = action
            if action=='connect':
                self.stop.clear()
                self.takeover.clear()
                self.failure = self.frame_note = ''
                self.note = '正在连接，尚未记录'
            Thread(target=self._worker,args=(action, args, now()), name='front-owner').start()
            return True

    def _worker(self, action, args, clicked):
        try:
            if action == 'connect':
                self._connect(**args)
            elif action == 'mark':
                self._mark(args['reset_batch'])
            elif action == 'finish':
                self._finish()
            elif action == 'refresh':
                if self.phase == 'handover':
                    self._handover()
                else:
                    self._predict()
            elif action == 'coarse':
                self._coarse()
            elif action in CORRECT:
                self._correct(action, args, clicked)
            else:
                self._manage(action, args)
        except (Wait, RetryFrame) as exc:
            if action == 'coarse' and self.phase != 'manual':
                self._set('handover' if self.takeover.is_set() else 'ready', str(exc),True)
            else:
                self._set(self.phase,str(exc),True)
        except Exception as exc:
            why = str(exc) or type(exc).__name__
            if action in ('label','delete','undo'):
                self._set(self.phase,why,True)
            elif action=='connect':
                try:
                    self.device.close()
                except Exception as cleanup:
                    why += ' / '+str(cleanup)
                self._set('idle',why,True)
            else:
                self.stop.set()
                self._set('locked' if action!='finish' else 'saved',why,True)
                if self.journal:
                    try:
                        self.journal.log('fault', detail=why)
                    except Exception as error:
                        self.failure = f'{why} / 写盘异常 {error}'
        finally:
            with self.lock:
                if self.stop.is_set() and self.phase not in ('idle','saved','locked'):
                    self._set('locked',self.failure or '本轮已停止，核实现场停稳后结束保存。',True)
                self.job = None

    def _manage(self, action, args):
        if action == 'delete':
            self.deleted = self.device.discard(self.completed)
            self.completed = None
            self._set('saved','已移入回收站，可撤销。')
        elif action == 'undo':
            restored = self.device.restore(self.deleted)
            self.deleted = None
            self.completed = self.completed or restored
            self.labeled = (self.completed/'outcome.json').exists()
            self._set('saved',f'已恢复 {restored.name}')
        elif action == 'label':
            label(self.completed, args['outcome'],synthetic=self.device.simulated)
            self.labeled = True
            self._set('saved','已保存本人补记 · '+args['outcome'])

    def _connect(self, authorized=False):
        self.device = self.factory()
        if not self.device.simulated:
            if authorized is not True:
                raise Stopped('未获得当次连接授权')
            self.device.authorize()
        self.device.open()
        self.motion = Motion(self.device,self.stop,self.takeover,self._monitor)
        self.ref = self.completed = self.packet = None
        self.labeled = False
        self.since = self.manual_s = self.blocks = 0
        self.live.set()
        self.reader = Thread(target=self._read,name='front-preview')
        self.reader.start()
        self._set('preview','只预览不落盘。核对三路画面、左上朝右及复位批次。')

    def _read(self):
        while self.live.is_set():
            try:
                with self.sensors:
                    p = self.device.capture()
                self.packet, self.frame_note = p, ''
            except RetryFrame as exc:
                self.frame_note = str(exc)
            except Exception as exc:
                self.failure = '传感器异常 '+str(exc)
                self.stop.set()
                break
            sleep(.035)

    def _monitor(self):
        if self.failure:
            raise Stopped(self.failure)
        if self.device.motion and not self.device.simulated:
            if now() - self.heartbeat > .6:
                raise Stopped('看护窗口未刷新')
            if self.packet is None or now() - min(self.packet['times'].values()) > .5:
                raise Stopped('执行期相机画面持续未刷新')

    def _fresh(self, since):
        end = now()+3
        while now()<end:
            if self.stop.is_set():
                raise Stopped('停止请求已生效')
            p = self.packet
            if p and valid_packet(p,self.device.settings,max(since,self.since)):
                return p
            sleep(.012)
        raise Wait(self.frame_note or '图像、深度与静止反馈暂未配齐，已保留记录。请刷新。')

    def _mark(self,batch):
        self._fresh(0.)
        with self.sensors:
            self.since = self.device.mark(batch)
            self.packet = None
        self.journal = Journal(self.device,self.since,batch)
        self._set('ready','记录中，正在做无动作预测。')
        self._predict()

    def _predict(self):
        self.ref = None
        self.note = '正在取新画面和预测，不发动作。'
        p = self._fresh(now())
        row = p['row']
        observed = min(row['time_s'],*p['times'].values())
        self.journal.log('infer', seq=row['seq'], phase=self.phase)
        begin = now()
        try:
            a = validate_actions(self.device.infer(p))
            received = now()
        except Exception as exc:
            self.journal.log('prediction_failed', detail=str(exc))
            raise Wait(f'预测未获得有效回复，未下发。可点刷新。{exc}') from exc
        if self.stop.is_set():
            raise Stopped('停止请求已生效')
        short = self.phase in ('manual','handover')
        prefix = a[:SHORT] if short else a
        desc = (self.device.planner.describe(row['state'],prefix) if self.device.planner else
                '已收到 50 点预测 · 夹爪坐标方向待核对')
        file = self.journal.snapshot('prediction',p,actions=a)
        self.journal.log('prediction',file=file, description=desc, horizon=len(prefix),
                         started_s=begin, received_s=received)
        expires = observed+self.device.settings['execution']['max_observation_age_s']
        self.ref = dict(id=file, row=row, actions=a, description=desc, observed=observed,expires=expires)
        note = ('人工判断中。选方向只执行本人指令，参考短段仅动臂。' if short else
                '无动作预测已保存，核实现场后可启动粗接近。' if self.device.motion else
                '无动作预测已保存，可刷新或结束保存。')
        if self.phase != 'coarse':
            self._set(self.phase,note)
        return self.ref

    def _coarse(self):
        if self.takeover.is_set():
            self._handover()
            return
        self._set('coarse','看腕部画面，接近时点「开始人工判断」。')
        self.journal.log('coarse_start')
        while self.blocks < 40 and not self.takeover.is_set():
            self.motion.verified()
            ref = self._predict()
            if self.takeover.is_set():
                break
            self.blocks += 1
            self._set('coarse',f'第 {self.blocks} 块 · 观察腕部画面，接近时点「开始人工判断」。')
            self._execute('coarse',ref,{},now())
        if self.takeover.is_set():
            self._handover()
        else:
            self.ref = None
            self._set('ended','已到 40 块上限，本轮结束，未执行人工首抓。')

    def _handover(self):
        if not self.takeover.is_set():
            raise Stopped('没有人工接手请求')
        self.ref = None
        self._set('handover','等待已发动作结束，核对连续实测静止。')
        row = self.motion.verified(self.manual_s)
        self.journal.log('handover', requested_s=self.manual_s, idle_seq=row['seq'],
                         idle_s=row['time_s'], actual=row['state'][:8])
        self._set('manual','已交接，正在获取新预测。')
        self._predict()

    def _correct(self,action,args,clicked):
        ref = self.ref
        if action=='reference' and now()>=ref['expires']:
            raise Wait('参考已过期，未执行。请刷新后再选。')
        self.note = '复核当前姿态和选定动作，尚未下发。'
        end = self._execute(action,ref,args,clicked)
        self.ref = None
        if args.get('grasp') is True:
            self._set('grasp','首抓已收拢，留观两秒。请保持现场状态。')
            self.stop.wait(2.)
            if not self.stop.is_set():
                self._set('ended','首抓结束。核实停稳后结束保存，再补记结果。')
            return
        self._predict()

    def _execute(self,kind,ref,args,clicked):
        m = self.motion
        pre = self._fresh(clicked)
        x = pre['row']['state']
        if not close_pose(x,ref['row']['state']) or x[7]!=ref['row']['state'][7]:
            raise Wait('当前位置与参考不同，请刷新后重新选择。')
        speed = args.get('speed')
        path = None
        if kind in ('translate','rotate','grip'):
            if type(speed)!=int or not 1<=speed<=self.device.max_speed:
                raise Wait('请核对速度百分比')
            if kind=='grip':
                target = args.get('target')
                if type(target)!=int or not 1<=target<=1000 or type(args.get('grasp'))!=bool:
                    raise Wait('请输入 1 到 1000 的开度计数')
                if args['grasp'] and x[7]-target<=TOLERANCE:
                    raise Wait('抓取动作需要实际收拢，请核对起始开度和目标')
            else:
                cap = getattr(self.device,'site',{}).get('max_translation_mm',50)
                if kind=='translate' and abs(args['amount'])>cap:
                    raise Wait(f'当前允许的平移上限为 {cap} 毫米，请改选小档')
                try:
                    path = self.device.planner.plan(x,kind,args['axis'],args['amount'])
                except ValueError as exc:
                    raise Wait(f'此步未发送，请换小档或方向。{exc}') from exc
        before = self.journal.snapshot('before',pre)
        self.journal.log('intent', clicked_s=clicked, action=kind, params=args, before=before,
                         reference_age_s=clicked-ref['observed'], reference_fresh=clicked<ref['expires'],
                         behavior='frozen_sft' if kind=='coarse' else 'operator', probability=None,
                         reference=ref['id'], manual=kind!='coarse', block=self.blocks,
                         joint_plan=None if path is None else path.tolist())
        m.begin(pre['row'])
        error = None
        try:
            live = m.verified()
            # Do not execute delayed gestures after a long sensor or disk stall.
            if now()-clicked >= self.device.settings['execution']['max_observation_age_s']:
                raise Wait('等待过久，本次选择未下发。请核对后重新选择。')
            if (not close_pose(live['state'],x) or live['state'][7]!=x[7] or
                    live['guard']['trips']!=m.trip):
                raise Wait('下发前反馈发生变化。请刷新。')
            if kind in ('reference','coarse'):
                if now()>=ref['expires']:
                    raise Wait('参考已过期，未执行。请刷新后再选。')
                end = m.play(ref['row'],live,ref['actions'],coarse=kind=='coarse')
            elif kind=='grip':
                end = m.set_grip(live,target)
            else:
                end = m.manual(live,path,speed)
        except BaseException as exc:
            error = str(exc) or type(exc).__name__
            if m.active:
                m.abort()
                raise Stopped(error) from exc
            raise
        finally:
            self.journal.log('dispatch',calls=m.calls, error=error, reference=ref['id'],
                             interrupted=self.stop.is_set() or (kind=='coarse' and self.takeover.is_set()))
        self.ref = None
        if args.get('grasp') is True:
            self.journal.log('first_grasp',seq=end['seq'],opening=end['state'][7])
            self._set('grasp','已完成收拢，正在保存抓取后画面。')
        post = self._fresh(end['time_s'])
        after = self.journal.snapshot('after',post)
        self.journal.log('settled',reference=ref['id'], before=before,after=after,
                         seq=end['seq'], actual=end['state'][:8], action=kind)
        return end

    def _finish(self):
        self.live.clear()
        self.reader.join()
        journal, self.journal = self.journal, None
        self.packet = self.ref = None
        try:
            if journal:
                journal.finish(stopped=self.stop.is_set(), fault=self.failure,phase=self.phase)
        finally:
            self.device.close()
        self.completed = self.device.folder if journal else None
        self.failure = ''
        if journal:
            note = '已保存。请补记本条结果。' if self.device.motion else '已保存无动作预检。'
            if getattr(getattr(self.device,'source',None),'data',{}).get('status')=='review_needed':
                note += ' 有同步或反馈提示，已保留原件待复核。'
            self._set('saved',note)
        else:
            self._set('saved','已结束预览，没有生成记录。')
