"""Offline-only SFT first-grasp report. No device or inference dependencies."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile

from .sft_frames import review_frames
from .sft_trace import trace_session, joint_returns

REVIEW_FIELDS = ("trial_id reset_batch source target orientation version input_hand_frame review_hand_frame "
                 "closure_s next_skill_s aperture_trace position_note direction_note timing_note reached "
                 "opened closed first_hold slipped detached retained regrasped assisted stop_reason "
                 "evidence_ref operator_report self_review ai_review unknown_reason").split()
CHECKS = REVIEW_FIELDS[14:23]
BUNDLE = Path(__file__).resolve().parents[1]/'work/offline/20261222-02-method-update/results'


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')


def save_table(path, rows, fallback):
    fields = list(dict.fromkeys(k for row in rows for k in row)) or fallback
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        w.writerows(rows)


def _read(path, issues):
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(data,dict):
            return data
    except (OSError, ValueError):
        pass
    issues.append(f'{path.name} 缺失或不是有效对象')
    return {}


def identify(folder, registration, summary, issues):
    cfg = _read(folder/'config.json',issues)
    trial = cfg.get('manual_trial') or {}
    if not isinstance(trial,dict):
        trial = {}
    server = _read(folder/'server_metadata.json',issues)
    if registration is not None and not registration.is_file():
        raise ValueError('指定的登记文件不存在')
    if registration is None and folder.parent.parent.name=='raw':
        auto = folder.parent.parent.parent/'registration.json'
        registration = auto if auto.is_file() else None
    reg = _read(registration,issues)
    context_path = registration.with_name("field_context.json") if registration else None
    ctx = _read(context_path,issues) if context_path and context_path.is_file() else {}
    def unique(label,*values):
        items = {str(x) for x in values if x is not None and str(x).strip()}
        if len(items)>1:
            raise ValueError(f'试次资料的{label}不一致，禁止混拼')
        return next(iter(items),None)
    key = unique('编号',summary.get('episode_id'), trial.get('episode_id'))
    if key and folder.parent.parent.name=='raw':
        unique('目录编号',key,folder.parent.name)
    if registration and not reg:
        raise ValueError('缺少可核对的试次登记')
    for extra in (reg,ctx):
        if extra and (not key or extra.get('episode_id')!=key):
            raise ValueError('登记信息无法与原始会话唯一绑定')
    if not key:
        issues.append("缺少试次编号，目录名仅供定位")
    target = unique('目标',trial.get('task'),reg.get('target'),ctx.get('target'))
    checkpoint = unique('权重步数',server.get('checkpoint_step'),reg.get('checkpoint_step'),ctx.get('checkpoint_step'))
    if ctx.get('reset_batch') and reg.get('batch') and reg['batch']!=ctx['reset_batch']:
        raise ValueError('登记与附表的复位批次不一致')
    if not ctx.get('reset_batch') or not ctx.get('orientation'):
        issues.append('未完整记录复位批次和朝向，勿用于分组推断')
    if not server.get('checkpoint_step'):
        issues.append('未获得服务端权重步数')
    return dict(trial_id=key, session=folder.name, target=target, version=checkpoint,
                reset_batch=ctx.get('reset_batch'),orientation=ctx.get('orientation'),
                source=ctx.get('source') or ('sft_session' if trial else None),
                start_reference=ctx.get('start_reference'),
                model_sha256=server.get('checkpoint_model_sha256'))


def marks_from_observations(trace):
    """Locate visual evidence. These are retrospective display markers only."""
    rows = [r for r in trace['feedback'] if r['opening'] is not None]
    marks = []
    def mark(row, name):
        marks.append(dict(marker=name,time_s=row['time_s'],seq=row['seq'],opening=row['opening'],
                          dof_state=row['dof_state'],wrench_valid=row['wrench_valid']))
    if not rows:
        return []
    times=[r['time_s'] for r in rows]
    def prior(t,name):
        if t is None:
            return
        i=bisect_right(times,t)-1
        if i>=0 and t-times[i]<=.05:
            mark(rows[i],name)
    first=next((r['visited_at_s'] for r in trace['steps'] if r['visited'] is True),None)
    prior(first,'首个执行点前')
    if min(r['opening'] for r in rows) < max(r['opening'] for r in rows):
        peak=max(rows,key=lambda r:r['opening'])
        if first is not None and peak['time_s']>=first:
            mark(peak,'开度峰值')
    if trace['calls']:
        prior(trace['calls'][-1].get('returned_at_s'),'末次调用返回前')
    seen = 0
    for a,b in zip(rows,rows[1:]):
        if a["seq"]+1!=b["seq"] or not 0 < b["time_s"]-a["time_s"] <= .05:
            continue
        if a["opening"]>20>=b["opening"]:
            seen+=1
            prior(b['time_s']-.35,f'回落前约 0.35 秒 · 检索 {seen}')
            mark(b,f'回落至 20 或以下 · 检索 {seen}')
            prior(b['time_s']+.30,f'回落后约 0.3 秒 · 检索 {seen}')
    mark(rows[-1],'末条有效反馈')
    return sorted(marks,key=lambda m:m["time_s"])


def review_row(identity, summary, inputs):
    """Leave all outcome and physical timing fields explicitly unadjudicated."""
    row = dict.fromkeys(REVIEW_FIELDS,'')
    row.update({k:identity.get(k) or '' for k in REVIEW_FIELDS[:6]})
    row.update(dict.fromkeys(CHECKS,'unknown'))
    last = inputs[-1] if inputs else {}
    row.update(input_hand_frame=last.get('hand_frame'),review_hand_frame=last.get('log_hand_frame'),
               aperture_trace='feedback.csv',evidence_ref='index.html',
               stop_reason=summary.get('stop_reason') or '',
               timing_note='预填末个归档块的输入及冻结日志附近帧号，仅用于定位。请另记实际闭合证据。',
               unknown_reason='原始控制记录不含独立夹持真值，待复看')
    return row


def _review_clock(path, identity, summary, issues):
    """Check a separate human annotation. Never promote it to a high-level execution."""
    if path is None:
        return None
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if (reader.fieldnames!=REVIEW_FIELDS or len(rows)!=1 or set(rows[0])!=set(REVIEW_FIELDS)
                or None in rows[0].values()):
            raise ValueError('复核表必须为标准 29 列、单条数据')
    row=rows[0]
    if not identity['trial_id'] or row['trial_id']!=identity['trial_id']:
        raise ValueError('复核表与本试次编号不一致')
    for field in ("reset_batch","source","target","version"):
        if identity[field] and row[field] and row[field]!=identity[field]:
            raise ValueError('复核表与试次资料不符 '+field)
    if any(row[k] not in ('','unknown','yes','no','na') for k in CHECKS):
        raise ValueError('复核标签应为 yes、no、unknown、na 或空白')
    def clock(key):
        if not row[key]:
            return None
        v=float(row[key])
        start,end=summary.get('first_feedback_s'),summary.get('last_feedback_s')
        if not math.isfinite(v) or start is None or end is None or not start<=v<=end:
            raise ValueError('人工标记不在本试次有效反馈时段内')
        return v
    close, nxt = clock("closure_s"), clock("next_skill_s")
    if close is not None and row['closed']!='yes':
        raise ValueError('填写完成闭合时刻时需同时有实际闭合证据')
    if close is not None and nxt is not None and nxt<=close:
        raise ValueError('下一技能开始时刻须晚于首次闭合结束')
    if row['slipped']=='yes' and row['first_hold']!='yes':
        issues.append('首次滑脱待核实，缺此前持有证据')
    if row['closed']=='no' and row['first_hold']=='yes':
        issues.append('闭合与首次夹持记录矛盾，请核对证据')
    return dict(closure_s=close,next_skill_s=nxt,source='human_review',
                signed_interval_s=nxt-close if None not in (close,nxt) else None,
                evidence_ref=row['evidence_ref'])


def build_report(session, out, *, registration=None, review=None):
    """Read exactly one session. Incomplete reports are never published."""
    from .sft_page import render
    folder=Path(session).resolve(strict=True)
    out=Path(out).resolve()
    if (not folder.is_dir() or not any((folder/k).is_file() for k in
                                      ('events.jsonl','config.json','feedback.npz','completion.json'))
            or (folder/'record.json').is_file()):
        raise ValueError('需要单个 SFT 会话目录，遥操作请使用 pinexp.record_audit')
    if out == folder or folder in out.parents or 'raw' in out.parts:
        raise ValueError('报告须放在原始记录之外')
    if out.exists():
        raise FileExistsError('报告目录已存在，请另选新目录')
    trace=trace_session(folder)
    issues=trace['issues']
    summary=trace['summary']
    identity=identify(folder,Path(registration) if registration else None,summary,issues)
    review_time=_review_clock(Path(review) if review else None,identity,summary,issues)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.building-', dir=out.parent) as tmp:
        staging=Path(tmp)/'report'
        staging.mkdir()
        marks=marks_from_observations(trace)
        if review_time:
            for k,name in [('closure_s','人工补记 · 首次闭合结束'),('next_skill_s','人工补记 · 下一技能开始')]:
                stamp=review_time[k]
                if stamp is not None:
                    near=next((r for r in reversed(trace['feedback']) if r['time_s']<=stamp),None)
                    if near and stamp-near['time_s']<=.05:
                        marks.append(dict(marker=name,time_s=stamp,seq=near['seq'],opening=near['opening'],
                                          dof_state=near['dof_state'],wrench_valid=near['wrench_valid']))
                    else:
                        issues.append(name+'附近缺少有效反馈，无法同步核对')
            marks.sort(key=lambda x:x['time_s'])
        joint_rows=joint_returns(folder,trace['feedback'],issues)
        summary['joint_returns']=len(joint_rows) if joint_rows is not None else None
        summary['joint_linked']=sum(r['referenced_feedback_s'] is not None for r in joint_rows) if joint_rows is not None else None
        inputs=review_frames(folder,staging,marks,issues)
        summary.update(saved_blocks=len(inputs),
                       state_matches=sum(x['state_matches'] is True for x in inputs),
                       linked_camera_inputs=sum(bool(x[k+'_image'] and x[k+'_input'])
                                                for x in inputs for k in ('hand','left','right')))
        if review_time:
            # Preserve the preceding receipt, including its age. It is not a decision label.
            for key in ('closure_s','next_skill_s'):
                t=review_time[key]
                before=next((r for r in reversed(trace['feedback']) if t is not None and r['time_s']<=t),None)
                review_time[key+'_prior_feedback']=None if not before else dict(
                    seq=before['seq'],received_at_s=before['time_s'],age_ms=(t-before['time_s'])*1000)
        clock=dict(trial_id=identity['trial_id'], control_source=identity['source'],
                   human_marks=review_time, verified_closure_s=None,verified_next_skill_s=None,
                   actual_skill_dispatch=None, high_level_choice_verified=False, fit_rows=0,
                   reason='仅有整段 SFT 会话。反馈到位、下穿定位和事后复看均不能证明存在真实高层选择。')
        # No outcome fields go into the evidence used for a policy replay.
        table=review_row(identity,summary,inputs)
        save_table(staging/'first_grasp_review.csv',[table],REVIEW_FIELDS)
        form=BUNDLE/'first_grasp_review.html'
        if form.is_file():
            with (BUNDLE/'first_grasp_review.csv').open(encoding='utf-8-sig') as f:
                if next(csv.reader(f))!=REVIEW_FIELDS:
                    raise ValueError('复核表列名与判据不一致')
            shutil.copyfile(form,staging/form.name)
        if review:
            shutil.copyfile(review,staging/'submitted_review.csv')
        for key,rows,empty in (
            ('inputs',inputs,['block','state_seq']),('markers',marks,['marker','seq','time_s']),
            ('joint_commands',joint_rows or [],['order','returned_at_s','state_sequence','referenced_feedback_s','age_ms']+
             [f'target_j{k}_deg' for k in range(1,8)]),
            ('steps',trace['steps'],['block','step','predicted','visited']),
            ('calls',trace['calls'],['call_id','entered_at_s','returned_at_s','ack_status']),
            ('feedback',trace['feedback'],['seq','time_s','opening','wrench_valid'])):
            save_table(staging/(key+'.csv'),rows,empty)
        result=dict(identity=identity,summary=summary,issues=list(dict.fromkeys(issues)),boundary=clock)
        save_json(staging/'summary.json',result)
        save_json(staging/'decision_boundary.json',clock)
        (staging/'index.html').write_text(render(result,trace,inputs,marks,form.is_file()),encoding='utf-8')
        if out.exists():
            raise FileExistsError('输出目录已被占用')
        staging.rename(out)
    return result


def main():
    parser=argparse.ArgumentParser(description='离线生成一个已保存的 SFT 会话复盘。无硬件操作。')
    parser.add_argument('session',type=Path,help='单个会话，内有 events.jsonl 等')
    parser.add_argument('--out',type=Path,required=True,help='新建输出目录，不得在原始记录下')
    parser.add_argument('--registration',type=Path,help='可选，试次 registration.json')
    parser.add_argument('--review',type=Path,help='可选，复看后导出的单条 CSV，只核对人工标记时刻')
    args=parser.parse_args()
    try:
        result=build_report(args.session,args.out,registration=args.registration,review=args.review)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.out/'index.html')
    print('核对提示',len(result['issues']),'项。未判定成功，未生成训练样本。')


if __name__=='__main__':
    main()
