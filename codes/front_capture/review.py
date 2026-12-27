"""Read-only linkage audit for assisted episodes. No automatic RL admission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from .evidence import OUTCOMES, sha
from .motion import SHORT
from shared.contract import validate_actions, validate_state


def require(flag, why):
    if not flag:
        raise ValueError(why)


def review(folder):
    root = Path(folder)
    def read(name):
        return json.loads((root/name).read_text(encoding="utf-8-sig"))

    meta = read("record.json")
    events = [json.loads(s) for s in (root/"decisions.jsonl").read_text(encoding="utf-8").splitlines()]
    require(events and events[0]["event"]=="start" and events[-1]["event"]=="end","记录未完成")
    start, end = events[0], events[-1]
    require(start["trial_id"]==root.name==meta["trial_id"] and not start["autonomous"]
            and meta["synthetic"] is start["synthetic"] and meta["reset_batch"]==start["reset_batch"]
            and meta["start_s"]==start["start_s"] and meta["end_s"]>=end["logged_s"],"试次身份或时间错误")
    real = start["synthetic"] is False
    if real:
        require(meta["protocol"]=="rm75_front_assisted_v1" and meta["status"] in ("saved","review_needed"),
                "实测原件未完成")
        quality = read("quality.json")
        packets = {}
        with (root/"feedback.jsonl").open(encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                packets[item["seq"]] = item
        require(len(packets)==quality['feedback_count'], "实测反馈有缺失或重复")
    files, predictions, steps = {}, {}, []
    handover = grasp = pending = None
    calls = 0
    discarded = 0
    last = start["start_s"]
    for i,event in enumerate(events):
        name = event["event"]
        require(i==event["index"] and last<=event["logged_s"],"事件次序错误")
        last = event["logged_s"]
        if name == "snapshot":
            key = event['file']
            path = root/'action'/key
            require(key==Path(key).name and key not in files and not path.is_symlink() and
                    sha(path)==event["sha256"],"快照校验失败")
            with np.load(path,allow_pickle=False) as f:
                x = validate_state(f["state56"])
                z = f["depth"]
                require(z.dtype==np.uint16 and z.shape==f["hand"].shape[:2] and z.any() and
                        0<float(f["scale"])<1 and all(f[k].dtype==np.uint8 and f[k].ndim==3 and
                        f[k].shape[-1]==3 for k in ("left","hand","right")),"图像或深度错误")
                t,seq = float(f["feedback_s"]),int(f["seq"])
                require(start["start_s"]<=t<=last and seq==event["feedback_seq"]
                        and (f["image_s"]>=start["start_s"]).all() and (f["image_s"]<=last).all(),
                        "取样超出记录范围")
                if real:
                    row = packets[seq]
                    require(t==row["time_s"] and np.array_equal(f["state56"], row["state"]),"快照与回调不符")
                files[key]=dict(role=event["role"],state=x,at=t,seq=seq)
                if event["role"]=="prediction":
                    files[key]["actions"]=validate_actions(f["actions"])
        elif name=="prediction":
            p = files[event["file"]]
            require(p["role"]=="prediction" and event["horizon"] in (50,SHORT),"预测长度错误")
            predictions[event["file"]] = p
        elif name=="handover":
            require(not handover and event["requested_s"]<=event["idle_s"]<=last, "交接错误")
            handover = event
        elif name=="intent":
            if pending:
                discarded += 1
            kind = event["action"]
            require(not grasp and start["motion_enabled"] and kind in ("coarse","grip","translate","rotate","reference"),
                    "动作阶段错误")
            require((kind!="coarse")==bool(handover)==event['manual'] and event['probability'] is None,
                    "控制来源错误")
            ref = predictions[event["reference"]]
            before = files[event['before']]
            require(before["role"]=="before" and ref["at"]<=event["clicked_s"]<=before['at'],
                    "动作未绑定同次选择与观测")
            pending = dict(intent=event,ref=ref,before=before,dispatch=None)
        elif name=="dispatch":
            require(pending and not pending['dispatch'] and event['reference']==pending['intent']['reference'],
                    "回执与动作不符")
            pending['dispatch']=event
            prior = pending['intent']['logged_s']
            for cmd in event['calls']:
                require(prior<=cmd['called_s']<=cmd['returned_s']<=last, "实发次序错误")
                prior = cmd['returned_s']
                if cmd['kind']=="slow_stop":
                    continue
                calls += 1
                require(cmd['feedback_s']<=cmd['called_s'] and cmd['feedback_seq']>=pending['before']['seq'],
                        "实发没有对应反馈")
                if real:
                    r = packets[cmd['feedback_seq']]
                    require(r['time_s']==cmd['feedback_s'] and r['state'][:8]==cmd['measured'],
                            "实发反馈无法复核")
        elif name=="first_grasp":
            require(pending and pending['intent']['action']=='grip' and
                    pending['intent']['params']['grasp'] and pending['dispatch']['calls'] and
                    pending['before']['state'][7]>event['opening'],"无实测收拢")
            grasp = event
        elif name=="settled":
            require(pending and pending['dispatch'] and pending['dispatch']['error'] is None,
                    "未找到完成的调用")
            op, sent = pending['intent'],pending['dispatch']['calls']
            post = files[event['after']]
            require(op['reference']==event['reference'] and op['before']==event['before']
                    and op['action']==event['action'] and post['role']=='after'
                    and post['seq']>=event['seq'] and all(c['ack'] is True for c in sent),
                    "动作与终态不匹配")
            if real:
                require(packets[event['seq']]['state'][:8]==event['actual'],'实测终态无法复核')
            if op['manual'] and sent:
                before, ref = pending['before'],pending['ref']
                target = np.array(before['state'][:8],float)
                if op['action']=='reference':
                    require(all(c['kind']=='canfd' for c in sent) and op['reference_fresh'],
                            '参考短段使用过期预测或下发了夹爪')
                    target[:7] = ref['actions'][SHORT-1,:7]
                    require(np.allclose(sent[-1]['target'],target[:7],atol=1e-5),'参考末点不符')
                elif op['action']=='grip':
                    target[7] = op['params']['target']
                    require(len(sent)==1 and sent[0]['kind']=='grip' and sent[0]['target']==target[7],
                            '夹爪命令不符')
                else:
                    require(all(c['kind']=='movej' for c in sent) and len(sent)==len(op['joint_plan'])
                            and np.array_equal([c['target'] for c in sent],np.float32(op['joint_plan'])),
                            '人工计划或实发不符')
                    target[:7] = sent[-1]['target']
                steps.append(dict(action=op['action'], reference=op['reference'],before=op['before'],
                    after=event['after'],reference_fresh=op['reference_fresh'],target=target.tolist(),
                    measured=event['actual'],duration_s=post['at']-sent[0]['called_s'],
                    first_grasp=bool(grasp),operator_selected=True))
            pending = None
    if real:
        require(calls==meta['attempted_calls'] and len(predictions)==meta['prediction_count'],'计数不符')
    result = None
    if (root/'outcome.json').is_file():
        outcome=read('outcome.json')
        require(outcome['trial_id']==root.name and outcome['outcome'] in OUTCOMES and
                outcome['synthetic'] is start['synthetic'],'结果来源错误')
        result=outcome['outcome']
    return dict(trial_id=root.name, synthetic=start['synthetic'], reset_batch=start['reset_batch'],
                prediction_count=len(predictions),attempted_calls=calls, manual_steps=steps,
                handover=bool(handover), first_grasp=bool(grasp), reported_outcome=result,
                unpaired_intents=discarded + int(bool(pending)),
                review_needed=bool(real and meta['status']=='review_needed'),
                incomplete=bool(end['stopped'] or end['fault'] or pending or discarded
                                or (real and meta['feedback'].get('front_fault'))),
                stage=end['phase'],autonomous=False, admitted_for_training=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description="核对第一阶段人工辅助试次的存档")
    parser.add_argument("folder",type=Path)
    print(json.dumps(review(parser.parse_args().folder),ensure_ascii=False,indent=2))
