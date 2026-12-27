"""Local-only v3 training and evidence tools. Never opens a device or sends commands."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
from ..design import load_json
from . import flow, front, session, rounds, contact


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='op',required=True)
    p=sub.add_parser('fit',help='fit an audited front round')
    p.add_argument('--config',required=True)
    p.add_argument('--previous')
    p.add_argument('--algorithm',choices=['masked-fqi','hybrid-iql'],default='masked-fqi')
    p.add_argument('--iterations',type=int,default=32)
    p.add_argument('--seed',type=int,default=75)
    p.add_argument('--out',required=True)
    p.add_argument('folders',nargs='+')
    for op in ('export','replay'):
        p=sub.add_parser(op)
        p.add_argument('bundle')
        if op=='export':
            p.add_argument('--out',required=True)
    p=sub.add_parser('inspect',help='read preclose or postclose evidence only')
    p.add_argument('folder')
    p.add_argument('--phase',choices=['preclose','postclose'],required=True)
    p=sub.add_parser('preview',help='offline vision, proposal and local IK for a preclose record')
    p.add_argument('folder')
    p.add_argument('--policy',required=True)
    p.add_argument('--detector',required=True)
    p.add_argument('--calibration',required=True)
    p.add_argument('--history')
    p.add_argument('--request',required=True,help='registered options, deadline_s, length and preview tolerances')
    p.add_argument('--out',required=True)
    p=sub.add_parser('preview-visual',help='offline only, without 3D geometry')
    p.add_argument('folder')
    p.add_argument('--policy',required=True)
    p.add_argument('--request',required=True,help='options and deadline_s')
    p.add_argument('--out',required=True)
    p=sub.add_parser('recommend',help='offline local choice from a frozen observation')
    p.add_argument('policy')
    p.add_argument('observation')
    p=sub.add_parser('join',help='check one handoff across both journals')
    p.add_argument('policy')
    p.add_argument('front_dir')
    p.add_argument('contact_dir')
    p.add_argument('--protocol',required=True)
    p.add_argument('--posterior')
    p=sub.add_parser('freeze',help='lock both fitted versions and evaluation criteria')
    p.add_argument('front_bundle')
    p.add_argument('contact_bundle')
    p.add_argument('criteria')
    p.add_argument('--out',required=True)
    p=sub.add_parser('evaluate',help='summarize all declared held-out starts')
    p.add_argument('manifest')
    p.add_argument('starts')
    p.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    try:
        if args.op=='fit':
            out=rounds.fit(load_json(args.config),args.folders,algorithm=args.algorithm,
                           iterations=args.iterations,seed=args.seed,
                           previous=load_json(args.previous) if args.previous else None)
            session.save(args.out,out)
            result=rounds.summary(out)
        elif args.op=='replay':
            bundle=load_json(args.bundle)
            rounds.replay(bundle)
            result=rounds.summary(bundle)
        elif args.op=='export':
            snap=rounds.export(load_json(args.bundle))
            session.save(args.out,snap)
            result=dict(version=snap['version'], synthetic=snap['config']['synthetic'])
        elif args.op=='inspect':
            from .transition import load_candidate
            cand=load_candidate(args.folder,phase=args.phase)
            result={k:cand[k] for k in ('episode_id','synthetic','cutoff_s','feedback_time_s')}
            result.update(views={k:list(x.shape) for k,x in cand['frames'].items()},
                          opening=float(cand['state56'][7]), retired=len(cand['remaining']),
                          eligible_for_rl=False)
        elif args.op=='preview':
            from . import geometry, history, landmarks, perception, transition
            cal=load_json(args.calibration)
            snap=front.verify(load_json(args.policy))
            req=load_json(args.request)
            from ..design import keys
            keys(req, ('options','deadline_s','length','tolerances'))
            model=landmarks.load_model(args.detector)
            candidate=transition.load_candidate(args.folder)
            tool=geometry.OfflineRM75(cal['flange_T_tcp'],dh=cal.get('dh'))
            timing=history.load_model(args.history) if args.history else None
            views=perception.detect(candidate,model=model,calibration=cal,tool=tool,
                                    history_version=timing and timing['version'])
            report=flow.preview(args.folder,snap,deadline_s=req['deadline_s'],tool=tool,
                                views=views,options=req['options'],history_model=timing,
                                length=req['length'],audit_dir=args.out)
            result=report['decision']
            action=result['action']
            if action and action['mode']=='refine':
                segment=tool.segment(candidate['remaining'][:req['length']],action['delta'],
                                     **req['tolerances'])
                session.save(Path(args.out)/'geometry-only.json',segment)
        elif args.op=='preview-visual':
            from . import visual
            from ..design import keys
            req=load_json(args.request)
            keys(req,('options','deadline_s'))
            result=visual.preview(args.folder,load_json(args.policy),out=args.out,**req)['decision']
        elif args.op=='recommend':
            result=front.choose(load_json(args.policy),load_json(args.observation))
        elif args.op=='join':
            result=flow.join(args.front_dir,load_json(args.policy),args.contact_dir,args.protocol,
                             parent=load_json(args.posterior) if args.posterior else None)
        elif args.op=='freeze':
            result=flow.freeze(rounds.export(load_json(args.front_bundle)),
                               contact.replay(contact.load(args.contact_bundle)),**load_json(args.criteria))
            session.save(args.out,result)
        elif args.op=='evaluate':
            result=flow.evaluate(load_json(args.manifest),load_json(args.starts))
            session.save(args.out,result)
            result=result['totals']
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (ValueError, KeyError, OSError, TypeError, IndexError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
