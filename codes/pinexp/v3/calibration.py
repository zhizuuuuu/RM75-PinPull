"""Offline verification of imported camera and grasp-frame calibration.

Known target points are measured independently in the base frame. For the hand
camera a different measured flange pose is required for each recorded view.
This report never grants equipment permissions or estimates missing references.
"""
from __future__ import annotations
import argparse
import numpy as np
from ..design import require, name, keys, load_json, digest, number, names
from .geometry import array, frame, triangulate
from .perception import rectify, calibration_version
from .session import save, VIEWS


def bind_controller(cal, report):
    """Attach only the verified arm parameters. Never infer a grasp transform."""
    from .geometry import _dh_values
    calibration_version(cal)
    require(cal['synthetic'] is False and 'dh' not in cal, 'real unbound calibration required')
    require(report['disconnect']==0 and report['errors']==[] and report['motion_commands'] is False and
            report['settings_changed'] is False, 'incomplete read-only controller record')
    queries=report['queries']
    code,info=queries['rm_get_robot_info']
    require(code==0 and info['arm_dof']==7 and info['arm_model']=='RM_75' and
            info['force_type']=='6FB-V','unknown model')
    code,dh=queries['rm_get_DH_data']
    require(code==0,'DH query failed')
    _dh_values(dh)
    return dict(cal,dh=dh,evidence=digest(dict(calibration=cal,controller=report)))


def check(cal, samples):
    version=calibration_version(cal)
    require(samples, 'no independent check observations')
    names([s['sample'] for s in samples], 'sample IDs')
    rows=[]
    for s in samples:
        keys(s, ('sample','synthetic','evidence','flange','base_point_m','pixels','measured_tcp_m'))
        keys(s['pixels'], VIEWS)
        require(cal['synthetic'] is s['synthetic'] and type(s['synthetic']) is bool and
                name(s['evidence'],'witness') != cal['evidence'], 'non-independent sample')
        tcp=frame(s['flange']) @ frame(cal['flange_T_tcp'])
        tcp_error = np.linalg.norm(tcp[:3,3] - array(s['measured_tcp_m'],(3,),'measured tool position'))
        real=array(s['base_point_m'],(3,),'independent point')
        projections,points,errors = [],[],{}
        for role in VIEWS:
            cam=cal['cameras'][role]
            require(cam['parent']==('tcp' if role=='hand' else 'base'), 'camera parent')
            p=(tcp if role=='hand' else np.eye(4)) @ frame(cam['parent_T_camera'])
            m=array(cam['K'],(3,3),'K') @ np.linalg.inv(p)[:3]
            projections.append(m)
            uv=array(s['pixels'][role],(2,),'uv')
            require((uv>=0).all() and (uv<cam['size_wh']).all(), 'outside image')
            pt=rectify(uv,cam['K'],cam['D'])
            points.append(pt)
            predicted=m @ np.r_[real,1]
            require(predicted[2]>0, 'behind image')
            errors[role]=float(np.linalg.norm(predicted[:2]/predicted[2]-pt))
        recovered,residual=triangulate(projections,points,min_angle_rad=cal['min_angle_rad'],
                                       max_reprojection_px=cal['max_reprojection_px'])
        rows.append(dict(sample=s['sample'], measured_tcp_error_mm=float(tcp_error*1000),
                         position_error_mm=float(1000*np.linalg.norm(real-recovered)),
                         independent_reprojection_px=errors, internal_reprojection_px=residual))
    return dict(version=version,observations=digest(samples),synthetic=cal['synthetic'],
                maxima={k:max(row[k] for row in rows) for k in ('measured_tcp_error_mm','position_error_mm')},
                samples=rows, motion_authorized=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('calibration')
    p.add_argument('samples',nargs='?')
    p.add_argument('--bind-controller')
    p.add_argument('--out',required=True)
    args=p.parse_args()
    if bool(args.samples)==bool(args.bind_controller):
        p.error('provide either independent samples or --bind-controller')
    cal=load_json(args.calibration)
    if args.bind_controller:
        save(args.out,bind_controller(cal,load_json(args.bind_controller)))
    else:
        save(args.out,check(cal,load_json(args.samples)))


if __name__=='__main__':
    main()
