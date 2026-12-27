"""Connect raw RGB landmarks to metric projection using explicit, versioned calibration."""
from __future__ import annotations
import numpy as np

from ..design import digest, require, name, keys, number
from .geometry import array, frame
from .session import VIEWS


def rectify(pixel, matrix, distortion, *, tolerance_px=.01):
    """Undistort one pixel. Coefficient order k1, k2, p1, p2, k3."""
    k = array(matrix,(3,3),'camera matrix')
    require(k[0,0]>0 and k[1,1]>0 and np.allclose(k[2],[0,0,1]), 'intrinsics')
    k1,k2,p1,p2,k3 = array(distortion,(5,), 'Brown-Conrady coefficients')
    u = array(pixel,(2,), 'raw pixel')
    raw = np.linalg.solve(k,np.r_[u,1])[:2]
    x,y = raw
    for _ in range(20):
        r = x*x+y*y
        require(np.isfinite(r) and r<1e6, 'diverging projection')
        factor = 1+r*(k1+r*(k2+r*k3))
        require(factor>1e-8,'bad radial model')
        extra = np.array([2*p1*x*y+p2*(r+2*x*x),p1*(r+2*y*y)+2*p2*x*y])
        projected = (k @ np.r_[factor*np.array([x,y])+extra,1])[:2]
        if np.linalg.norm(projected-u) <= tolerance_px:
            return (k @ np.array([x,y,1]))[:2].tolist()
        x,y = (raw-extra)/factor
    raise ValueError('failed undistortion')


def calibration_version(calibration):
    keys(calibration,('cameras','flange_T_tcp','synthetic','evidence','min_angle_rad',
                      'max_reprojection_px','max_skew_s'), ('dh',))
    keys(calibration['cameras'],VIEWS)
    name(calibration['evidence'],'calibration reference')
    frame(calibration['flange_T_tcp'])
    if 'dh' in calibration:
        from .geometry import _dh_values
        _dh_values(calibration['dh'])
    number(calibration['max_skew_s'],'synchronization',1e-9)
    return digest(calibration)


def calibrated(candidate, detection, calibration, *, current_tcp, history_version):
    """Camera extrinsics are camera-to-parent transforms in metres.

    Use measured TCP for the eye-in-hand camera and base for fixed views.
    All coordinates refer to the full-resolution unpadded image.
    """
    version=calibration_version(calibration)
    keys(detection,('centers','axes','seq','episode_id','synthetic','version','pixel_convention'))
    require(detection['pixel_convention']=='raw_rgb_zero_based_pixel_center_xy' and
            candidate['synthetic'] is calibration['synthetic'] is detection['synthetic'] and
            detection['episode_id']==candidate['episode_id'] and
            detection['seq']==candidate['record']['feedback_seq'], 'unmatched detection or calibration')
    times=[candidate['frame_times_s'][role] for role in VIEWS]+[candidate['feedback_time_s']]
    require(max(times)-min(times)<=calibration['max_skew_s'] and max(times)<=candidate['cutoff_s'],
            'asynchronous cameras')
    projections, centers, axes={}, {}, {}
    for role in VIEWS:
        cam=calibration['cameras'][role]
        keys(cam,('size_wh','K','D','parent','parent_T_camera'))
        h,w=candidate['frames'][role].shape[:2]
        require(cam['size_wh']==[w,h] and cam['parent']==('tcp' if role=='hand' else 'base'),
                'wrong calibration resolution or kinematic chain')
        base=frame(current_tcp) if role=='hand' else np.eye(4)
        extrinsics=np.linalg.inv(base @ frame(cam['parent_T_camera']))
        for channel, result in [('centers',centers),('axes',axes)]:
            u=array(detection[channel][role],(2,),'pixel')
            require(0<=u[0]<w and 0<=u[1]<h,'outside camera image')
            result[role]=rectify(u,cam['K'],cam['D'])
        projections[role]=(np.asarray(cam['K']) @ extrinsics[:3]).tolist()
    return dict(episode_id=candidate['episode_id'],seq=detection['seq'],perception=detection['version'],
                tool=version, target='pull_out_lu',projection=projections,centers=centers,axes=axes,
                min_angle_rad=calibration['min_angle_rad'],max_reprojection_px=calibration['max_reprojection_px'],
                history_version=history_version)


def detect(candidate, *, model, calibration, tool, history_version):
    from .landmarks import predict
    require(np.array_equal(tool.tool,frame(calibration['flange_T_tcp'])), 'wrong TCP')
    if not calibration['synthetic']:
        require(calibration.get('dh') is not None and calibration['dh']==getattr(tool,'dh',None),
                'controller DH not bound to tool')
    detection=predict(model,candidate)
    return calibrated(candidate,detection,calibration,
                      current_tcp=tool.fk(candidate['state56'][:7]),history_version=history_version)
