"""Offline diagnostics on a stationary stack of SDK align(color) Z16 frames.

The caller verifies alignment, zero RGB distortion, scale, stationary acquisition
and object identity. A robust depth projected on the specified pixel ray is a
camera-frame approximation. It is neither a TCP estimate nor a motion command.
"""
from hashlib import sha256
from numbers import Integral, Real

import numpy as np

from ..design import keys, name, require


OBJECTS = ('ring', 'left_tip', 'right_tip')
LIMITS = ('min_frames', 'min_coverage', 'min_depth_m', 'max_depth_m',
          'max_spread_m', 'max_drift_m')


def _integer(x, field, minimum=0):
    require(isinstance(x, Integral) and not isinstance(x, bool) and x >= minimum, field)
    return int(x)


def _real(x, field):
    require(isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x), field)
    return float(x)


def _limits(values):
    keys(values, LIMITS, ('min_pixels',))
    cfg = {k: _real(values[k], k) for k in LIMITS[1:]}
    cfg['min_frames'] = _integer(values['min_frames'], 'min_frames', 2)
    cfg['min_pixels'] = _integer(values.get('min_pixels', 1), 'min_pixels', 1)
    require(0 < cfg['min_coverage'] <= 1 and 0 < cfg['min_depth_m'] < cfg['max_depth_m']
            and cfg['max_spread_m'] >= 0 and cfg['max_drift_m'] >= 0, 'invalid depth thresholds')
    return cfg


def _region(z, scale, k, specification, limits, mask):
    n, height, width = z.shape
    keys(specification, ('u','v','radius'))
    u,v,r = (_integer(specification[key], key) for key in ('u','v','radius'))
    require(r <= u < width-r and r <= v < height-r, 'pixel disk outside color frame')
    block = np.s_[v-r:v+r+1, u-r:u+r+1]
    yy,xx = np.ogrid[-r:r+1,-r:r+1]
    disk = xx*xx + yy*yy <= r*r
    area = int(disk.sum())
    issues = []
    if mask is not None:
        disk &= mask[block]
        if not mask[v,u]:
            issues.append('pixel_outside_reviewed_mask')
    count = int(disk.sum())
    if count < limits['min_pixels']:
        issues.append('insufficient_region')
    if n < limits['min_frames']:
        issues.append('insufficient_frames')
    samples = z[(slice(None), *block)][:,disk]
    medians, coverage, spreads, counts = [], [], [], []
    mixed = False
    outside = False
    for raw in samples:
        valid = raw[raw != 0].astype(float)*scale
        counts.append(len(valid))
        coverage.append(len(valid)/count if count else 0.)
        if not len(valid):
            medians.append(None)
            spreads.append(None)
            continue
        if valid.min() < limits['min_depth_m'] or valid.max() > limits['max_depth_m']:
            outside = True
        lo,mid,hi = np.percentile(valid, [5,50,95])
        medians.append(float(mid))
        spreads.append(float(hi-lo))
        # Also catch a sparse, separated layer that the central 90% misses.
        if len(valid)>1 and np.max(np.diff(np.sort(valid))) > limits['max_spread_m'] + 1e-12:
            mixed = True
    values = [x for x in medians if x is not None]
    median = float(np.median(values)) if values else None
    spread = max((x for x in spreads if x is not None),default=None)
    drift = float(max(values)-min(values)) if len(values)>=2 else None
    if min(counts) < limits['min_pixels'] or min(coverage) < limits['min_coverage']:
        issues.append('missing_depth')
    if outside:
        issues.append('depth_out_of_range')
    if mixed or (spread is not None and spread > limits['max_spread_m']+1e-12):
        issues.append('mixed_depth')
    if drift is not None and drift > limits['max_drift_m']+1e-12:
        issues.append('unstable_depth')
    xyz = None
    if not issues:
        xyz = [float((u-k[0,2])*median/k[0,0]), float((v-k[1,2])*median/k[1,1]), median]
        require(np.isfinite(xyz).all(), 'non-finite projection')
    return dict(u=u,v=v,radius=r,disk_pixels=area,region_pixels=count,
                mask_sha256=sha256(mask.tobytes()).hexdigest() if mask is not None else None,
                accepted=not issues,reasons=issues,coverage=float(np.mean(coverage)),
                min_frame_coverage=min(coverage),median_m=median,spread_m=spread,drift_m=drift,
                xyz_m=xyz,frame_medians_m=medians,frame_spreads_m=spreads,
                frame_coverage=coverage,nonzero_counts=counts)


def measure(z16, depth_scale_m, K, regions, *, thresholds, masks=None, review_ref=None,
            distortion=None):
    """Measure named full-resolution pixel disks in aligned color coordinates.

    Zero values are missing. Coverage is over the disk intersected with its
    optional HxW boolean mask. Each frame must pass independently. Report the
    median of frame medians, largest frame P95-P05 and range of frame medians.
    Rejected disks retain diagnostics but have no xyz_m. Only externally
    reviewed, non-overlapping masks can support a relative position.
    """
    z = np.asarray(z16)
    require(z.ndim==3 and all(z.shape) and z.dtype.kind=='u' and z.dtype.itemsize==2,
            'expected a nonempty (frames,height,width) Z16 stack')
    n,h,w = z.shape
    scale = _real(depth_scale_m, 'depth_scale_m')
    require(0 < scale and np.isfinite(65535*scale), 'invalid depth scale')
    k = np.asarray(K)
    require(k.shape==(3,3) and k.dtype.kind in 'fiu' and np.isfinite(k).all()
            and k[0,0]>0 and k[1,1]>0 and k[0,1]==k[1,0]==0
            and 0<=k[0,2]<w and 0<=k[1,2]<h and np.array_equal(k[2],[0,0,1]),
            'invalid aligned RGB intrinsics')
    k = k.astype(float)
    if distortion is not None:
        d = np.asarray(distortion)
        require(d.ndim==1 and d.size>0 and d.dtype.kind in 'fiu' and (d==0).all(),
                'zero RGB distortion required')
    limits = _limits(thresholds)
    require(isinstance(regions,dict) and regions, 'no regions')
    reviewed = {}
    if masks is not None:
        require(isinstance(masks,dict) and masks and set(masks)<=set(regions),
                'expected masks for named regions')
        name(review_ref, 'external mask review')
        for key,value in masks.items():
            a = np.asarray(value)
            require(a.shape==(h,w) and a.dtype==np.bool_, 'expected HxW boolean object mask')
            reviewed[key] = a
    else:
        require(review_ref is None, 'review without masks')
    measured = {name(key,'region'): _region(z,scale,k,spec,limits,reviewed.get(key))
                for key,spec in regions.items()}
    relative, reason = None, None
    if not all(k in reviewed for k in OBJECTS):
        reason = 'missing_reviewed_masks'
    elif not all(measured[k]['accepted'] for k in OBJECTS):
        reason = 'rejected_region'
    elif any(np.any(reviewed[a] & reviewed[b]) for i,a in enumerate(OBJECTS) for b in OBJECTS[i+1:]):
        reason = 'overlapping_masks'
    else:
        ring,left,right = [np.asarray(measured[k]['xyz_m']) for k in OBJECTS]
        center = (left+right)/2
        relative = dict(midpoint_m=center.tolist(),ring_minus_midpoint_m=(ring-center).tolist())
    return dict(schema='rm75-aligned-depth-1',frame='color_optical',axes='right,down,forward',
                frames=n,size_wh=[w,h],K=k.tolist(),depth_scale_m=scale,thresholds=limits,
                regions=measured,review_ref=review_ref,relative=relative,relative_reason=reason,
                motion_authorized=False)
