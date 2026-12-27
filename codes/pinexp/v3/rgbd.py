"""Causal wrist depth input for optional image-space v3 protocols.

The wrist frame must be SDK aligned at native color resolution. We store Z16 and
a validity mask implicitly (zero is missing), never impute missing depth. The
selected reference and the depth profile are frozen before the round starts.
"""
from __future__ import annotations

import numpy as np
from ..design import keys, name, number, require, digest
from .geometry import array

ROWS, COLS = 9, 16
DIM = ROWS*COLS*2
FIELDS = ('aligned_z16','depth_version','depth_received_s','rgbd_skew_s','color_id','depth_id')


def profile(metadata, *, max_skew_s, normalize_m):
    """Bind exact static camera metadata. The timing limits are study parameters."""
    p = {key:metadata[key] for key in ('serial','color','depth','align','depth_scale_m',
                                       'depth_to_color','fps')}
    p.update(max_skew_s=max_skew_s,normalize_m=normalize_m)
    return p


def validate(p,view):
    keys(p, ('serial','color','depth','align','depth_scale_m','depth_to_color','fps',
             'max_skew_s','normalize_m'))
    name(p['serial'],'wrist device serial')
    for k in ('depth_scale_m','max_skew_s','normalize_m','fps'):
        number(p[k],k,1e-12)
    require(p['align']=='rs.align(color)' and p['color']['wh']==view['size_wh'],
            'unaligned depth or changed resolution')
    for stream in ('color','depth'):
        cam = p[stream]
        keys(cam,('K','D','wh','model'))
        require(all(type(x) is int and x>0 for x in cam['wh']) and len(cam['wh'])==2,
                'size')
        name(cam['model'],'distortion model')
        k=array(cam['K'],(3,3),'camera intrinsics')
        array(cam['D'],(5,),'distortion')
        require(k[0,0]>0 and k[1,1]>0 and np.array_equal(k[2],[0,0,1]),'bad focal length')
    ext = p['depth_to_color']
    array(ext['rotation_column_major'],(9,),'rotation')
    array(ext['translation_m'],(3,),'translation')
    x,y,u,v = view['crop_xyxy']
    require(u-x>=COLS and v-y>=ROWS,'depth crop too small')


def from_archive(metadata, arrays, i, p):
    """Replay a paired frameset on its host arrival clock. No arm state inferred."""
    require(digest(profile(metadata,max_skew_s=p['max_skew_s'],normalize_m=p['normalize_m']))==
            digest(p),'changed depth source')
    item=metadata['stamps'][i]
    require(item['depth_domain']==item['color_domain'],'unrelated timestamp domains')
    return dict(aligned_z16=arrays['aligned_z16'][i],depth_version=digest(p),
                depth_received_s=item['host_received_s'],color_id=item['color'],depth_id=item['depth'],
                rgbd_skew_s=abs(item['depth_ms']-item['color_ms'])/1000)


def extract(p, view, raw, *, cutoff, hand_s):
    require(str(raw['depth_version'])==digest(p), 'changed RGB-D profile')
    arrival=number(float(raw['depth_received_s']),'depth not yet received',0,cutoff)
    require(arrival==hand_s, 'use a common frameset arrival time')
    number(float(raw['rgbd_skew_s']),'RGB-D skew',0,p['max_skew_s'])
    for field in ('color_id','depth_id'):
        i=np.asarray(raw[field])
        require(i.ndim==0 and i.dtype.kind in 'iu' and int(i)>=0, 'frame identity')
    depth=np.asarray(raw['aligned_z16'])
    require(depth.dtype==np.uint16 and depth.shape==tuple(reversed(view['size_wh'])),
            'aligned Z16 required')
    x,y,u,v=view['crop_xyxy']
    patch=depth[y:v,x:u]
    cells=[]
    # Return median of valid samples and coverage for each tile. The zero pair
    # encodes an empty tile explicitly. No backfill from older frames.
    for stripe in np.array_split(patch,ROWS):
        for tile in np.array_split(stripe,COLS,axis=1):
            valid=tile[tile!=0]
            cells.extend([float(np.median(valid)*p['depth_scale_m']) if valid.size else 0.,
                          float(valid.size/tile.size)])
    return cells


def features(p, data):
    a=array(data,(DIM,), 'depth summaries').reshape(-1,2)
    require((a>=0).all() and (a[:,1]<=1).all() and
            ((a[:,0]==0)==(a[:,1]==0)).all() and (a[:,1]>0).any(), 'depth missing or invalid')
    a[:,0]/=p['normalize_m']
    return a.ravel()/np.sqrt(ROWS*COLS)


def new_pair(before,after):
    if 'depth_id' in before:
        require(all(int(after[k])>int(before[k]) for k in ('color_id','depth_id')) and
                float(after['depth_received_s'])>float(before['depth_received_s']),
                'reused RGB-D frameset')
