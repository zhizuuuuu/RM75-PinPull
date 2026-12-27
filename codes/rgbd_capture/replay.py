"""Read one completed, locally recorded wrist packet. No SDK, dispatch or training.

Recheck causal selection from the original tables, including error barriers. MP4
images are decoded RGB, not the pre-encode pixels. This checks consistency, not
provenance of recordings edited in concert.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from pinexp import asof
from pinexp.design import digest, load_json, require
from pinexp.v3 import rgbd

if __package__:
    from . import sync_audit as sync
    from .depth_store import read_depth
else:
    import sync_audit as sync
    from depth_store import read_depth


def _video(video, role, index, count):
    path = video / (role+'_camera.mp4')
    require(path.is_file() and path.resolve() == path and path.stat().st_size > 0,
            f'missing or indirect {role} recording')
    meta = load_json(video/(role+'_camera_recording.json'))
    require(meta['recorded_frames']==count and meta['encoder_thread_stopped'] is True
            and not meta['error'] and 0 <= index < count, f'incomplete {role} recording')
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        require(cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT)==count,
                f'{role} container count disagrees with timestamp table')
        if index:
            require(cap.set(cv2.CAP_PROP_POS_FRAMES,index),f'cannot seek {role}')
        require(cap.get(cv2.CAP_PROP_POS_FRAMES)==index,f'wrong {role} seek position')
        ok,bgr = cap.read()
        require(ok and bgr is not None and bgr.dtype==np.uint8 and bgr.size
                and bgr.ndim==3 and bgr.shape[2]==3
                and cap.get(cv2.CAP_PROP_POS_FRAMES)==index+1,f'cannot decode {role} frame')
        return bgr[:,:,::-1].copy()
    finally:
        cap.release()


def _validated(folder, hand_frame):
    record = asof.validate_record(folder)
    synthetic = record['synthetic']
    require(type(synthetic) is bool and record['capture_schema']=='rm75_teleop_rgbd_v1'
            and record['status'] in ('saved','review_needed') and not record['errors']
            and record['source']==('synthetic_test' if synthetic else 'independent_teleoperation')
            and all(record[k] is False for k in ('command_log','vla_reference','eligible_for_rl','autonomous')),
            'expected a completed RGB-D teleoperation recording')
    start,end = record['start_s'],record['end_s']
    video = folder/'video'
    quality = load_json(folder/'quality.json')
    report = quality['rgbd']
    profile = sync._profile(video)
    require(report['depth_version']==digest(profile) and report['index']=='sync.csv'
            and report['max_age_s']==asof.AGE_S and report['max_skew_ms']==sync.MAX_SKEW_MS,
            'changed depth metadata or matching protocol')
    gaps,warnings = Counter(),[]
    streams,bad = sync._cameras(video,start,end,warnings,gaps)
    require(not bad,'invalid camera table')
    misses = sync._missing(folder,start,end,gaps)
    streams['feedback'] = sync._packets(folder,start,end,warnings,gaps)
    times = {k:[s['time_s'] for s in stream] for k,stream in streams.items()}
    pairs = sync._pairs(video,start,end,profile,gaps,warnings)
    rows = sync._csv(folder/'sync.csv')
    require(len(rows)==report['total']==len(streams['hand'])
            and report['matched']==sum(r['matched']=='True' for r in rows)
            and report['paired']==sum(r['rgbd_valid']=='True' for r in rows)
            and all(list(r)==sync.FIELDS and r['hand_frame']==str(h['frame'])
                    for r,h in zip(rows,streams['hand'])), 'inconsistent sync index')
    hits = [(r,h) for r,h in zip(rows,streams['hand']) if h['frame']==hand_frame]
    require(len(hits)==1 and hits[0][0]['matched']=='True', 'frame absent or unmatched')
    row,h = hits[0]
    t = h['time_s']
    depth,data,issues = pairs[hand_frame]
    require(not issues and data['host_received_s']==t and int(depth['capture_index'])==h['capture'],
            'invalid wrist pairing')
    # Recompute the selected row. Never trust 'matched' or seek by a pasted line number.
    expected = dict(hand_row=h['line'],hand_frame=h['frame'],hand_capture=h['capture'],
                    cutoff_s=t,elapsed_s=t-start,**data,rgbd_valid=True,matched=True,reasons='')
    errors = []
    sync._match(expected,streams,times,misses,bad,errors)
    require(not errors and row=={k:str(v) for k,v in expected.items()},
            'changed sync row or invalid causal selection')
    packets = [p for p in streams['feedback'] if p['seq']==expected['feedback_seq']]
    require(len(packets)==1 and packets[0]['ok'], 'invalid feedback')
    native,aligned = read_depth(video,depth)  # always check the chosen block, including CRC
    raw = dict(time_s=t,hand_s=t,left_s=expected['left_time_s'],right_s=expected['right_time_s'],
               feedback_s=expected['feedback_time_s'],seq=expected['feedback_seq'],
               state56=np.asarray(packets[0]['state'],dtype=np.float64),
               aligned_z16=aligned,depth_version=digest(profile),depth_received_s=data['host_received_s'],
               color_id=data['color'],depth_id=data['depth'],rgbd_skew_s=data['rgbd_skew_ms']/1000)
    wh = profile['color']['wh']
    rgbd.extract(profile,dict(size_wh=wh,crop_xyxy=[0,0,*wh]),raw,cutoff=t,hand_s=t)
    for role in asof.CAMERAS:
        q = quality['videos'][role]
        require(q['available_frames']==q['count']==len(streams[role]) and q['first_frame_decoded'] is True,
                f'inconsistent {role} video quality')
        count = len(sync._csv(video/(role+'_camera_frames.csv')))
        raw[role] = _video(video,role,expected[role+'_frame'],count)
    require(list(raw['hand'].shape[1::-1])==wh,'wrong wrist color dimensions')
    return dict(trial_id=record['trial_id'],hand_frame=hand_frame,synthetic=synthetic,raw=raw,
                native_z16=native,profile=profile,index=expected,eligible_for_rl=False,
                command_log=False,vla_reference=False,autonomous=False)


def read_packet(folder, hand_frame):
    """Return one matched observation by zero-based wrist video index including preroll.

    Pass result['raw'] and result['profile'] to pinexp.v3.rgbd.extract with
    cutoff=raw['time_s'], hand_s=raw['hand_s'] and a registered wrist crop.
    This function opens local files read-only. No output directory is created.
    """
    require(type(hand_frame) is int and hand_frame >= 0, 'invalid wrist video index')
    try:
        return _validated(Path(folder).resolve(strict=True),hand_frame)
    except sync.BAD as exc:
        raise ValueError(f'cannot replay wrist frame {hand_frame}: {exc}') from exc
