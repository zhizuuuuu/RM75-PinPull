"""Local replay index for a completed teleoperation recording.

Only local host receipt times determine availability. Device clocks are used
within a wrist pair and for stream continuity, never to date a robot state.
CSV row numbers start at 2 (header = 1), JSONL lines at 1, video frames at 0.
No inference of commands, contact, exposure synchronization or RL eligibility.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import csv
import math
from pathlib import Path
import zlib

import numpy as np

from pinexp import asof
from pinexp.design import digest, load_json, require
from pinexp.v3 import rgbd

if __package__:
    from .depth_store import validate_index, read_depth
else:
    from depth_store import validate_index, read_depth


# Exploratory screens from pinexp/asof.py and 20261225-23-depth/checks/features.py.
MAX_SKEW_MS = 12.
BAD = (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError,
       AttributeError, csv.Error, zlib.error)
FIELDS = (
    'hand_row hand_frame hand_capture cutoff_s elapsed_s depth_row host_received_s '
    'color depth color_ms depth_ms color_domain depth_domain rgbd_skew_ms '
    'aligned_valid_fraction depth_sample_checked rgbd_valid '
    'left_row left_frame left_time_s left_age_ms right_row right_frame right_time_s right_age_ms '
    'last_packet_file last_packet_line last_packet_seq last_packet_s packet_age_ms '
    'feedback_line feedback_seq feedback_time_s gripper_position matched reasons'
).split()


def _csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, strict=True))


def _number(raw, index=False):
    x = int(raw) if index else float(raw)
    require(math.isfinite(x) and x >= 0, 'invalid time or index')
    return x


def _cameras(video, start, end, warnings, gaps):
    streams, bad = {}, set()
    for role in asof.CAMERAS:
        stream = []
        try:
            rows = _csv(video / (role + '_camera_frames.csv'))
            for line, r in enumerate(rows, 2):
                try:
                    t = _number(r['monotonic_time_s'])
                except BAD:
                    bad.add(role)
                    continue
                try:
                    frame = _number(r['video_frame_index'], True)
                    capture = _number(r['capture_index'], True)
                except BAD:
                    bad.add(role)
                    frame = capture = None
                stream.append(dict(time_s=t, frame=frame, capture=capture, line=line))
            asof.check_order(stream, 'frame')
            asof.check_order(stream, 'capture')
            require(all(r['frame'] == i for i,r in enumerate(stream)), 'video index gap')
        except BAD:
            bad.add(role)
        if role in bad:
            warnings.append(f'{role} 相机时间表缺失、损坏或乱序，停用该路匹配')
        if role != 'hand' and role in bad:
            stream = []
        streams[role] = [s for s in stream if start <= s['time_s'] <= end]
        if role not in bad:
            _count_gaps(streams[role], 'capture', role+'_capture', gaps)
        _count_slow(streams[role], role, gaps)
    return streams, bad


def _count_gaps(rows, key, label, gaps):
    gaps[label] = sum(max(0, b[key]-a[key]-1) for a,b in zip(rows, rows[1:]))


def _count_slow(rows, label, gaps):
    gaps[label+'_over_50ms'] = sum(b['time_s']-a['time_s'] > asof.AGE_S
                                   for a,b in zip(rows, rows[1:]))


def _packets(folder, start, end, warnings, gaps):
    # Errors retain their chronological position. Missing error logs cannot
    # establish which earlier feedback, if any, was still usable.
    packets = asof.packet_rows(folder)
    lines = Counter()
    formal = []
    for p in packets:
        file = 'feedback_errors.jsonl' if p['_rejected'] else 'feedback.jsonl'
        lines[file] += 1
        if start <= p['time_s'] <= end:
            p.update(line=lines[file], file=file, ok=asof.packet_ok(p))
            formal.append(p)
    invalid = sum(not p['ok'] for p in formal)
    if invalid:
        warnings.append(f'正式段有 {invalid} 条异常反馈，禁止越过异常回填')
    _count_gaps(formal, 'seq', 'feedback_seq', gaps)
    _count_slow(formal, 'feedback', gaps)
    return formal


def _missing(folder, start, end, gaps):
    path = folder/'record.json'
    meta = load_json(path).get('camera_capture',{}) if path.exists() else {}
    gaps['missing_framesets'] = sum(start <= _number(r['host_received_s']) <= end
                                    for r in meta.get('missing_framesets',[]))
    misses = {}
    for role in ('left','right'):
        times = meta.get('missing_uvc_s',{}).get(role+'_camera',[])
        misses[role] = sorted(t for t in map(_number,times) if start <= t <= end)
        gaps[role+'_uvc_misses'] = len(misses[role])
    return misses


def _match(row, streams, times, misses, bad, errors):
    t = row['cutoff_s']
    for role in ('left','right','feedback'):
        i = bisect_right(times[role], t)-1
        if i < 0:
            errors.append(role + ('_invalid_stream' if role in bad else '_missing'))
            continue
        item = streams[role][i]
        s = item['time_s']
        age = t-s
        # A skipped index makes the interval before the next item uncertain.
        key = 'seq' if role == 'feedback' else 'capture'
        gap = (t > s and i+1 < len(streams[role]) and
               streams[role][i+1][key] != item[key]+1)
        if role == 'feedback':
            row.update(last_packet_file=item['file'], last_packet_line=item['line'],
                       last_packet_seq=item['seq'], last_packet_s=s, packet_age_ms=age*1000)
            if not item['ok']:
                errors.append('invalid_packet')
                continue
        else:
            j = bisect_right(misses[role],t)-1
            if j >= 0 and misses[role][j] >= s:
                errors.append(role+'_uvc_miss')
                continue
        if gap:
            errors.append(role+'_gap')
        elif age > asof.AGE_S:
            errors.append(role+'_stale')
        elif role == 'feedback':
            row.update(feedback_line=item['line'], feedback_seq=item['seq'],
                       feedback_time_s=s, gripper_position=item['state'][7])
        else:
            row[role+'_row'] = item['line']
            row[role+'_frame'] = item['frame']
            row[role+'_time_s'] = s
            row[role+'_age_ms'] = age*1000


def _profile(video):
    meta = load_json(video/'depth_profile.json')
    p = rgbd.profile(meta, max_skew_s=MAX_SKEW_MS/1000, normalize_m=1.)
    wh = p['color']['wh']
    rgbd.validate(p, dict(size_wh=wh,crop_xyxy=[0,0,*wh]))
    require(meta.get('temporal_filter') is False and meta.get('hole_filling') is False,
            'unverified depth filtering')
    return p


def _pairs(video, start, end, profile, gaps, warnings):
    rows = _csv(video/'depth_frames.csv')
    try:
        validate_index(video,rows)
    except BAD:
        warnings.append('深度数据文件位置或长度校验失败，整组索引不可用')
        index_ok = False
    else:
        index_ok = True
    pairs = {}
    high = {}
    domain = None
    formal_started = False
    for line, r in enumerate(rows, 2):
        idx = _number(r['video_frame_index'],True)
        require(idx not in pairs, 'ambiguous depth index')
        issues = []
        data = dict(depth_row=line, depth_sample_checked=False)
        pairs[idx] = (r, data, issues)
        if not index_ok:
            issues.append('depth_index_invalid')
        try:
            for key in ('color','depth','color_ms','depth_ms','host_received_s','aligned_valid_fraction'):
                data[key] = _number(r[key], key in ('color','depth'))
            data.update(color_domain=r['color_domain'],depth_domain=r['depth_domain'])
            _number(r['capture_index'],True)
        except BAD:
            issues.append('invalid_depth_stamp')
            continue
        if not 0 < data['aligned_valid_fraction'] <= 1:
            issues.append('no_valid_depth')
        if not data['color_domain'] or data['color_domain'] != data['depth_domain']:
            issues.append('unrelated_clocks')
        else:
            if not formal_started and start <= data['host_received_s'] <= end:
                formal_started = True
                if domain is not None and data['color_domain'] != domain:
                    # Pre-roll clock stabilization must not invalidate a stable
                    # formal segment. Never compare values across clock domains.
                    warnings.append('腕部预录与正式段时钟域不同，已单独核对正式段')
                    domain = data['color_domain']
                    high.pop('color_ms',None)
                    high.pop('depth_ms',None)
            if domain is None:
                domain = data['color_domain']
            if data['color_domain'] != domain:
                issues.append('clock_domain_changed')
            skew = abs(data['color_ms']-data['depth_ms'])
            data['rgbd_skew_ms'] = skew
            if skew > MAX_SKEW_MS:
                issues.append('rgbd_skew')
        for key in ('color','depth','color_ms','depth_ms','host_received_s'):
            v = data[key]
            if key in high:
                if v <= high[key]:
                    issues.append(key+'_not_increasing')
                elif (key in ('color','depth') and start <= data['host_received_s'] <= end
                      and high['host_received_s'] >= start):
                    gaps[key+'_id'] += v-high[key]-1
            high[key] = max(v,high.get(key,v))
        if profile:
            for key, stream in (('native','depth'), ('aligned','color')):
                if [int(r[key+'_w']),int(r[key+'_h'])] != profile[stream]['wh']:
                    issues.append(key+'_size_mismatch')
    if index_ok and profile:
        formal = [v for v in pairs.values() if start <= v[1].get('host_received_s',-1) <= end]
        # Fast structural check on all rows, decode/CRC only at three positions.
        for i in sorted({0,len(formal)//2,len(formal)-1}) if formal else []:
            r, data, issues = formal[i]
            try:
                native, aligned = read_depth(video,r)
                for a, key in ((native,'depth'),(aligned,'color')):
                    require(a.dtype==np.uint16 and list(a.shape[::-1])==profile[key]['wh'], 'Z16 shape')
                fraction = np.count_nonzero(aligned)/aligned.size
                require(abs(data['aligned_valid_fraction']-fraction)<1e-9, 'coverage mismatch')
                data['depth_sample_checked'] = True
            except BAD:
                issues.append('depth_sample_invalid')
                warnings.append(f'深度表第 {data["depth_row"]} 行抽检失败')
    return pairs


def audit(folder, start, end):
    """Write one sync.csv row per formal wrist frame. Return a quality.json section."""
    folder = Path(folder)
    video = folder / 'video'
    start, end = _number(start), _number(end)
    require(start <= end,'invalid recording window')
    warnings, gaps, rejected = [], Counter(), Counter()
    streams, bad = _cameras(video,start,end,warnings,gaps)
    try:
        misses = _missing(folder,start,end,gaps)
    except BAD:
        misses = {}
        for role in ('left','right'):
            streams[role] = []
            bad.add(role)
        warnings.append('相机异常记录损坏，停用侧视匹配')
    try:
        streams['feedback'] = _packets(folder,start,end,warnings,gaps)
    except BAD:
        streams['feedback'] = []
        bad.add('feedback')
        warnings.append('反馈或异常日志缺失、损坏或乱序，停用反馈匹配')
    times = {key:[s['time_s'] for s in rows] for key,rows in streams.items()}
    try:
        profile = _profile(video)
    except BAD:
        profile = None
        warnings.append('深度标定或配置缺失或无效')
    try:
        pairs = _pairs(video,start,end,profile,gaps,warnings)
    except BAD:
        pairs = {}
        warnings.append('深度索引缺失、损坏或不唯一')
    hands = streams['hand']
    if not hands:
        warnings.append('正式段无可定位的腕部帧')
    paired_frames = {i for i,(_,d,_) in pairs.items() if start<=d.get('host_received_s',-1)<=end}
    if paired_frames != {h['frame'] for h in hands}:
        warnings.append('正式段腕部视频与深度索引未一一对应')
    matched = paired = sampled = 0
    skews = []
    path = folder/'sync.csv'
    with path.open('w',encoding='utf-8',newline='') as file:
        writer = csv.DictWriter(file,fieldnames=FIELDS)
        writer.writeheader()
        for h in hands:
            t = h['time_s']
            row = dict(hand_row=h['line'],hand_frame=h['frame'],hand_capture=h['capture'],
                       cutoff_s=t,elapsed_s=t-start)
            issues = []
            if 'hand' in bad:
                issues.append('hand_invalid_stream')
            if not profile:
                issues.append('depth_profile_invalid')
            if h['frame'] not in pairs:
                issues.append('depth_missing')
            else:
                raw,data,problems = pairs[h['frame']]
                row.update(data)
                issues.extend(problems)
                sampled += data['depth_sample_checked']
                if 'rgbd_skew_ms' in data:
                    skews.append(data['rgbd_skew_ms'])
                if data.get('host_received_s') != t:
                    issues.append('different_arrival')
                if raw.get('capture_index') != str(h['capture']):
                    issues.append('different_capture')
            row['rgbd_valid'] = not issues
            paired += row['rgbd_valid']
            _match(row,streams,times,misses,bad,issues)
            row.update(matched=not issues,reasons='|'.join(issues))
            matched += row['matched']
            rejected.update(issues)
            writer.writerow(row)
    if any(gaps.values()):
        warnings.append('正式段有缺帧、跳号或接收间隔超过 50 毫秒，见同步摘要')
    if rejected:
        warnings.append(f'{len(hands)-matched} 个正式腕部帧未配齐，原因见 sync.csv')
    return dict(total=len(hands),matched=matched,paired=paired,warnings=warnings,
                reasons=dict(rejected),gaps=dict(gaps),index=path.name,
                max_age_s=asof.AGE_S,max_skew_ms=MAX_SKEW_MS,
                observed_max_skew_ms=max(skews,default=None),sampled_depth_frames=sampled,
                depth_version=digest(profile) if profile else None,
                timebase='host_receipt',command_log=False,eligible_for_rl=False)
