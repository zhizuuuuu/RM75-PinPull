"""Local SFT replay. Resolve saved inputs by receipt time, never by later log time."""
from __future__ import annotations

import csv
import json
import math
import re
from bisect import bisect_right
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from PIL import Image

ROLES = ('hand', 'left', 'right')
LABEL = dict(hand='腕部', left='左侧', right='右侧')


def read_events(folder, issues):
    path = folder / 'events.jsonl'
    if not path.is_file():
        issues.append("没有事件文件，无法核对观测采用时刻")
        return []
    items = []
    with path.open(encoding='utf-8-sig') as f:
        for line_no, line in enumerate(f, 1):
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError()
                items.append(item)
            except ValueError:
                issues.append(f'事件第 {line_no} 行损坏，跳过该行')
    return items


def _real(value):
    return type(value) in (float, int) and math.isfinite(value)


class _Camera:
    def __init__(self, folder, role, issues):
        self.role = role
        self.path = folder/'video'/f'{role}_camera.mp4'
        self.ts, self.seq = [], {}
        self.jobs = []
        try:
            with self.path.with_name(role+'_camera_frames.csv').open(encoding='utf-8-sig',newline='') as f:
                for row in csv.DictReader(f):
                    t = float(row['monotonic_time_s'])
                    i, c = int(row['video_frame_index']), int(row['capture_index'])
                    if (not math.isfinite(t) or (self.ts and t <= self.ts[-1])
                            or i != len(self.ts) or c < 0 or (i and c <= prev)):
                        raise ValueError('录像编号或时钟异常')
                    self.seq[c+1] = i  # capture_index is zero-based, camera sequence starts at 1
                    self.ts.append(t)
                    prev = c
            if not self.ts:
                raise ValueError('无时间戳')
        except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
            issues.append(f'{LABEL[role]}录像索引不可用（{type(exc).__name__}）')
            self.ts, self.seq = [], {}
        if not self.path.is_file():
            issues.append(f'{LABEL[role]}录像缺失')

    def source(self, sequence, received):
        if type(sequence) is not int or sequence not in self.seq:
            return None
        i = self.seq[sequence]
        if received is not None and (not _real(received) or abs(received-self.ts[i]) > 1e-7):
            return None
        return i

    def schedule(self, row, key, idx):
        """Keep an empty path unless decoding actually succeeds."""
        row[key+'_frame'] = idx
        row[key+'_s'] = self.ts[idx] if idx is not None else None
        row[key+'_image'] = None
        if idx is not None:
            self.jobs.append((idx, row, key))

    def prior(self, row, key, stamp, issues):
        idx = bisect_right(self.ts, stamp)-1 if _real(stamp) else -1
        self.schedule(row, key, idx if idx >= 0 else None)
        age = stamp-self.ts[idx] if idx >= 0 else None
        row[key+'_age_ms'] = round(1000*age, 3) if age is not None else None
        if age is None:
            issues.append(f'{LABEL[self.role]}复核标记缺少此前画面或缺少时间')
        elif age > .05:
            issues.append(f'{LABEL[self.role]}复核帧距离标记超过 50 毫秒，详见时间表，勿作同步判断')

    def decode(self, out, issues):
        import av
        if not self.jobs or not self.path.is_file():
            return
        needed = {i for i, _, _ in self.jobs}
        files = {}
        try:
            with self.path.open('rb') as f, av.open(f, format='mp4') as media:
                media.streams.video[0].thread_type = 'AUTO'
                count = 0
                for i, frame in enumerate(media.decode(video=0)):
                    count += 1
                    if i in needed:
                        name = f'frames/{self.role}_{i:07}.png'
                        frame.to_image().save(out/name)
                        files[i] = name
                if len(self.ts) != count:
                    raise ValueError('录像帧数与时间表不一致')
        except (OSError, ValueError, IndexError, av.error.FFmpegError) as exc:
            issues.append(f'{LABEL[self.role]}录像读取失败或计数异常，未采用画面（{type(exc).__name__}）')
            return
        for i, row, key in self.jobs:
            row[key+'_image'] = files.get(i)


def _source_rows(folder, cams, out, events, issues):
    try:
        with np.load(folder/'feedback.npz', allow_pickle=False) as f:
            seqs, times, states = f['sequence'], f['received_at_s'], f['state']
        if (seqs.ndim != 1 or states.shape != (len(seqs),56) or times.shape != seqs.shape
                or not np.isfinite(times).all() or not (np.diff(seqs)>0).all()
                or not (np.diff(times)>0).all()):
            raise ValueError()
        seq_index = {int(s):i for i,s in enumerate(seqs)}
    except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile):
        seq_index = {}
        issues.append('未取得可用于核对的有效状态序列')
    indexes = sorted({int(m[1]) for p in folder.iterdir()
                      if (m:=re.fullmatch(r'(\d{5})_(?:prediction\.json|observation\.npz|actions\.npz)',p.name))})
    if not indexes:
        issues.append('没有保存的模型输入或预测块')
    for index in indexes:
        tag = f'{index:05}'
        row = dict(block=index+1, state_seq=None, state_time_s=None,
                   state_matches=None, timing_basis=None, log_s=None)
        try:
            pred = json.loads((folder/f'{tag}_prediction.json').read_text(encoding='utf-8-sig'))
            meta = pred["observation_timing"]
            if not isinstance(meta, dict):
                raise ValueError()
        except (OSError, KeyError, TypeError, ValueError):
            meta = {}
            issues.append(f'第 {index+1} 块缺少可读预测时间表')
        seq, stamp = meta.get('state_sequence'), meta.get('state_received_at_s')
        seq = seq if type(seq) is int else None
        stamp = stamp if _real(stamp) else None
        row.update(state_seq=seq, state_time_s=stamp)
        freeze = [x for x in events if seq is not None and x.get('event')=='observation_frozen'
                  and x.get('sequence')==seq and _real(x.get('monotonic_s'))]
        if len(freeze)==1:
            row['log_s'] = freeze[0]['monotonic_s']
        else:
            issues.append(f'第 {index+1} 块缺少唯一的冻结日志，保留输入单独查看')
        frame_times = meta.get('frame_received_s')
        frame_times = frame_times if isinstance(frame_times,dict) else {}
        frame_ids = meta.get("frame_sequences")
        frame_ids = frame_ids if isinstance(frame_ids,dict) else {}
        if not frame_times:
            sources = [e for e in events if e.get('event')=='observation_frames'
                       and e.get('index')==index and not e.get("final")
                       and isinstance(e.get("frame_received_s"),dict)]
            if len(sources)==1:
                frame_times = sources[0]["frame_received_s"]
        if meta.get("source") == "last_waypoint":
            accepted = [e for e in events if e.get("event")=="early_accepted" and e.get('index')==index
                        and e.get("source_sequence")==seq]
            if len(accepted)!=1:
                issues.append(f'第 {index+1} 块未见明确采用提前观测的证据')
        ids = {}
        for role, cam in cams.items():
            name = f'observation.images.{role}_camera'
            received = frame_times.get(name)
            ids[role] = cam.source(frame_ids.get(name), received)
            if frame_times and received is None:
                ids[role] = None
        row['timing_basis'] = 'sequence_and_time' if frame_times else 'sequence_and_skew'
        if all(i is not None for i in ids.values()):
            ts = [cams[k].ts[i] for k,i in ids.items()]
            recorded = [meta.get('image_skew_s'),meta.get('state_image_skew_s')]
            if stamp is None or not all(_real(v) for v in recorded) or (
                    abs(max(ts)-min(ts)-recorded[0])>1e-6 or
                    abs(max(abs(t-stamp) for t in ts)-recorded[1])>1e-6):
                ids = dict.fromkeys(ROLES)
        elif not frame_times:
            ids = dict.fromkeys(ROLES)
        for role in ROLES:
            if ids[role] is None:
                issues.append(f'第 {index+1} 块{LABEL[role]}录像来源无法核对')
            cams[role].schedule(row,role,ids[role])
            row[role+'_input'] = None
        try:
            with np.load(folder/f'{tag}_observation.npz',allow_pickle=False) as obs:
                for role in ROLES:
                    key = f'observation.images.{role}_camera'
                    if key not in obs or obs[key].shape!=(224,224,3) or obs[key].dtype!=np.uint8:
                        issues.append(f'第 {index+1} 块{LABEL[role]}模型输入缺失或形状异常')
                        continue
                    name = f'frames/input_{tag}_{role}.png'
                    Image.fromarray(obs[key]).save(out/name)
                    row[role+'_input'] = name
                if seq in seq_index and stamp is not None:
                    j = seq_index[seq]
                    row["state_matches"] = bool(abs(times[j]-stamp)<=1e-7 and
                                                np.array_equal(obs['observation.state'], states[j]))
        except (OSError, KeyError, TypeError, ValueError, EOFError, BadZipFile):
            issues.append(f'第 {index+1} 块输入存档缺失或无法读取')
        if row['state_matches'] is not True:
            issues.append(f'第 {index+1} 块输入状态未通过原反馈序号和内容核对')
        cams['hand'].prior(row, "log_hand", row["log_s"], issues)
        delta = (row['log_hand_s']-row['hand_s'] if None not in (row['log_hand_s'],row['hand_s']) else None)
        row['view_delta_ms'] = round(1000*delta, 4) if delta is not None else None
        yield row


def review_frames(folder, out, marks, issues):
    """Write image evidence under a new report. Never open a camera or a URL."""
    folder, out = Path(folder), Path(out)
    (out/'frames').mkdir()
    events = read_events(folder, issues)
    cams = {role:_Camera(folder,role,issues) for role in ROLES}
    inputs = list(_source_rows(folder, cams, out, events, issues))
    for mark in marks:
        for role, cam in cams.items():
            cam.prior(mark, role, mark["time_s"],issues)
    for cam in cams.values():
        cam.decode(out, issues)
    return inputs
