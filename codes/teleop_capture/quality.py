"""Read completed files locally. All times are host monotonic receive times.

Video frame numbers are original zero-based encoded indices including preview.
Side deltas are side minus hand. Feedback age is hand minus feedback.
This is a recording audit, not a classifier or a control loop.
"""
from __future__ import annotations

import bisect
import csv
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def _time(value):
    t = float(value)
    if not math.isfinite(t):
        raise ValueError("nonfinite time")
    return t


def _index(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)) or int(value) < 0:
        raise ValueError("invalid index")
    return int(value)


def _timing(rows, label, warnings):
    # Examine acquisition order before sorting for lookup.
    delta = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    if not rows:
        warnings.append(f"{label}在录制窗口内没有有效记录")
    elif not delta:
        warnings.append(f"{label}只有一条，无法检查连续性")
    elif min(delta) <= 0:
        warnings.append(f"{label}时间戳重复或倒退")
    if any(b[1] != a[1] + 1 for a, b in zip(rows, rows[1:])):
        warnings.append(f"{label}序号不连续")
    hz = len(delta) / (rows[-1][0] - rows[0][0]) if delta and min(delta) > 0 else None
    return dict(count=len(rows), hz=hz, max_gap_s=max(delta, default=None))


def _feedback(path, start, end, warnings):
    rows, invalid = [], 0
    status = {key: Counter() for key in ('online_code', 'system', 'dof_state', 'dof_error')}
    try:
        with path.open(encoding='utf-8-sig') as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    t = _time(obj['time_s'])
                    if not start <= t <= end:
                        continue
                    # A rejected RM+ packet may carry fault codes but no state.
                    for key, counts in status.items():
                        code = obj.get(key)
                        counts[str(code) if type(code) is int else 'unknown'] += 1
                    seq = _index(obj['seq'])
                    if obj.get('error'):
                        raise ValueError("rejected packet")
                    state = np.asarray(obj['state'], dtype=np.float64)
                    if state.shape != (56,) or not np.isfinite(state).all():
                        raise ValueError("invalid state")
                except (KeyError, TypeError, ValueError, OverflowError):
                    invalid += 1
                    continue
                rows.append((t, seq, state))
    except (OSError, UnicodeError):
        warnings.append("反馈文件缺失或读取不完整")
    if invalid:
        warnings.append(f"反馈有 {invalid} 条无法解析或状态无效，已跳过")
    timing = _timing(rows, "反馈", warnings)
    for key, counts in status.items():
        if counts.get('unknown'):
            warnings.append(f"夹爪 {key} 缺失或格式无效")
        codes = set(counts) - {'0', 'unknown'}
        if key == 'dof_state':
            codes -= {'1', '2'}
            if '3' in codes:
                warnings.append("夹爪出现力控停止，需复看")
                codes.remove('3')
        if codes:
            warnings.append(f"夹爪 {key} 出现需核对的状态码 {', '.join(sorted(codes))}")
    info = dict(feedback_count=len(rows), feedback_hz=timing['hz'],
                feedback_max_gap_s=timing['max_gap_s'],
                feedback_intervals_over_20ms=sum(b[0]-a[0]>0.02 for a,b in zip(rows,rows[1:])), invalid_feedback_rows=invalid,
                status_counts=status, gripper_min=None, gripper_max=None,
                gripper_changed=False, joint_span=None, wrench_span=None)
    if rows:
        x = np.stack([r[2] for r in rows])
        span = np.ptp(x, axis=0)
        info.update(gripper_min=float(x[:, 7].min()), gripper_max=float(x[:, 7].max()),
                    gripper_changed=bool(span[7]), joint_span=span[:7].tolist(),
                    wrench_span=span[13:19].tolist(), gripper_speed_span=float(span[32]),
                    gripper_current_span=float(span[44]))
        if not span[7]:
            warnings.append("夹爪位置读数未变化，无法据此确认开合")
        if not span[:7].any():
            warnings.append("七个关节位置读数均未变化")
        if not span[13:19].any():
            warnings.append("腕部六维力读数未变化")
    return sorted((r[0], r[1]) for r in rows), info


def _probe(path, index):
    """Read the container count and at most one image, never open a device."""
    if not path.is_file():
        raise FileNotFoundError(path)
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise OSError("cannot open recording")
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if index is None:
            return count, None
        if index and not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
            return count, False
        ok, image = cap.read()
        return count, bool(ok and image is not None and image.size)
    finally:
        cap.release()


def _video(folder, role, label, start, end, warnings):
    base = folder / f'{role}_camera'
    rows, invalid, total = [], 0, 0
    try:
        with base.with_name(base.name + '_frames.csv').open(encoding='utf-8-sig', newline='') as f:
            for item in csv.DictReader(f):
                total += 1
                try:
                    t = _time(item['monotonic_time_s'])
                    if start <= t <= end:
                        rows.append((t, _index(item['video_frame_index']), _index(item['capture_index'])))
                except (ValueError, TypeError, KeyError, OverflowError):
                    invalid += 1
    except (OSError, UnicodeError, csv.Error):
        warnings.append(f"{label}时间表缺失或读取不完整")
    if invalid:
        warnings.append(f"{label}有 {invalid} 行时间或索引无效")
    info = _timing(rows, label, warnings)
    if any(b[2] != a[2] + 1 for a, b in zip(rows, rows[1:])):
        warnings.append(f"{label}采集序号不连续，可能丢帧")
    # Counts for the entire container only check file integrity, not window coverage.
    try:
        meta = json.loads(base.with_name(base.name + '_recording.json').read_text(encoding='utf-8-sig'))
        if _index(meta['recorded_frames']) != total:
            warnings.append(f"{label}文件元数据与时间表总帧数不符")
        info["file_dropped_frames"] = meta.get("dropped_frames")
        if meta.get("dropped_frames"):
            warnings.append(f"{label}全文件存在丢帧，包含预录")
        if meta.get('error') or meta.get('encoder_thread_stopped') is False:
            warnings.append(f"{label}编码异常或未结束")
    except (OSError, ValueError, TypeError, KeyError):
        warnings.append(f"{label}录像元数据缺失或无效")
    try:
        count, decoded = _probe(base.with_suffix('.mp4'), rows[0][1] if rows else None)
    except Exception:
        # Both backend-specific cv2.error and missing/invalid files are recoverable.
        warnings.append(f"{label}录像无法打开或检查")
        count, decoded = 0, None
    else:
        if count != total:
            warnings.append(f"{label}视频文件与时间表总帧数不符")
        if decoded is False:
            warnings.append(f"{label}窗口首帧未能解码")
    valid = sorted((t, index) for t, index, _ in rows if index < count)
    if len(valid) != len(rows):
        warnings.append(f"{label}存在无法对应视频的帧索引")
    info.update(available_frames=len(valid), first_frame_decoded=decoded)
    return valid, info


def _write_index(path, videos, signals):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['hand_frame', 'hand_time_s', 'left_frame', 'left_time_s', 'left_delta_s',
                         'right_frame', 'right_time_s', 'right_delta_s', 'feedback_seq',
                         'feedback_time_s', 'feedback_age_s'])
        missing = 0
        for t, index in videos['hand']:
            row = [index, t]
            for role in ('left', 'right'):
                side = videos[role]
                j = bisect.bisect_left(side, (t,))
                if side:
                    ts, n = min(side[max(0, j-1):j+1], key=lambda p: abs(p[0] - t))
                    row.extend([n, ts, ts - t])
                else:
                    row.extend([None] * 3)
            j = bisect.bisect_right(signals, (t, math.inf))
            if j:
                ts, seq = signals[j - 1]
                row.extend([seq, ts, t - ts])
            else:
                missing += 1
                row.extend([None] * 3)
            writer.writerow(row)
    return missing


def analyze(folder: Path, start_s: float, end_s: float) -> dict:
    """Inspect [start_s, end_s] and write frames.csv beside the original files."""
    folder = Path(folder)
    warnings = []
    try:
        start, end = _time(start_s), _time(end_s)
        if end < start:
            raise ValueError("invalid window")
    except (ValueError, TypeError, OverflowError):
        warnings.append("录制时间窗口无效")
        start, end = 1., 0.
    signals, report = _feedback(folder/'feedback.jsonl', start, end, warnings)
    videos, report['videos'] = {}, {}
    for role, label in [('hand', '腕部相机'), ('left', '左相机'), ('right', '右相机')]:
        videos[role], report['videos'][role] = _video(folder/'video', role, label, start, end, warnings)
    try:
        missing = _write_index(folder/'frames.csv', videos, signals)
        if missing:
            warnings.append(f"{missing} 个腕部帧没有窗口内当前或更早的反馈")
    except OSError:
        warnings.append("无法写入 frames.csv")
    report['warnings'] = warnings
    return report
