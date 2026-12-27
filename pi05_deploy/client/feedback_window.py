"""Observation timing for attended trials.

All stamps are local receipt times. Evidence of quiet feedback does not certify
a physical stop. Only the main thread waits here, never the command worker.
"""
from __future__ import annotations

import time

import numpy as np

from client.execution import ExecutionFault
from shared import clock
from shared.contract import IMAGE_KEYS


WINDOW_S = 0.25
INTERBLOCK_S = 1.25
MAX_GAP_S = 0.05
MAX_SPREAD_DEG = 0.01
ATTENDED_SPREAD_DEG = 0.5
MAX_SNAPSHOT_DRIFT_MDEG = 10
MAX_SNAPSHOT_DRIFT_DEG = MAX_SNAPSHOT_DRIFT_MDEG / 1000
MIN_SAMPLES = 20
TAIL_S = 0.20
TIMEOUT_S = 4.0


def frames_after_ack(controller, cameras, limits, emit, *, index, final=False):
    """Read new views once the device no longer reports joint motion."""
    entered = clock.monotonic()
    deadline = entered + limits['startup_timeout_s']
    ready = after_ack = None
    while clock.monotonic() < deadline:
        controller.check_health()
        if not controller.between_chunks_ready or controller.gripper_inflight:
            ready = after_ack = None
        elif after_ack is None:
            # The first slow stop runs asynchronously. Do not reuse a
            # pre-ACK idle packet just because it arrived after entry.
            after_ack = clock.monotonic()
        elif not controller.ready_for_capture(after_ack):
            ready = None
        else:
            if ready is None:
                ready = clock.monotonic()
            cutoff = ready + (TAIL_S if final else 0)
            frames = cameras.read_frames(timeout_s=max(0., deadline - clock.monotonic()))
            stamps = {k: float(frames[k].captured_at_s) for k in IMAGE_KEYS}
            now = clock.monotonic()
            if not np.isfinite(list(stamps.values())).all() or max(stamps.values()) > now:
                raise ExecutionFault('无效的相机时间戳')
            if not controller.ready_for_capture(after_ack):
                ready = None
            elif min(stamps.values()) > cutoff and now < deadline:
                controller.check_health()
                emit(dict(event='observation_frames', index=index, final=final, ready_s=ready,
                          feedback_after_s=after_ack,
                          frame_received_s=stamps, monotonic_s=now, physical_stop_confirmed=False))
                return frames
        time.sleep(.005)
    raise ExecutionFault('未等到缓停回执、设备空闲反馈和三路新画面')


def _motion_since_observation(rows, times, q, snapshot, details):
    """Check all rolling spans and all deviations from the measured inference state."""
    ix = int(np.searchsorted(times, snapshot.received_at_s))
    if (ix >= len(rows) or times[ix] != snapshot.received_at_s
            or rows[ix].sequence != snapshot.sequence
            or not np.array_equal(q[ix], snapshot.raw_state)):
        return None
    joints = q[:, :7]
    drift = np.max(np.abs(joints[ix:] - joints[ix]), axis=0)
    # Include the sample immediately preceding each left edge. No interpolation
    # or averaging, and a transient that has since resolved still counts.
    left = np.maximum(0, np.searchsorted(times, times - INTERBLOCK_S, side='right') - 1)
    rolling = np.zeros(7)
    for right, start in enumerate(left):
        if right + 1 < len(left) and left[right+1] == start:
            continue  # the next interval contains this entire interval
        np.maximum(rolling, np.ptp(joints[start:right+1], axis=0), out=rolling)
    if details is not None:
        details.update(rolling_s=INTERBLOCK_S, rolling_spreads_deg=rolling.tolist(),
                       snapshot_sequence=int(snapshot.sequence), snapshot_drift_deg=drift.tolist(),
                       combined_spreads_deg=np.ptp(joints, axis=0).tolist())
    return rolling, drift, ix


def _snapshot_within_limit(joints, ix, drift, window_spread_deg, details):
    """Recover RM75 UDP joint_position integers only on a lossless round trip.

    https://develop.realman-robotics.com/robot/json/udpConfig/
    A 10 millidegree difference near 85 degrees can look like 0.010002
    after SDK conversion. Never round away a finer-resolution measurement.
    """
    if window_spread_deg == ATTENDED_SPREAD_DEG and np.max(np.abs(joints)) <= 360:
        ticks = np.rint(joints * 1000).astype(np.int64)
        if np.array_equal((ticks / 1000).astype(np.float32), joints):
            peak = np.abs(ticks[ix:] - ticks[ix]).max(axis=0)
            if details is not None:
                details.update(snapshot_drift_mdeg=peak.tolist(),
                               snapshot_limit_mdeg=MAX_SNAPSHOT_DRIFT_MDEG)
            return peak.max() <= MAX_SNAPSHOT_DRIFT_MDEG
    return drift.max() <= MAX_SNAPSHOT_DRIFT_DEG


def quiet_window(history, *, after_s, now, include_s=None, duration_s=WINDOW_S, details=None,
                 reference=None, window_spread_deg=MAX_SPREAD_DEG, record_angles_only=False):
    """Check the latest interval, optionally extending back through an earlier check."""
    if type(record_angles_only) is not bool or (record_angles_only and window_spread_deg != ATTENDED_SPREAD_DEG):
        raise ValueError('Unexpected angle recording mode')
    if window_spread_deg not in (MAX_SPREAD_DEG, ATTENDED_SPREAD_DEG):
        raise ValueError('Unsupported observation spread')
    if duration_s not in (WINDOW_S, INTERBLOCK_S):
        raise ValueError('Unsupported observation window')
    if not history or not np.isfinite([after_s, now]).all():
        return None
    end = history[-1].received_at_s
    if not 0 <= now - end <= MAX_GAP_S:
        return None
    cutoff = end - duration_s
    if include_s is not None:
        if not np.isfinite(include_s) or include_s > end:
            return None
        cutoff = min(cutoff, include_s)
    first = len(history) - 1
    while first > 0 and history[first].received_at_s > cutoff:
        first -= 1
    rows = history[first:]
    start = rows[0].received_at_s
    required = int(MIN_SAMPLES * duration_s / WINDOW_S)
    if not after_s < start <= cutoff or len(rows) < required:
        return None
    times = np.asarray([r.received_at_s for r in rows])
    gaps = np.diff(times)
    if details is not None:
        details.update(first_sequence=rows[0].sequence, last_sequence=rows[-1].sequence,
                       samples=len(rows), start_s=start, end_s=end)
    if (not np.all((gaps > 0) & (gaps <= MAX_GAP_S))
            or not np.all(np.diff([r.sequence for r in rows]) == 1)):
        return None
    q = np.asarray([r.raw_state for r in rows], dtype=np.float64)
    if q.shape != (len(rows), 56) or not np.isfinite(q).all():
        return None
    if reference is None:
        ranges = np.ptp(q[:, :7], axis=0)
        drift = np.zeros(7)
        snapshot_ok = True
    else:
        measurements = _motion_since_observation(rows, times, q, reference, details)
        if measurements is None:
            return None
        ranges, drift, ix = measurements
        snapshot_ok = _snapshot_within_limit(q[:, :7], ix, drift, window_spread_deg, details)
    # Keep the combined diagnostic field for older trace readers. The allowed
    # range of the settling window never changes the frozen-state drift limit.
    spreads = np.maximum(ranges, drift)
    spread = float(ranges.max())
    if details is not None:
        details.update(spreads_deg=spreads.tolist(), max_gap_s=float(gaps.max()),
                       max_joint_speed_reading=float(np.abs(q[:, 19:26]).max()),
                       gripper_position_range=float(np.ptp(q[:, 7])),
                       max_gripper_speed_reading=float(np.abs(q[:, 32]).max()))
    if record_angles_only:
        if details is not None:
            details.update(would_exceed_spread=bool(spread > window_spread_deg),
                           would_exceed_snapshot=not snapshot_ok)
    elif spread > window_spread_deg or not snapshot_ok:
        return None
    if (np.any(q[:, 19:26]) or
            np.ptp(q[:, 7]) != 0 or np.any(q[:, 32])):
        return None
    return dict(start_s=start, end_s=end, samples=len(rows),
                first_sequence=rows[0].sequence, last_sequence=rows[-1].sequence,
                max_gap_s=float(gaps.max()), max_spread_deg=spread)


def _read(controller, buffer, after_s, include_s=None, duration_s=WINDOW_S, details=None,
          reference=None, window_spread_deg=MAX_SPREAD_DEG, record_angles_only=False):
    controller.check_health()
    if not controller.between_chunks_ready or controller.gripper_inflight:
        return None
    return quiet_window(buffer.history(), after_s=after_s, now=clock.monotonic(),
                        include_s=include_s, duration_s=duration_s, details=details,
                        reference=reference, window_spread_deg=window_spread_deg,
                        record_angles_only=record_angles_only)


def wait_for_frames(controller, buffer, cameras, limits, emit, *, index, final=False,
                    interblock_window_s=WINDOW_S, window_spread_deg=MAX_SPREAD_DEG, record_angles_only=False):
    """Wait for stop ACK, idle gripper, a fresh quiet window and all newer views."""
    duration_s = interblock_window_s if index > 0 and not final else WINDOW_S
    entered = clock.monotonic()
    deadline = entered + TIMEOUT_S
    after = window = None
    while clock.monotonic() < deadline:
        controller.check_health()
        if not controller.between_chunks_ready or controller.gripper_inflight:
            after = window = None
        elif after is None:
            after = clock.monotonic()
        else:
            current = _read(controller, buffer, after, window['start_s'] if window else None,
                            duration_s, window_spread_deg=window_spread_deg,
                            record_angles_only=record_angles_only)
            if current is None:
                window = None
            elif window is None:
                window = current
            else:
                cutoff = window['end_s'] + (TAIL_S if final else 0)
                if current['end_s'] > cutoff:
                    frames = cameras.read_frames(timeout_s=max(0, deadline - clock.monotonic()))
                    stamps = {k: float(frames[k].captured_at_s) for k in IMAGE_KEYS}
                    earliest, latest = min(stamps.values()), max(stamps.values())
                    now = clock.monotonic()
                    if not np.isfinite(list(stamps.values())).all() or latest > now:
                        raise ExecutionFault('无效的相机时间戳')
                    if (now < deadline and earliest > cutoff
                            and now - earliest <= limits['max_frame_age_s']
                            and latest - earliest <= limits['max_image_skew_s']
                            and max(abs(t-current['end_s']) for t in stamps.values())
                                <= limits['max_state_image_skew_s']):
                        if _read(controller, buffer, after, window['start_s'], duration_s,
                                 window_spread_deg=window_spread_deg,
                                 record_angles_only=record_angles_only) is not None:
                            event = dict(event='feedback_window', index=index, final=final,
                                         required_duration_s=duration_s,
                                         window_spread_deg=window_spread_deg,
                                         record_angles_only=record_angles_only,
                                         entered_s=entered, ready_s=after, **window,
                                         frame_received_s=stamps, monotonic_s=clock.monotonic(),
                                         physical_stop_confirmed=False)
                            emit(event)
                            return frames, event
                        window = None
        time.sleep(0.01)
    raise ExecutionFault('4 秒内未取得连续稳定反馈和三路新画面，结束本轮')


def verify_window(controller, buffer, window, snapshot, *, emit=None, phase=None, anchored=False,
                  window_spread_deg=MAX_SPREAD_DEG, record_angles_only=False):
    """Check feedback validity and the selected observation policy."""
    if (type(record_angles_only) is not bool or (record_angles_only and not anchored)
            or window.get('record_angles_only', record_angles_only) is not record_angles_only):
        raise ValueError('Inconsistent angle recording mode')
    if ((not anchored and window_spread_deg != MAX_SPREAD_DEG) or
            window.get('window_spread_deg', window_spread_deg) != window_spread_deg):
        raise ValueError('Inconsistent observation spread or missing snapshot check')
    details = {'angle_check': 'rolling_and_snapshot' if anchored else 'combined'}
    if record_angles_only:
        details.update(angle_check='record_only', record_angles_only=True)
    if anchored:
        details['snapshot_limit_deg'] = MAX_SNAPSHOT_DRIFT_DEG
    current = _read(controller, buffer, window['ready_s'], window['start_s'],
                    window.get('required_duration_s', WINDOW_S), details,
                    reference=snapshot if anchored else None, window_spread_deg=window_spread_deg,
                    record_angles_only=record_angles_only)
    accepted = (current is not None and window['end_s'] < snapshot.received_at_s <= current['end_s']
                and window['last_sequence'] < snapshot.sequence <= current['last_sequence'])
    if emit is not None:
        emit(dict(event='feedback_check', index=window['index'], phase=phase, **details,
                  monotonic_s=clock.monotonic(), accepted=bool(accepted), limit_deg=window_spread_deg))
    if not accepted:
        raise ExecutionFault('取图或预测期间反馈有变化或不连续，取消发送')
