"""Per-callback guard for the manual step worker. No device calls.

Telemetry._receive enqueues each decoded row (including rejected packets)
while holding Telemetry._lock. Observe that single handoff before publication.
This preserves the original arrival clock and decode, takes no second lock and
does not rely on polling latest() fast enough to see a transient stop.
"""
from __future__ import annotations

import queue
import time

import telemetry


MAX_GAP_S = .1


class _ObservedQueue(queue.SimpleQueue):
    def __init__(self, observe):
        super().__init__()
        self.observe = observe

    def put(self, item, block=True, timeout=None):
        if item is not None:  # None is the original writer shutdown marker.
            self.observe(item)
        super().put(item, block, timeout)


class GuardedTelemetry(telemetry.Telemetry):
    def __init__(self, config, folder):
        super().__init__(config, folder)
        self._trips = self._observed_seq = 0
        self._observed_s = self._last_reason = None
        self._gap = self._failed_writer = self._tracking_failed = False
        self._reset_idle()
        # Before connect there are no pending packets, writer or SDK callbacks.
        self._queue = _ObservedQueue(self._observe)

    def _reset_idle(self):
        self._idle_seq = self._idle_since = self._idle_pose = None

    def _trip(self, reason):
        self._trips += 1
        self._last_reason = reason
        self._reset_idle()

    def _check_gap(self, now):
        if self._observed_s is not None and now > self._observed_s + MAX_GAP_S and not self._gap:
            self._gap = True
            self._trip('feedback_gap')

    def _observe(self, row):
        # Called under the receiver lock. No I/O and no calls to latest/summary.
        try:
            seq, stamp = row['seq'], row['time_s']
            self._check_gap(stamp)
            broken = (seq != self._observed_seq + 1 or
                      self._observed_s is not None and stamp <= self._observed_s)
            self._observed_seq, self._observed_s, self._gap = seq, stamp, False
            if broken or 'error' in row:
                self._trip('invalid_feedback')
                return
            mode, grip, x = row['arm_mode'], row['dof_state'], row['state']
            if mode not in (0,1,14):
                self._trip('arm_mode_'+str(mode))
            elif grip == 3:
                self._trip('gripper_force_stop')
            elif mode or grip != 2 or any(x[19:26]) or x[32]:
                self._reset_idle()
            elif (self._idle_pose is None or abs(x[7]-self._idle_pose[7]) > 1 or
                  any(abs(a-b) > .1 for a,b in zip(x[:7],self._idle_pose[:7]))):
                # A pose jump with zero reported speeds starts a fresh interval.
                self._idle_since, self._idle_seq, self._idle_pose = stamp, seq, x[:8]
        except Exception:
            # Guard failure must not suppress the original raw evidence.
            self._tracking_failed = True
            self._trip('tracking_error')

    def motion_guard(self):
        """Atomic diagnostic snapshot. No approval, resets or control writes.

        Compare trips with the value at unlock. A recovered packet may start
        another idle interval but can never remove a previous trip.
        """
        with self._lock:
            if self._seq != self._observed_seq and not self._tracking_failed:
                self._tracking_failed = True
                self._trip('missing_callback_observation')
            if self._io_error and not self._failed_writer:
                self._failed_writer = True
                self._trip('feedback_write_error')
            if self._active:
                self._check_gap(time.perf_counter())
            if not self._active or self._failed_writer or self._tracking_failed:
                self._reset_idle()
            return dict(trips=self._trips, idle_since_s=self._idle_since, idle_seq=self._idle_seq,
                        seq=self._observed_seq, time_s=self._observed_s, last_reason=self._last_reason,
                        writer_failed=self._failed_writer, tracking_failed=self._tracking_failed)
