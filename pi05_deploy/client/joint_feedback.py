"""Feedback pacing and end-of-block confirmation for the 100 Hz free-space probe."""
from __future__ import annotations

import numpy as np

from client.execution import ExecutionFault


class JointRest:
    """Debounce reports, never polling iterations. Only use packets after a known event."""

    WINDOW_S = .1
    MAX_GAP_S = .05

    def __init__(self, after_s, *, target=None, tolerance=None, require_idle=False):
        self.after_s = after_s
        self.target = target
        self.tolerance = tolerance
        self.require_idle = require_idle
        self.start = self.last = None
        self.samples = 0
        self.error = None

    def update(self, sample, history=()):
        # Real input includes all intervening packets retained by the callback.
        # A read taken after 'sample' must not confirm this tick retroactively.
        for row in history:
            if row.sequence < sample.sequence:
                self._consume(row)
        self._consume(sample)
        return (self.start is not None and self.last.sequence == sample.sequence
                and self.samples >= 3 and self.last.received_at_s - self.start >= self.WINDOW_S)

    def _consume(self, row):
        t = row.received_at_s
        if t <= self.after_s:
            return
        if self.last is not None:
            if row.sequence <= self.last.sequence:
                return
            gap = t - self.last.received_at_s
            if gap <= 0:
                raise ExecutionFault('Out-of-order joint feedback')
            if gap > self.MAX_GAP_S or row.sequence != self.last.sequence + 1:
                self.start, self.samples = None, 0
        self.last = row
        x = row.raw_state
        self.error = None if self.target is None else float(np.max(np.abs(x[:7] - self.target)))
        if (np.any(x[19:26]) or (self.require_idle and getattr(row, 'arm_mode', None) != 0)
                or (self.error is not None and self.error > self.tolerance)):
            self.start, self.samples = None, 0
            return
        if self.start is None:
            self.start = t
        self.samples += 1

    def report(self):
        return dict(after_s=self.after_s, since_s=self.start, samples=self.samples,
                    feedback_s=self.last.received_at_s, sequence=int(self.last.sequence),
                    max_error_deg=self.error, tolerance_deg=self.tolerance)


def tracking_step(last, desired, measured, cfg):
    """Keep every joint on its segment. Shrink increments before exhausting tracking room.

    The commanded lead can grow when the arm falls behind. At most one
    nominal tick is advanced, with one tick of tracking room reserved.
    No correction reverses the path or jumps over a waypoint.
    """
    delta = desired - last
    moving = delta != 0
    if not moving.any():
        return desired
    tick = min(cfg.max_joint_step_deg, cfg.max_joint_speed_deg_s / cfg.command_hz)
    budget = cfg.max_tracking_error_deg
    lead = np.sign(delta[moving]) * (last - measured)[moving]
    # At zero lead allow a full tick. Only axes moving away from the
    # measurement can slow the line. Preserve exact nodes at the end.
    reserve = min(tick, budget / 2)
    room = budget - reserve
    allowed = np.minimum(tick, np.maximum(0., room - lead) * min(1., 2 * tick / room))
    fraction = min(1., float(np.min(allowed / np.abs(delta[moving]))))
    if fraction >= 1.-1e-10:
        return desired
    if fraction <= 0.:
        return last
    return last + fraction * delta
