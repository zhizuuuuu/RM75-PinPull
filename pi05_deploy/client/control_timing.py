"""Bounded in-memory wall-clock diagnostics; no I/O in the control threads.

Intervals bracket Python operations and include scheduling/preemption and lock
waits. They are not measurements of pure native SDK execution or network time.
Completed records are immutable internally; snapshot copies ring references
under a short lock, then builds the JSON-compatible report outside that lock.
"""
from collections import deque
import threading

from shared import clock


class ControlTiming:
    def __init__(self, tick_capacity=512, call_capacity=256):
        if type(tick_capacity) is not int or tick_capacity < 1:
            raise ValueError("tick_capacity must be a positive integer")
        if type(call_capacity) is not int or call_capacity < 1:
            raise ValueError("call_capacity must be a positive integer")
        self._ticks = deque(maxlen=tick_capacity)
        self._calls = deque(maxlen=call_capacity)
        self._lock = threading.Lock()
        self._active_tick = None
        self._active_calls = {}
        self._tick_count = 0
        self._call_count = 0
        self._completed_ticks = 0
        self._completed_calls = 0
        self._diagnostic_errors = 0
        self._last_diagnostic_error = None

    def _failed(self, exc):
        # Diagnostics must not raise through a motion/stop path. These two
        # fields are best-effort counters if recording itself fails.
        self._diagnostic_errors += 1
        self._last_diagnostic_error = type(exc).__name__

    def begin_tick(self, deadline_s, wake_at_s):
        try:
            with self._lock:
                self._tick_count += 1
                self._active_tick = {
                    "tick_id": self._tick_count, "thread_id": threading.get_ident(),
                    "deadline_s": deadline_s, "wake_at_s": wake_at_s,
                    "phase": "wake", "command_attempted": False,
                    "command_returned": False, "model_step": None,
                }
        except Exception as exc:
            self._failed(exc)

    def mark_tick(self, phase=None, **fields):
        try:
            with self._lock:
                if self._active_tick is not None:
                    if phase is not None:
                        self._active_tick["phase"] = phase
                    self._active_tick.update(fields)
        except Exception as exc:
            self._failed(exc)

    def finish_tick(self, result="complete", error=None):
        try:
            ended = clock.monotonic()
            with self._lock:
                record = self._active_tick
                if record is None:
                    return
                record["ended_at_s"] = ended
                record["result"] = result
                if error is not None:
                    record["error"] = repr(error)
                    record["fault_phase"] = record["phase"]
                self._active_tick = None
                self._ticks.append(record)
                self._completed_ticks += 1
        except Exception as exc:
            self._failed(exc)

    def begin_call(self, operation, **fields):
        try:
            started = clock.monotonic()
            with self._lock:
                self._call_count += 1
                call_id = self._call_count
                self._active_calls[call_id] = {
                    "call_id": call_id, "operation": operation,
                    "thread_id": threading.get_ident(), "entered_at_s": started,
                    **fields,
                }
                return call_id
        except Exception as exc:
            self._failed(exc)
            return None

    def finish_call(self, call_id, *, error=None, **fields):
        if call_id is None:
            return
        try:
            returned = clock.monotonic()
            with self._lock:
                record = self._active_calls.pop(call_id, None)
                if record is None:
                    return
                record.update(returned_at_s=returned, succeeded=error is None, **fields)
                if error is not None:
                    record["error"] = repr(error)
                self._calls.append(record)
                self._completed_calls += 1
        except Exception as exc:
            self._failed(exc)

    @staticmethod
    def _tick_details(source):
        record = dict(source)
        pairs = {
            "wake_lateness_s": ("deadline_s", "wake_at_s"),
            "dispatch_lock_wait_s": ("dispatch_requested_at_s", "dispatch_acquired_at_s"),
            "feedback_read_s": ("feedback_started_at_s", "feedback_returned_at_s"),
            "condition_wait_s": ("condition_requested_at_s", "condition_acquired_at_s"),
            "condition_body_s": ("condition_acquired_at_s", "condition_body_finished_at_s"),
            "joint_call_wall_s": ("joint_call_entered_at_s", "joint_call_returned_at_s"),
            "post_command_condition_wait_s": ("post_command_condition_requested_at_s", "post_command_condition_acquired_at_s"),
            "log_callback_wall_s": ("log_callback_entered_at_s", "log_callback_returned_at_s"),
            "deadline_elapsed_s": ("deadline_s", "ended_at_s"),
        }
        record["durations"] = {name: record[end] - record[start]
                               for name, (start, end) in pairs.items()
                               if start in record and end in record}
        return record

    def snapshot(self):
        with self._lock:
            ticks = list(self._ticks)
            calls = list(self._calls)
            active_tick = dict(self._active_tick) if self._active_tick is not None else None
            active_calls = [dict(record) for record in self._active_calls.values()]
            counters = {
                "ticks_started": self._tick_count,
                "ticks_completed": self._completed_ticks,
                "ticks_evicted": max(0, self._completed_ticks - len(ticks)),
                "calls_started": self._call_count,
                "calls_completed": self._completed_calls,
                "calls_evicted": max(0, self._completed_calls - len(calls)),
                "diagnostic_errors": self._diagnostic_errors,
                "last_diagnostic_error": self._last_diagnostic_error,
            }
        return {
            "schema_version": 1,
            "scope": "Python-operation wall times, including lock waits and thread scheduling; not pure native SDK duration or physical motion timing",
            "clock": clock.info(), "captured_at_s": clock.monotonic(),
            "capacity": {"ticks": self._ticks.maxlen, "calls": self._calls.maxlen},
            "counters": counters,
            "ticks": [self._tick_details(record) for record in ticks],
            "calls": [dict(record, wall_duration_s=record["returned_at_s"] - record["entered_at_s"])
                      for record in calls],
            "active_tick": self._tick_details(active_tick) if active_tick is not None else None,
            "active_calls": active_calls,
        }
