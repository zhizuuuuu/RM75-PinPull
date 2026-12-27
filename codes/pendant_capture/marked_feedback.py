"""Full-time callback guard, one forward-only, host-time recording window.

Create the directory before publishing start. Publish end at the stop marker,
never retrospectively. Unmarked callbacks never enter the writer queue.
"""
from __future__ import annotations

from contextlib import ExitStack
import queue

import guarded
import telemetry


class _MarkedQueue(queue.SimpleQueue):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def put(self, item, block=True, timeout=None):
        if item is not None:
            # Telemetry._receive holds the receiver lock here. All callbacks,
            # even before start and after stop, pass through the original guard.
            stream = self.stream
            stream._observe(item)
            if not stream._included(item):
                return
            if 'error' in item:
                stream._marked_invalid += 1
            else:
                stream._marked_valid += 1
        super().put(item, block, timeout)


class _Archive:
    """Narrow adapter for the four output paths used by Telemetry.

    The SDK connection and restoration code run unchanged. Only the writer
    thread opens the feedback files. The parent owns directory creation.
    """
    def __init__(self, path, stream):
        self.path, self.stream = path, stream
        self.before = None
        self.files = {}
        self.stack = ExitStack()

    def mkdir(self, *, exist_ok, parents):
        pass

    def __truediv__(self, name):
        if name not in ('push_before.json', 'push_after.json', 'feedback.jsonl', 'feedback_errors.jsonl'):
            raise ValueError('unexpected telemetry destination')
        return _Target(self, name)

    def prepare(self):
        if self.files or not self.stream.gate.start.value:
            return
        with (self.path/'push_before.json').open('x', encoding='utf-8') as f:
            f.write(self.before)
        for name in ('feedback.jsonl', 'feedback_errors.jsonl'):
            self.files[name] = self.stack.enter_context(
                (self.path/name).open('x', encoding='utf-8', buffering=1))


class _Target:
    def __init__(self, archive, name):
        self.archive, self.name = archive, name

    def write_text(self, text, *, encoding):
        if self.name == 'push_before.json':
            self.archive.before = text
        elif self.name == 'push_after.json' and self.archive.stream.gate.start.value:
            with (self.archive.path/self.name).open('x', encoding=encoding) as f:
                f.write(text)

    def open(self, mode, *, encoding, buffering):
        if not self.name.endswith('.jsonl') or mode != 'x':
            raise ValueError('unexpected telemetry stream')
        return self

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.name == 'feedback.jsonl':
            self.archive.stack.close()

    def write(self, text):
        self.archive.prepare()
        written = self.archive.files[self.name].write(text)
        if self.name == 'feedback_errors.jsonl':
            stream = self.archive.stream
            with stream._lock:
                stream._written_invalid += 1
        return written


class MarkedFeedback(guarded.GuardedTelemetry):
    """Use valid_count/invalid_count for live health, marked_* for the archive."""
    def __init__(self, config, folder, gate):
        super().__init__(config, folder)
        self.gate = gate
        self._marked_valid = self._marked_invalid = self._written_invalid = 0
        self._queue = _MarkedQueue(self)
        self.folder = _Archive(self.folder, self)

    def _included(self, item):
        start, end = self.gate.start.value, self.gate.end.value
        return 0 < start <= item['time_s'] and (end == 0 or item['time_s'] <= end)

    def clear_4105(self, token, deadline):
        raise RuntimeError("示教器采集端不清除设备报警")

    def summary(self):
        result = super().summary()
        with self._lock:
            result.update(marked_valid_count=self._marked_valid,
                          marked_invalid_count=self._marked_invalid,
                          written_invalid_count=self._written_invalid)
        return result

    def close(self):
        # Only a marked session without callbacks needs the empty streams.
        # Finish SDK ownership checks and restoration even on disk errors.
        with self._life:
            if self._closed:
                return
            super().close()
            if self.gate.start.value and not self._io_error and self._writer is not None:
                with self.folder.stack:
                    self.folder.prepare()
