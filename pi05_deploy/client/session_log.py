"""Bounded asynchronous control log; records losses rather than blocking control."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import threading
import uuid
import numpy as np

from shared import clock


def json_default(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, Path): return str(value)
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default,
                               allow_nan=False) + '\n', encoding='utf-8')


class SessionLog:
    def __init__(self, root, mode, config):
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.path = Path(root) / f'{stamp}_{mode}_{uuid.uuid4().hex[:6]}'
        self.path.mkdir(parents=True, exist_ok=False)
        self._queue = queue.Queue(maxsize=10000)
        self._closing = threading.Event()
        self.dropped = 0
        self.error = None
        write_json(self.path / 'config.json', config)
        write_json(self.path / 'clock_info.json', clock.info())
        self._thread = threading.Thread(target=self._writer, daemon=True, name='session-log')
        self._thread.start()

    def emit(self, event):
        try: self._queue.put_nowait(event)
        except queue.Full: self.dropped += 1

    def _writer(self):
        try:
            with (self.path / 'events.jsonl').open('w', encoding='utf-8') as stream:
                while not self._closing.is_set() or not self._queue.empty():
                    try: event = self._queue.get(timeout=0.1)
                    except queue.Empty: continue
                    stream.write(json.dumps(event, ensure_ascii=False, default=json_default, allow_nan=False) + '\n')
        except BaseException as exc:
            self.error = repr(exc)

    def close(self):
        self._closing.set()
        self._thread.join(timeout=5)
        write_json(self.path / 'logging_status.json', {'dropped_events': self.dropped,
                   'writer_error': self.error, 'writer_stopped': not self._thread.is_alive()})
