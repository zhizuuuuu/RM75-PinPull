"""OpenPI-compatible transport; no LingBot reset or action delta conversion."""
from __future__ import annotations

import logging
import socket
import threading
import uuid
import numpy as np

from shared import clock
from shared.checkpoints import DEFAULT_STEP, selected_checkpoint

from shared.contract import IMAGE_KEYS, validate_actions, validate_metadata, validate_observation


def pack_array(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind in ('V', 'O', 'c'):
            raise ValueError(f'Unsupported numpy dtype: {value.dtype}')
        return {b'__ndarray__': True, b'data': value.tobytes(),
                b'dtype': value.dtype.str, b'shape': value.shape}
    if isinstance(value, np.generic):
        return {b'__npgeneric__': True, b'data': value.item(), b'dtype': value.dtype.str}
    raise TypeError(f'Unsupported message value: {type(value).__name__}')


def unpack_array(value):
    if b'__ndarray__' in value:
        dtype = np.dtype(value[b'dtype'])
        shape = tuple(value[b'shape'])
        if dtype.kind in ('V', 'O', 'c') or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError('Unsupported ndarray payload')
        return np.frombuffer(value[b'data'], dtype=dtype).reshape(shape).copy()
    if b'__npgeneric__' in value:
        dtype = np.dtype(value[b'dtype'])
        if dtype.kind in ('V', 'O', 'c'):
            raise ValueError('Unsupported numpy scalar')
        return dtype.type(value[b'data'])
    return value


def encode(value):
    import msgpack
    return msgpack.packb(value, default=pack_array, use_bin_type=True)


def decode(payload):
    import msgpack
    if isinstance(payload, str):
        raise RuntimeError(f'Inference server error: {payload}')
    value = msgpack.unpackb(payload, object_hook=unpack_array, raw=False)
    if not isinstance(value, dict):
        raise ValueError('Expected a response dictionary')
    return value


class PolicyClient:
    """One request at a time, with an upload + reply network deadline.

    Python threads aren't forcibly killed. A timed-out operation invalidates the
    stream and shuts down its TCP socket, then waits for bounded cleanup. The
    deadline isn't a hard real-time scheduling guarantee; robot control has its
    own independent observation-age watchdog.
    """
    def __init__(self, uri: str, *, timeout_s: float, cleanup_timeout_s: float = 2.0,
                 checkpoint_step: int = DEFAULT_STEP):
        if timeout_s <= 0 or not np.isfinite(timeout_s):
            raise ValueError('timeout_s must be finite and positive')
        if cleanup_timeout_s <= 0 or not np.isfinite(cleanup_timeout_s):
            raise ValueError('cleanup_timeout_s must be finite and positive')
        self.uri = uri
        self.checkpoint_step = selected_checkpoint(checkpoint_step).step
        self.timeout_s = float(timeout_s)
        self.cleanup_timeout_s = float(cleanup_timeout_s)
        self.metadata = None
        self._ws = None
        self._operation_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._io_thread = None
        self._close_thread = None
        self.close_report = None

    def connect(self):
        from websockets.sync.client import connect
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeError('Another policy operation is already running')
        try:
            with self._state_lock:
                if self._ws is not None:
                    raise RuntimeError('Policy connection already open')
                if any(thread is not None and thread.is_alive()
                       for thread in (self._io_thread, self._close_thread)):
                    raise RuntimeError('Previous policy connection still has unfinished cleanup workers')
            self._ws = connect(self.uri, compression=None, max_size=32 * 1024 * 1024,
                               open_timeout=self.timeout_s, close_timeout=self.cleanup_timeout_s, proxy=None)
            self.close_report = None
            try:
                self.metadata = decode(self._ws.recv(timeout=self.timeout_s))
                validate_metadata(self.metadata, self.checkpoint_step)
            except BaseException:
                self._close_connection(abort=True)
                raise
            return self.metadata
        finally:
            self._operation_lock.release()

    def infer(self, observation):
        if not self._operation_lock.acquire(blocking=False):
            raise RuntimeError('Another policy operation is already running')
        try:
            with self._state_lock:
                ws = self._ws
            if ws is None:
                raise RuntimeError('Connect and validate the selected checkpoint before inference')
            request = validate_observation(observation)
            request_id = uuid.uuid4().hex
            request['request_id'] = request_id
            started = clock.monotonic()
            deadline = started + self.timeout_s
            done = threading.Event()
            outcome = {}

            def exchange():
                try:
                    # send() has no timeout parameter. Running the whole exchange
                    # here lets the caller enforce a shared deadline and abort
                    # the TCP socket even if send() is blocked on backpressure.
                    payload = encode(request)
                    request_bytes = len(payload)
                    ws.send(payload)
                    remaining = deadline - clock.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('Policy upload exhausted the request deadline')
                    payload = ws.recv(timeout=remaining)
                    received = clock.monotonic()
                    if received > deadline:
                        raise TimeoutError('Policy response arrived after the request deadline')
                    response = decode(payload)
                    if response.get('request_id') != request_id:
                        raise RuntimeError('Response does not match the outstanding request')
                    response['actions'] = validate_actions(response['actions'])
                    response['client_timing'] = {'roundtrip_ms': (received - started) * 1000,
                                                'response_received_at_s': received,
                                                'request_bytes': request_bytes,
                                                'uploaded_image_shapes': {
                                                    key: list(request[key].shape) for key in IMAGE_KEYS}}
                    outcome['response'] = response
                except BaseException as exc:
                    outcome['error'] = exc
                finally:
                    done.set()

            worker = threading.Thread(target=exchange, name='pi05-policy-exchange', daemon=True)
            with self._state_lock:
                self._io_thread = worker
                worker.start()
            try:
                if not done.wait(max(0.0, deadline - clock.monotonic())) or clock.monotonic() > deadline:
                    raise TimeoutError(f'Policy send/receive exceeded the {self.timeout_s:g}s network deadline')
                if 'error' in outcome:
                    raise outcome['error']
                with self._state_lock:
                    if self._ws is not ws:
                        raise RuntimeError('Policy connection was closed during the request')
                return outcome['response']
            except BaseException:
                # No implicit retry, reconnect, or reuse of a possibly late reply.
                self._close_connection(abort=True)
                raise
        finally:
            self._operation_lock.release()

    def close(self):
        """Invalidate the stream and return a bounded-cleanup report.

        A false worker_finished flag means that a daemon worker is still exiting;
        it doesn't mean Python killed that thread. Reconnect is blocked until
        any such worker has finished. Repeated close calls don't restart waits.
        """
        return self._close_connection(abort=False)

    def _close_connection(self, *, abort):
        with self._state_lock:
            ws, self._ws = self._ws, None
            worker = self._io_thread
        if ws is None:
            return self.close_report
        started = clock.monotonic()
        deadline = started + self.cleanup_timeout_s
        cleanup_errors = []
        socket_shutdown = False

        def abort_socket():
            nonlocal socket_shutdown
            # Connection.socket is the public socket attribute in pinned
            # websockets 16.0. Don't take its internal send lock: that lock may
            # be held by the very send() we're trying to interrupt.
            transport = getattr(ws, 'socket', None)
            if transport is None:
                return
            try:
                transport.shutdown(socket.SHUT_RDWR)
                socket_shutdown = True
            except OSError:
                pass  # Already disconnected sockets need no shutdown.
            finally:
                try:
                    transport.close()
                except OSError as exc:
                    cleanup_errors.append(repr(exc))

        if abort or (worker is not None and worker.is_alive()):
            abort_socket()

        def finish_close():
            try:
                ws.close()
            except BaseException as exc:
                cleanup_errors.append(repr(exc))

        closer = threading.Thread(target=finish_close, name='pi05-policy-close', daemon=True)
        with self._state_lock:
            self._close_thread = closer
        closer.start()
        closer.join(max(0.0, deadline - clock.monotonic()))
        if closer.is_alive():
            abort_socket()
        if worker is not None and worker is not threading.current_thread():
            worker.join(max(0.0, deadline - clock.monotonic()))
        self.close_report = {
            'connection_invalidated': True, 'socket_shutdown': socket_shutdown,
            'io_worker_finished': worker is None or not worker.is_alive(),
            'close_worker_finished': not closer.is_alive(),
            'cleanup_seconds': clock.monotonic() - started, 'errors': list(cleanup_errors),
        }
        if not self.close_report['io_worker_finished'] or not self.close_report['close_worker_finished']:
            logging.warning('Policy connection invalidated; cleanup worker is still exiting: %s', self.close_report)
        return self.close_report
