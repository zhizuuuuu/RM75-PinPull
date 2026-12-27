"""Own the gripper SDK in a spawned process, separate from the arm DLL locks.

Only one synchronous request may be outstanding. No retry or command backlog
is used. Importing this module creates neither a process nor a robot connection.
"""
from __future__ import annotations

import math
import multiprocessing
import os
import signal
import threading
import time
from typing import Any


class GripperProcessError(RuntimeError):
    pass


def _make_robot(config):
    # Import and initialize the native library only inside the spawned child.
    from client.robot_io import RM75Robot
    return RM75Robot(config, motion_enabled=True, enable_realtime_push=False,
                     sdk_thread_mode='dual')


def _worker(connection, stopping, config, robot_factory):
    """Single owner of the native handle; never close it during an SDK call."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    robot = None
    error = None
    cleanup_error = None
    try:
        robot = robot_factory(config)
        robot.connect()
        if not stopping.is_set():
            connection.send({'kind': 'ready', 'pid': os.getpid()})
        while not stopping.is_set():
            if not connection.poll(.05):
                continue
            request = connection.recv()
            if stopping.is_set():
                break
            if request.get('kind') != 'command':
                raise GripperProcessError('Unexpected gripper IPC request')
            # Once dispatched, this call may finish even if stopping is set.
            # The event is checked again before accepting another command.
            sent = robot.command_gripper(request['position'])
            if not stopping.is_set():
                connection.send({'kind': 'result', 'id': request['id'], 'sent': sent})
    except EOFError:
        pass  # Parent closed the pipe: finish cleanup, never accept new work.
    except BaseException as exc:
        error = repr(exc)
    finally:
        if robot is not None:
            try:
                robot.close()
            except BaseException as exc:
                cleanup_error = repr(exc)
        try:
            connection.send({'kind': 'closed', 'error': error,
                             'cleanup_error': cleanup_error, 'pid': os.getpid()})
        except (OSError, EOFError):
            pass
        connection.close()


class GripperProcess:
    """Small RPC adapter consumed by ExecutionController's gripper thread.

    Timeout latches a fault and requests shutdown, never retries a possibly
    executed target. Normal close joins the child. A stuck native call is
    reported as incomplete, not forcefully killed or closed from another thread.
    """
    def __init__(self, config: dict, *, timeout_s: float = 5.,
                 startup_timeout_s: float = 15., robot_factory=None):
        for value in (timeout_s, startup_timeout_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError('Gripper process timeouts must be finite and positive')
        self.config = dict(config)
        self.timeout_s = float(timeout_s)
        self.startup_timeout_s = float(startup_timeout_s)
        self._factory = robot_factory or _make_robot
        self._context = multiprocessing.get_context('spawn')
        self._stopping = self._context.Event()
        self._lock = threading.Lock()
        self._process = None
        self._connection = None
        self._next_id = 0
        self._ready = False
        self._closed = False
        self._failure = None
        self._child_close = None

    def _receive(self, deadline: float):
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                raise GripperProcessError('Gripper process response timed out; target will not be retried')
            if self._connection.poll(min(.05, remaining)):
                try:
                    response = self._connection.recv()
                except (EOFError, OSError) as exc:
                    raise GripperProcessError('Gripper process pipe closed unexpectedly') from exc
                if response.get('kind') == 'closed':
                    self._child_close = response
                    raise GripperProcessError(f'Gripper worker stopped: {response}')
                return response
            if not self._process.is_alive():
                raise GripperProcessError(f'Gripper worker exited: code={self._process.exitcode}')

    def connect(self) -> None:
        with self._lock:
            if self._process is not None or self._closed:
                raise GripperProcessError('Gripper process cannot be connected twice')
            parent, child = self._context.Pipe(duplex=True)
            self._connection = parent
            self._process = self._context.Process(
                target=_worker, args=(child, self._stopping, self.config, self._factory),
                name='pi05-gripper-sdk', daemon=False)
            try:
                self._process.start()
                child.close()
                reply = self._receive(time.perf_counter() + self.startup_timeout_s)
                if reply.get('kind') != 'ready' or reply.get('pid') != self._process.pid:
                    raise GripperProcessError(f'Invalid gripper startup response: {reply}')
                self._ready = True
            except BaseException as exc:
                self._failure = repr(exc)
                self._stopping.set()
                child.close()
                raise

    def command_gripper(self, position: float) -> int:
        if not math.isfinite(position):
            raise ValueError('Gripper target must be finite')
        with self._lock:
            if not self._ready or self._stopping.is_set() or self._closed or self._failure:
                raise GripperProcessError('Gripper process is not accepting commands')
            self._next_id += 1
            request_id = self._next_id
            try:
                self._connection.send({'kind': 'command', 'id': request_id, 'position': float(position)})
                reply = self._receive(time.perf_counter() + self.timeout_s)
                if (reply.get('kind') != 'result' or reply.get('id') != request_id
                        or type(reply.get('sent')) is not int or not 1 <= reply['sent'] <= 1000):
                    raise GripperProcessError(f'Invalid gripper response: {reply}')
                return reply['sent']
            except BaseException as exc:
                self._failure = repr(exc)
                self._stopping.set()
                raise

    def status(self) -> dict[str, Any]:
        process = self._process
        return {'parent_pid': os.getpid(), 'pid': process.pid if process else None,
                'start_method': 'spawn', 'sdk_thread_mode': 'dual', 'realtime_push': False,
                'ready': self._ready, 'stopping': self._stopping.is_set(),
                'alive': process.is_alive() if process and process.pid else False,
                'exitcode': process.exitcode if process and process.pid else None,
                'closed': self._closed, 'failure': self._failure,
                'cleanup_complete': bool(self._closed and self._child_close
                                         and not self._child_close.get('error')
                                         and not self._child_close.get('cleanup_error')
                                         and process and process.exitcode == 0),
                'child_close': self._child_close, 'requests_dispatched': self._next_id}

    def close(self) -> None:
        self._stopping.set()
        deadline = time.perf_counter() + self.timeout_s
        if not self._lock.acquire(timeout=self.timeout_s):
            raise GripperProcessError('Gripper request still active; shutdown incomplete')
        try:
            if self._closed:
                return
            process = self._process
            if process is not None and process.pid is not None:
                process.join(max(0., deadline - time.perf_counter()))
                if process.is_alive():
                    raise GripperProcessError(
                        'Gripper SDK still active; shutdown incomplete, native handle not forcefully closed')
            connection = self._connection
            if connection is not None:
                try:
                    while connection.poll():
                        reply = connection.recv()
                        if reply.get('kind') == 'closed':
                            self._child_close = reply
                except (EOFError, OSError):
                    pass
                connection.close()
            self._ready = False
            self._closed = True
            if process is not None and process.pid is not None and self._child_close is None:
                raise GripperProcessError(
                    f'Gripper worker exited without cleanup acknowledgement: code={process.exitcode}')
            if self._child_close and self._child_close.get('cleanup_error'):
                raise GripperProcessError(f'Gripper cleanup failed: {self._child_close["cleanup_error"]}')
            if self._child_close and self._child_close.get('error'):
                raise GripperProcessError(f'Gripper worker failed: {self._child_close["error"]}')
            if process is not None and process.exitcode not in (None, 0):
                raise GripperProcessError(f'Gripper worker exited abnormally: code={process.exitcode}')
        finally:
            self._lock.release()
