"""Real loopback WebSocket tests with a fake policy; no GPU or hardware imports."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_OPENPI = ROOT.parent / "rm75_pi05_final_135000_20261215/files/code/openpi"
sys.path.insert(0, str(ROOT))
from shared import clock
sys.path.insert(0, str(ARCHIVED_OPENPI / "src"))
sys.path.insert(0, str(ARCHIVED_OPENPI / "packages/openpi-client/src"))

from client.policy_client import PolicyClient, encode, decode
from cloud.serve_pi05 import ContractPolicy, MODEL_SHA256, make_metadata, serve
from shared.contract import IMAGE_KEYS, TASK_PROMPTS


def observation():
    state = np.zeros(56, np.float32)
    state[:8] = [10, 20, 30, 40, 50, 60, 70, 80]
    return {"observation.state": state, "prompt": TASK_PROMPTS["pull_out_lu"],
            **{key: np.full((224, 224, 3), 17, np.uint8) for key in IMAGE_KEYS}}


class FakePolicy:
    def __init__(self, mode):
        self.mode = mode

    def infer(self, value):
        if self.mode == "verify_raw":
            from tests.test_raw_upload import raw_observation
            expected = raw_observation()
            for key in IMAGE_KEYS:
                np.testing.assert_array_equal(value[key], expected[key])
        if self.mode == "slow":
            time.sleep(0.4)
        if self.mode == "bad_output":
            return {"actions": np.zeros((50, 32), np.float32)}
        actions = np.zeros((50, 13), np.float32)
        actions[:, :8] = value["observation.state"][:8]
        actions[:, :7] += 0.25
        return {"actions": actions}


def serve_fake(mode, port, ready):
    metadata = make_metadata({"checkpoint_model_sha256": MODEL_SHA256})
    asyncio.run(serve(ContractPolicy(FakePolicy(mode)), metadata, "127.0.0.1", port,
                      Path(ready), {"instance_id": "network-test", "pid": os.getpid()}))


class LoopbackServer:
    def __init__(self, mode="normal"):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.temporary = tempfile.TemporaryDirectory(prefix="pi05-ws-test-")
        self.directory = Path(self.temporary.name)
        self.ready = self.directory / "ready.json"
        self.log = self.directory / "server.log"
        self.uri = f"ws://127.0.0.1:{self.port}"
        self.log_stream = self.log.open("wb")
        self.process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--fake-server", mode, str(self.port), str(self.ready)],
            stdin=subprocess.DEVNULL, stdout=self.log_stream, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = clock.monotonic() + 8
        while clock.monotonic() < deadline:
            if self.process.poll() is not None:
                failure = self.log.read_text(encoding="utf-8")
                self.close()
                raise RuntimeError("Fake WebSocket server exited: " + failure)
            if self.ready.is_file():
                try:
                    if json.loads(self.ready.read_text())["status"] == "ready":
                        return
                except (ValueError, KeyError):
                    pass
            time.sleep(0.02)
        failure = self.log.read_text(encoding="utf-8")
        self.close()
        raise TimeoutError("Fake server was not ready: " + failure)

    def close(self):
        if self.process.poll() is None:
            self.process.send_signal(signal.SIGTERM)
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                # This is our isolated fake process only. Do not leave a hung
                # test subprocess behind if an assertion or server fails.
                self.process.kill()
                self.process.wait(timeout=3)
        self.log_stream.close()
        self.temporary.cleanup()


class BlockingTransport:
    def __init__(self, release):
        self.release = release
        self.shutdown_called = False

    def shutdown(self, how):
        self.shutdown_called = True
        self.release.set()

    def close(self):
        pass


class BlockingUploadWebSocket:
    def __init__(self):
        self.released = threading.Event()
        self.entered = threading.Event()
        self.send_lock = threading.Lock()
        self.socket = BlockingTransport(self.released)
        self.first = True
        self.closed = False

    def recv(self, timeout=None):
        if self.first:
            self.first = False
            return encode(make_metadata({'checkpoint_model_sha256': MODEL_SHA256}))
        raise AssertionError('A timed-out upload must not wait for a response')

    def send(self, payload):
        with self.send_lock:
            self.entered.set()
            self.released.wait()
            raise OSError('socket was shut down')

    def close(self):
        with self.send_lock:
            self.closed = True


class NetworkDeadlineTests(unittest.TestCase):
    def test_close_interrupts_an_outstanding_upload(self):
        ws = BlockingUploadWebSocket()
        client = PolicyClient('ws://127.0.0.1:8000', timeout_s=5, cleanup_timeout_s=0.2)
        failures = []

        def request():
            try:
                client.infer(observation())
            except BaseException as exc:
                failures.append(exc)

        with patch('websockets.sync.client.connect', return_value=ws):
            client.connect()
        caller = threading.Thread(target=request, daemon=True)
        try:
            caller.start()
            self.assertTrue(ws.entered.wait(timeout=1))
            report = client.close()
            caller.join(timeout=1)
            self.assertFalse(caller.is_alive())
            self.assertTrue(failures)
            self.assertTrue(report['io_worker_finished'])
            self.assertTrue(report['close_worker_finished'])
        finally:
            ws.released.set()
            caller.join(timeout=1)
            client.close()

    def test_blocked_upload_is_interrupted_without_waiting_for_send_lock(self):
        ws = BlockingUploadWebSocket()
        client = PolicyClient('ws://127.0.0.1:8000', timeout_s=0.05, cleanup_timeout_s=0.2)
        try:
            with patch('websockets.sync.client.connect', return_value=ws):
                client.connect()
                started = clock.monotonic()
                with self.assertRaises(TimeoutError):
                    client.infer(observation())
                elapsed = clock.monotonic() - started
            self.assertLess(elapsed, 0.5)
            self.assertTrue(ws.socket.shutdown_called)
            self.assertTrue(ws.closed)
            self.assertIsNone(client._ws)
            self.assertTrue(client.close_report['io_worker_finished'])
            self.assertTrue(client.close_report['close_worker_finished'])
            with self.assertRaisesRegex(RuntimeError, 'Connect'):
                client.infer(observation())
        finally:
            ws.released.set()
            client.close()

    def test_upload_and_reply_share_one_deadline(self):
        class SlowExchange:
            first = True
            request = None
            reply_timeout = None

            def send(self, payload):
                self.request = decode(payload)
                time.sleep(0.08)

            def recv(self, timeout=None):
                if self.first:
                    self.first = False
                    return encode(make_metadata({'checkpoint_model_sha256': MODEL_SHA256}))
                self.reply_timeout = timeout
                if timeout < 0.08:
                    time.sleep(timeout)
                    raise TimeoutError('response unavailable before remaining deadline')
                time.sleep(0.08)
                return encode({'actions': np.zeros((50, 13), np.float32), 'request_id': self.request['request_id']})

            def close(self):
                pass

        ws = SlowExchange()
        client = PolicyClient('ws://127.0.0.1:8000', timeout_s=0.12, cleanup_timeout_s=0.1)
        with patch('websockets.sync.client.connect', return_value=ws):
            client.connect()
            started = clock.monotonic()
            with self.assertRaises(TimeoutError):
                client.infer(observation())
            self.assertLess(clock.monotonic() - started, 0.4)
            self.assertLess(ws.reply_timeout, 0.06)
            self.assertIsNone(client._ws)

    def test_blocked_close_is_reported_and_reconnect_waits_for_cleanup(self):
        released = threading.Event()

        class SlowClose:
            def recv(self, timeout=None):
                return encode(make_metadata({'checkpoint_model_sha256': MODEL_SHA256}))

            def close(self):
                released.wait()

        client = PolicyClient('ws://127.0.0.1:8000', timeout_s=1, cleanup_timeout_s=0.03)
        try:
            with patch('websockets.sync.client.connect', return_value=SlowClose()):
                client.connect()
                started = clock.monotonic()
                with self.assertLogs(level='WARNING'):
                    report = client.close()
                self.assertLess(clock.monotonic() - started, 0.3)
                self.assertFalse(report['close_worker_finished'])
                self.assertTrue(report['connection_invalidated'])
                with self.assertRaisesRegex(RuntimeError, 'unfinished cleanup'):
                    client.connect()
        finally:
            released.set()
            if client._close_thread is not None:
                client._close_thread.join(timeout=1)


@unittest.skipUnless(sys.platform == "linux" and os.environ.get("PI05_RUN_SOCKET_TESTS") == "1",
                     "Set PI05_RUN_SOCKET_TESTS=1 on Linux to allow local TCP sockets")
class WebSocketIntegrationTests(unittest.TestCase):
    def test_full_resolution_three_camera_payload_reaches_policy_unchanged(self):
        from tests.test_raw_upload import raw_observation
        server = LoopbackServer("verify_raw")
        client = PolicyClient(server.uri, timeout_s=5)
        try:
            client.connect()
            reply = client.infer(raw_observation())
            self.assertEqual(reply['actions'].shape, (50, 13))
            np.testing.assert_array_equal(reply['actions'][0, :7],
                                          [10.25, 20.25, 30.25, 40.25, 50.25, 60.25, 70.25])
        finally:
            client.close()
            server.close()

    def test_metadata_numpy_request_id_and_absolute_actions(self):
        server = LoopbackServer()
        client = PolicyClient(server.uri, timeout_s=2)
        try:
            metadata = client.connect()
            self.assertTrue(metadata["single_active_client"])
            self.assertEqual(metadata["checkpoint_model_sha256"], MODEL_SHA256)
            reply = client.infer(observation())
            self.assertIsInstance(reply["request_id"], str)
            self.assertEqual(reply["actions"].dtype, np.float32)
            self.assertEqual(reply["actions"].shape, (50, 13))
            np.testing.assert_array_equal(reply["actions"][0, :7], [10.25, 20.25, 30.25, 40.25, 50.25, 60.25, 70.25])
            self.assertGreater(reply["client_timing"]["roundtrip_ms"], 0)
            self.assertIn("server_timing", reply)
        finally:
            client.close()
            server.close()

    def test_second_client_is_rejected_without_affecting_first(self):
        from websockets.exceptions import ConnectionClosed
        server = LoopbackServer()
        first = PolicyClient(server.uri, timeout_s=2)
        second = PolicyClient(server.uri, timeout_s=2)
        try:
            first.connect()
            with self.assertRaises(ConnectionClosed) as caught:
                second.connect()
            self.assertEqual(caught.exception.rcvd.code, 1013)
            self.assertIsNone(second._ws)
            self.assertEqual(first.infer(observation())["actions"].shape, (50, 13))
        finally:
            first.close()
            second.close()
            server.close()

    def test_server_validation_error_closes_client_stream(self):
        server = LoopbackServer("bad_output")
        client = PolicyClient(server.uri, timeout_s=2)
        try:
            client.connect()
            with self.assertRaisesRegex(RuntimeError, "50 x 13"):
                client.infer(observation())
            self.assertIsNone(client._ws)
            with self.assertRaisesRegex(RuntimeError, "Connect"):
                client.infer(observation())
        finally:
            client.close()
            server.close()

    def test_timeout_drops_late_reply_and_invalidates_connection(self):
        server = LoopbackServer("slow")
        client = PolicyClient(server.uri, timeout_s=0.1)
        try:
            client.connect()
            with self.assertRaises(TimeoutError):
                client.infer(observation())
            self.assertIsNone(client._ws)
            with self.assertRaisesRegex(RuntimeError, "Connect"):
                client.infer(observation())
        finally:
            client.close()
            server.close()

    def test_sigterm_closes_active_connection_and_server_exits(self):
        from websockets.exceptions import ConnectionClosed
        server = LoopbackServer()
        client = PolicyClient(server.uri, timeout_s=2)
        try:
            client.connect()
            server.process.send_signal(signal.SIGTERM)
            with self.assertRaises(ConnectionClosed):
                client._ws.recv(timeout=2)
            self.assertEqual(server.process.wait(timeout=3), 0)
        finally:
            client.close()
            server.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--fake-server":
        serve_fake(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    else:
        unittest.main()
