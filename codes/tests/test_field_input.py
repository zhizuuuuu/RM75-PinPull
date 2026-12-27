"""Offline fixtures only. Never open a camera, controller or network transport."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from pinexp.design import load_json
from pinexp.v3 import field_input as field, front, session
from tests.test_v3_rgbd import config
from tests.test_v3_visual import options


class Writer:
    accepted = True

    def start(self, profile):
        self.profile = profile

    def submit(self, rgb, native, aligned, stamp):
        return self.accepted

    def close(self):
        return "closed"


class FixtureClient:
    synthetic = True

    def __init__(self, now=1.):
        self.now = now
        self.actions = np.zeros((50, 13), np.float32)
        self.actions[:, 1] = np.arange(50, dtype=np.float32) / 20
        self.actions[:, 7] = 80
        self.calls = []

    def infer(self, request):
        self.calls.append(request)
        return dict(request_id="fixture-" + str(len(self.calls)), actions=self.actions.copy(),
                    client_timing=dict(response_received_at_s=self.now))


class FieldInputTests(TestCase):
    def setUp(self):
        path = str(field.DEPLOY)
        if path not in sys.path:
            sys.path.insert(0, path)
            self.addCleanup(sys.path.remove, path)
        self.fixture()

    def fixture(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.c = config()
        self.client = FixtureClient()
        self.writer = Writer()
        self.tap = field.WristTap(self.writer)
        self.tap.start(dict(self.c["visual"]["depth"], temporal_filter=False, hole_filling=False))
        self.field = field.FieldInput(self.c, episode_id="fixture", evidence_dir=self.folder/"inputs",
                                      client=self.client, clock=lambda: self.client.now)

    def capture(self, seq=1, *, change=None, left=None, feedback=None, **stamps):
        from client.cameras import CameraFrame
        from client.robot_io import RobotSnapshot
        t = self.client.now - .01
        frames = {field._image_key(k): CameraFrame(np.full((224,224,3), j, np.uint8),
                  left if k == "left" and left is not None else t, seq)
                  for j,k in enumerate(field.visual.VIEWS)}
        hand = frames[field._image_key("hand")]
        z = np.full((224,224), 0 if change == "occluded" else 340, np.uint16)
        z.setflags(write=False)
        stamp = dict(color=seq, depth=seq+10, color_ms=1000., depth_ms=1001.,
                     color_domain="device", depth_domain="device", host_received_s=t)
        stamp.update(stamps)
        self.tap.submit(hand.rgb, z, z, stamp)
        frames["depth"] = (z.copy() if change == "depth" else z, .001)
        state = np.zeros(56, np.float32)
        state[0], state[7] = 1., 80.
        if change == "state":
            state[8] = 1
        return frames, RobotSnapshot(state, t if feedback is None else feedback, seq+10)

    def build(self, *args, terminal=False, **kwargs):
        return self.field.build(*args, wrist=self.tap, terminal=terminal,
                                options=[] if terminal else options(self.c), deadline_s=6., **kwargs)

    def start(self):
        packet = self.build(*self.capture())
        return session.Session(self.folder/"session", self.c, episode_id="fixture", batch="f0",
                               split="train", deadline_s=6., source="test_only", initial=packet)

    def verify(self, i=0):
        return field.verify_input(self.field.last_evidence, self.folder/"session"/f"{i:04d}-input.npz",
                                  self.c, episode_id="fixture")

    def test_identical_sft_request_and_reference(self):
        from client.observation import build_observation
        frames, snap = self.capture()
        with patch("shared.clock.monotonic", return_value=self.client.now):
            expected, _ = build_observation(snap, frames, field.TASK)
        packet = self.build(frames, snap)
        self.assertEqual(set(expected), set(self.client.calls[0]))
        for k,v in expected.items():
            np.testing.assert_array_equal(self.client.calls[0][k], v)
        self.assertFalse(packet["reference"].flags.writeable)
        np.testing.assert_array_equal(packet["reference"], self.client.actions[:2])
        self.assertEqual(self.field.last_response_s, self.client.now)
        p = self.field.last_evidence
        proof = load_json(p)
        self.assertIs(proof["eligible_for_rl"], False)
        self.assertIs(proof["synthetic"], True)
        saved = session._read(p.with_suffix(".response.npz"), proof["response_ref"])
        np.testing.assert_array_equal(saved["actions"], self.client.actions)

    def test_terminal_does_not_infer_or_restart(self):
        s = self.start()
        self.assertEqual(self.verify(), s.current)
        self.client.now += .1
        last = self.build(*self.capture(2, change="occluded"), terminal=True)
        self.assertIsNone(self.field.last_response_s)
        self.assertEqual(len(self.client.calls), 1)
        result = session.observation(s.folder, 1, last, 6., terminal=True, config=self.c)
        front.state(self.c, result, terminal=True)
        self.assertEqual(self.verify(1), result)
        with self.assertRaises(ValueError):
            self.build(*self.capture(3))

    def test_no_future_or_stale_inputs(self):
        for key, value in [("left", 1.01), ("feedback", 1.03), ("feedback", .7),
                           ("left", .7), ("left", .889), ("change", "state")]:
            with self.subTest(key=key, value=value):
                self.fixture()
                with self.assertRaises(ValueError):
                    self.build(*self.capture(**{key:value}))
                self.assertFalse(self.client.calls)
        self.fixture()
        with self.assertRaises(ValueError):
            self.build(*self.capture(), not_before_s=.999)
        self.assertFalse(self.client.calls)

    def test_bad_wrist_pairs(self):
        for key, value in [("depth_domain", "unrelated"), ("depth_ms", 1040.),
                            ("change", "depth"), ("change", "occluded"), ("host_received_s", .991)]:
            with self.subTest(key=key):
                self.fixture()
                with self.assertRaises(ValueError):
                    self.build(*self.capture(**{key:value}))
                self.assertFalse(self.client.calls)

    def test_tap_tracks_original_sequence_across_drops(self):
        class Rig:
            def _open_wrist(self, cfg, recorder):
                return recorder
        class WithTap(field.WristTapMixin, Rig):
            pass
        rig = WithTap()
        self.assertIs(rig._open_wrist({}, self.writer), rig.wrist_tap)
        self.writer.accepted = False
        dropped, _ = self.capture()
        with self.assertRaises(ValueError):
            self.tap.match(dropped[field._image_key("hand")], *dropped["depth"])
        self.writer.accepted = True
        self.build(*self.capture(2))
        self.assertEqual(self.tap.close(), "closed")

    def test_no_reused_frameset(self):
        self.start()
        self.client.now += .1
        with self.assertRaises(ValueError):
            self.build(*self.capture(2, depth=11))
        self.assertEqual(len(self.client.calls), 1)

    def test_no_reused_response(self):
        self.start()
        self.client.now += .1
        self.client.calls.clear()
        with self.assertRaises(ValueError):
            self.build(*self.capture(2))

    def test_malformed_unused_horizon(self):
        self.client.actions[-1, 12] = 1
        with self.assertRaises(ValueError):
            self.build(*self.capture())
        self.assertIsNone(self.field.last_evidence)
        with self.assertRaises(ValueError):
            self.build(*self.capture(2))
        self.assertEqual(len(self.client.calls), 1)

    def test_invalid_response_clock(self):
        for decision, received in [(1., 1.1), (1., .8), (1.5, 1.4)]:
            with self.subTest(decision=decision, received=received):
                self.fixture()
                self.field.clock = iter([1., 1., decision]).__next__
                frames, snap = self.capture()
                self.client.now = received
                with self.assertRaises(ValueError):
                    self.build(frames, snap)
                self.assertIsNone(self.field.last_evidence)

    def test_isolated_fixture(self):
        for protocol, path, client in [(self.c, "bench/inputs", self.client), (self.c, "data", object()),
                                       (dict(self.c, synthetic=False), "other", self.client)]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                field.FieldInput(protocol, episode_id="fixture", evidence_dir=self.folder/path,
                                 client=client)

    def test_invalid_live_identity_rejected_before_capture(self):
        from client.policy_client import PolicyClient
        from shared.contract import MODEL_SHA256
        live = dict(self.c, synthetic=False)
        live["versions"]["base"] = MODEL_SHA256
        # No transport startup. This object has no authenticated model metadata.
        client = PolicyClient("unused", timeout_s=1.)
        with self.assertRaises(ValueError):
            field.FieldInput(live, episode_id="unknown", evidence_dir=self.folder/"live", client=client)
        self.assertFalse((self.folder/"live").exists())

    def test_changed_profile_or_filtered_depth_rejected(self):
        p = dict(self.c["visual"]["depth"], temporal_filter=True, hole_filling=False)
        self.tap = field.WristTap(self.writer)
        with self.assertRaises(ValueError):
            self.tap.start(p)
        self.tap.start(dict(p, temporal_filter=False, serial="other"))
        with self.assertRaises(ValueError):
            self.build(*self.capture())
        self.assertFalse(self.client.calls)

    def test_changed_input_rejected(self):
        s = self.start()
        self.verify()
        path = s.folder/"0000-input.npz"
        with np.load(path, allow_pickle=False) as store:
            changed = dict(store)
        changed["reference"][0,0] += 1
        np.savez(path, **changed)
        with self.assertRaises(ValueError):
            self.verify()

    def test_changed_sidecar_rejected(self):
        self.start()
        self.verify()
        path = self.field.last_evidence.with_suffix(".request.npz")
        with path.open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            self.verify()
