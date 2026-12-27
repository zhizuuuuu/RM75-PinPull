"""Unconnected object assembly and synthetic previews only."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from pinexp.design import load_json
from pinexp.v3 import field_preview as preview
from tests.test_field_input import FixtureClient, Writer
from tests.test_v3_rgbd import config

ALTERNATIVES = [[.1] + [0.]*6, [-.1] + [0.]*6]


class Fixture(FixtureClient):
    """Single fake feed. Never construct a network transport or invoke an SDK."""
    synthetic = True

    def __init__(self, fault=None):
        from client.robot_io import RobotSnapshot, PlusStatus
        super().__init__(10.)
        self.rig = self.client = self
        self.reader = SimpleNamespace(state_buffer=self, motion_enabled=False, synthetic=True)
        self.fault = fault
        self.profile = dict(config()["visual"]["depth"], temporal_filter=False, hole_filling=False)
        self.wrist_tap = preview.field.WristTap(Writer())
        self.wrist_tap.start(self.profile)
        self.rows = []
        for i in range(52):
            a = np.zeros(56, np.float32)
            a[7] = 1 if fault == "closed" else 198
            a[13:19] = np.arange(6)
            a[44] = .25
            if i == 50 and fault == "moving":
                a[19] = 1
            if i == 50 and fault == "changed":
                a[0] = 1
            if i == 51:
                a[0] = 20  # later callback deliberately conflicts
            self.rows.append(RobotSnapshot(a,9.495+i*.01,i+1,PlusStatus(0,2,0,0),0))

    def clock(self):
        return self.now

    def infer(self, request):
        self.now += 3. if self.fault == "late" else .025
        return super().infer(request)

    def read_frames(self, timeout_s):
        from client.cameras import CameraFrame
        if self.fault == "camera":
            raise TimeoutError("synthetic camera")
        rgb = {}
        for j,k in enumerate(preview.visual.VIEWS):
            t = 10.02 if k=="right" and self.fault=="future" else 9.99-.003*j
            rgb[preview.field._image_key(k)] = CameraFrame(np.full((224,224,3),j*20,np.uint8), t, 1)
        depth = np.full((224,224), 431,np.uint16)
        depth.flags.writeable = False
        hand = rgb[preview.field._image_key("hand")]
        stamp = dict(host_received_s=hand.captured_at_s,color=21,depth=25,
                     color_ms=201.,depth_ms=202.,color_domain="sim",depth_domain="sim")
        self.wrist_tap.submit(hand.rgb,depth,depth,stamp)
        return dict(rgb, depth=(depth,.001))

    def get_state(self, *, timeout_s, max_age_s):
        return self.rows[50]

    def history(self):
        return [] if self.fault == "history" else self.rows

    def stats(self):
        return dict(error=None, invalid_callback_count=int(self.fault=="feedback"))


class PreviewTest(TestCase):
    def setUp(self):
        old_path = sys.path[:]
        self.addCleanup(sys.path.__setitem__, slice(None), old_path)
        sys.path.insert(0,str(preview.field.DEPLOY))
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/"run"
        self.result = self.folder/"preview"

    def host(self, fault=None, *, candidates=ALTERNATIVES):
        return preview.preview_host(self.folder,episode_id="fixture",fixture=Fixture(fault),
                                    candidate_deltas=candidates)

    def test_unconnected_host(self):
        from client.robot_io import RM75Robot, RM75StateBuffer
        from client.policy_client import PolicyClient
        from client.feedback_capture import CAPACITY
        from rgbd_capture.capture import RGBDRig
        with patch.object(RM75Robot,"connect",side_effect=AssertionError), \
             patch.object(RGBDRig,"open",side_effect=AssertionError), \
             patch.object(PolicyClient,"connect",side_effect=AssertionError):
            h = preview.preview_host(self.folder,episode_id="nothing_opened")
            self.assertIsInstance(h.rig,RGBDRig)
            self.assertIsInstance(h.rig,preview.field.WristTapMixin)
            self.assertIsInstance(h.reader.state_buffer, RM75StateBuffer)
            self.assertEqual(h.reader.config["feedback_history_capacity"],CAPACITY)
            self.assertTrue(h.reader.config["verify_arm_status"])
            self.assertIs(h.reader.motion_enabled,False)
            self.assertIsNone(h.reader.robot)
            self.assertIsNone(h.client._ws)
            self.assertEqual(h.client.checkpoint_step,135000)
            self.assertFalse(h.rig._cameras)
            self.assertEqual(h.rig.config["hand_camera"]["depth"]["width"],640)
            with self.assertRaises(ValueError):
                h.inspect_connected()
            self.assertFalse(self.folder.exists())

    def test_complete_and_recheck(self):
        h = self.host()
        result = h.inspect_connected()
        replay = preview.verify_preview(self.result)
        self.assertTrue(replay["advice_recomputed"])
        for k in preview.READ_ONLY:
            self.assertIs(result[k],False)
            self.assertIs(replay[k],False)
        self.assertEqual(len(h.client.calls), 1)
        self.assertFalse(any(self.folder.rglob("front.json")))
        self.assertFalse(any(self.folder.rglob("start.json")))
        s = result["observation"]
        self.assertEqual(s["bc_status"],"compared")
        self.assertEqual(s["feedback_seq"],51)
        self.assertEqual(s["opening"],198.)
        self.assertEqual(s["raw_force"],[0,1,2,3,4,5])
        self.assertEqual(s["gripper_current"],.25)
        self.assertEqual(len(s["reference_6x13"]),6)
        self.assertEqual(load_json(self.result/"feedback.json")[-1]["sequence"],51)
        advice=load_json(self.result/"advice.json")
        self.assertEqual(advice["history"]["bc_seq"],50)
        self.assertEqual(len(advice["candidates"]),2)
        self.assertEqual(replay["near"]["review_status"], "missing")
        with self.assertRaises(FileExistsError):
            h.inspect_connected()
        self.assertEqual(len(h.client.calls),1)

    def test_posthoc_review_never_permits_motion(self):
        report = self.host().inspect_connected()
        review = dict(**report["near"]["key"],visible=True,ref="simulated-review")
        checked = preview.verify_preview(self.result,review=review)
        self.assertFalse(checked["motion_authorized"])
        self.assertFalse(checked["near"]["online_proof"])
        self.assertEqual(checked["near"]["review_status"],"posthoc_only")
        with self.assertRaises(ValueError):
            preview.verify_preview(self.result,review=dict(review,seq=99))

    def test_no_hypothetical_offsets_by_default(self):
        report = self.host(candidates=()).inspect_connected()
        self.assertEqual(report["options"],[preview.visual.choice("observe")])
        self.assertIn("no_comparison_offsets",report["near"]["missing"])
        self.assertIsNotNone(load_json(self.result/"advice.json")["reference"])

    def test_closed_precheck_not_bc(self):
        report=self.host("closed").inspect_connected()
        self.assertEqual(report["observation"]["bc_status"],"unavailable")
        self.assertIn("outside_open_gripper_demo_inputs",report["near"]["missing"])
        self.assertTrue((self.result/"inputs/0000.response.npz").is_file())

    def test_no_borrowed_history(self):
        report = self.host("history").inspect_connected()
        self.assertEqual(report["observation"]["history_count"],1)
        self.assertEqual(report["observation"]["bc_status"],"unavailable")

    def test_changed_origin_not_compared(self):
        report = self.host("changed").inspect_connected()
        self.assertEqual(report["observation"]["bc_status"],"unavailable")

    def test_interrupted(self):
        for case in ("camera","moving","future","late","feedback"):
            with self.subTest(case=case):
                host = preview.preview_host(self.folder/case, episode_id="fixture",fixture=Fixture(case))
                with self.assertRaises((ValueError, TimeoutError)):
                    host.inspect_connected()
                self.assertEqual(len(host.client.calls),int(case=="late"))
                folder=host.folder/"preview"
                failure = load_json(folder/"interrupted.json")
                self.assertIs(failure["dispatched"],False)
                self.assertFalse((folder/"report.json").exists())
                if case=="late":
                    self.assertIn("inputs/0000.request.npz",failure["retained"])
                with self.assertRaises(ValueError):
                    preview.verify_preview(folder)

    def test_refuse_motion_handle(self):
        h = self.host()
        h.reader.motion_enabled = True
        with self.assertRaises(ValueError):
            h.inspect_connected()
        self.assertFalse(h.client.calls)

    def test_reject_fixture_in_bench(self):
        with self.assertRaises(ValueError):
            preview.preview_host(self.folder/"bench"/"trial",episode_id="fixture",fixture=Fixture())

    def test_unavailable_advisor_still_archives(self):
        h = preview.preview_host(self.folder,episode_id="fixture",fixture=Fixture(),advisor=object())
        report = h.inspect_connected()
        self.assertEqual(report["observation"]["bc_status"],"unavailable")
        self.assertFalse(preview.verify_preview(self.result)["advice_recomputed"])

    def test_changed_preview(self):
        self.host().inspect_connected()
        with (self.result/"advice.json").open("ab") as f:
            f.write(b" ")
        with self.assertRaises(ValueError):
            preview.verify_preview(self.result)
