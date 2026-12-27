"""No SDK, camera, motion or service. Synthetic callbacks use the original types."""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
import numpy as np

from pinexp.design import load_json
from pinexp.v3 import field_wrist_preview as wrist
from tests.test_field_preview import Fixture, ALTERNATIVES


def change(row, **edits):
    values = row.raw_state.copy()
    for key,value in edits.items():
        values[int(key[1:])] = value
    return replace(row, raw_state=values)


class Stream(Fixture):
    """Two separate updates after the wrist instant, then a frozen read."""
    def __init__(self, fault=""):
        super().__init__()
        self.fault = fault
        # 9.985 = origin, 9.990 = wrist, 9.995 & 9.999 = newer callbacks.
        self.rows[-1] = replace(self.rows[-2], sequence=52, received_at_s=9.999)
        middle = change(self.rows[-2], q0=.005, q13=22.)
        if fault=="drift":
            middle = change(middle,q0=.011)
        if fault=="boundary":
            middle = change(middle,q0=.010)
        if fault=="opening":
            middle = change(middle,q7=199)
        if fault=="speed":
            middle = change(middle,q19=.1)
        if fault=="gripper_speed":
            middle = change(middle,q32=.1)
        if fault=="mode":
            middle = replace(middle,arm_mode=14)
        if fault=="plus":
            middle = replace(middle,plus_status=replace(middle.plus_status,dof_state=3))
        self.rows[-2] = middle
        self.rows[-1] = change(self.rows[-1], q13=33.)
        if fault=="gap":
            del self.rows[-2]
        if fault=="duration":
            self.rows[-2] = replace(self.rows[-2],received_at_s=10.044)
            self.rows[-1] = replace(self.rows[-1],received_at_s=10.046)
            self.now = 10.048
        if fault=="origin_age":
            self.now += .090
        if fault=="latest_age":
            self.now += .105
        if fault=="without_update":
            self.rows = self.rows[:-2]
        if fault=="no_origin":
            self.rows = self.rows[-2:]

    def get_state(self, timeout_s, max_age_s):
        if self.fault=="timeout":
            raise TimeoutError("simulated expired current snapshot")
        return self.rows[-2] if self.fault=="wrong_latest" else self.rows[-1]

    def read_frames(self, timeout_s):
        frames = super().read_frames(timeout_s)
        if self.fault=="late_side":
            k=wrist.field._image_key("right")
            frames[k] = replace(frames[k],captured_at_s=9.997)
        return frames


class Shift(Stream):
    """Read 1 has a late right. Read 2 has a newer left and a too-new right."""
    def __init__(self,fault=""):
        super().__init__(fault)
        self.timeouts=[]
        self.sides={"right":SimpleNamespace(misses=[])}

    def read_frames(self,timeout_s):
        self.timeouts.append(timeout_s)
        key=wrist.field._image_key
        if len(self.timeouts)==1:
            frames=super().read_frames(timeout_s)
            frames[key("right")]=replace(frames[key("right")],captured_at_s=9.997)
            self.first=frames
            if self.fault=="missing_depth":
                del frames["depth"]
            return frames
        if self.fault=="missing":
            self.sides["right"].misses.append(self.now)
        self.now += .25 if self.fault=="timeout" else .001
        values={}
        for k,t in (("hand",9.998),("left",9.996),("right",9.999)):
            original=self.first[key(k)]
            values[key(k)]=replace(original,captured_at_s=t,sequence=2,rgb=original.rgb+1)
        z=np.full((224,224),620,np.uint16)
        z.flags.writeable=False
        stamp=dict(host_received_s=9.998,depth=26,color=22,depth_ms=235.,color_ms=234.,
                   depth_domain="sim",color_domain="sim")
        self.wrist_tap.submit(values[key("hand")].rgb,z,z,stamp)
        values["depth"]=(z,.001)
        return values


class WristPreviewTest(TestCase):
    def setUp(self):
        old = sys.path[:]
        self.addCleanup(sys.path.__setitem__,slice(None),old)
        sys.path.insert(0,str(wrist.field.DEPLOY))
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def host(self, fault="jitter"):
        return wrist.preview.preview_host(self.root/fault,episode_id="fake-"+fault,
                    candidate_deltas=ALTERNATIVES,fixture=Stream(fault))

    def reject(self,case,reason):
        h=self.host(case)
        with self.assertRaises(ValueError):
            wrist.inspect_connected(h)
        folder=h.folder/"preview"
        self.assertFalse(h.client.calls)
        self.assertFalse((folder/"advice.json").exists())
        stopped=load_json(folder/"interrupted.json")
        self.assertIn(reason,stopped["detail"])
        if stopped["phase"]=="camera":
            self.assertTrue(stopped["camera"]["reads"])
        else:
            self.assertIn("stream.json",stopped["retained"])
        self.assertFalse(stopped["dispatched"])
        with self.assertRaises(ValueError):
            wrist.verify_preview(folder)

    def test_input_uses_earlier_real_callback_and_keeps_every_later_one(self):
        h=self.host()
        report=wrist.inspect_connected(h)
        path=h.folder/"preview"
        flow=load_json(path/"stream.json")
        self.assertEqual(flow["current"],flow["rows"][-1])
        self.assertEqual(flow["current"]["sequence"],52)
        self.assertEqual(flow["current"]["raw_state"][13],33.)
        self.assertEqual(flow["rows"][-2]["raw_state"][13],22.)
        self.assertEqual(h.client.calls[0]["observation.state"].tolist(), flow["rows"][-3]["raw_state"])
        self.assertEqual(report["observation"]["feedback_seq"],50)
        self.assertEqual(report["observation"]["bc_status"],"compared")
        self.assertEqual(load_json(path/"advice.json")["history"]["bc_seq"],50)
        a=report["agreement"]
        self.assertEqual(a["callbacks_after_origin"],2)
        self.assertEqual(a["drift_end_deg"],[0.]*7)
        self.assertAlmostEqual(a["drift_max_deg"],.005)
        self.assertFalse(a["exact_joint_equality"])
        self.assertTrue(wrist.verify_preview(path)["advice_recomputed"])
        self.assertFalse(report["eligible_for_rl"])
        with self.assertRaises(FileExistsError):
            h.inspect_connected()
        self.assertEqual(len(h.client.calls),1)

    def test_ten_millidegrees_boundary(self):
        report=wrist.inspect_connected(self.host("boundary"))
        self.assertEqual(report["agreement"]["drift_check"]["snapshot_drift_mdeg"][0],10)
        self.reject("drift","drift exceeds")

    def test_midstream_interruption_not_hidden_by_return(self):
        for case,reason in (("opening","opening changed"),("speed","nonzero speed"),
                  ("gripper_speed","nonzero speed"),("mode","mode or RM+"),("plus","mode or RM+")):
            with self.subTest(case=case):
                self.reject(case,reason)

    def test_missing_or_mismatched_callback(self):
        for case,reason in (("gap","sequence or timing gap"), ("duration","sequence or timing gap"),
                            ("wrong_latest","differs from retained"),("no_origin","no callback"),
                            ("timeout","latest callback unavailable")):
            with self.subTest(case=case):
                self.reject(case,reason)

    def test_origin_and_current_freshness_are_separate(self):
        self.reject("origin_age","origin: stale feedback")
        self.reject("latest_age","current: stale feedback")
        self.reject("late_side","side frame later")

    def test_no_second_callback_not_fabricated(self):
        h=self.host("without_update")
        r=wrist.inspect_connected(h)
        self.assertEqual(r["agreement"]["callbacks_after_origin"],0)
        self.assertEqual(r["agreement"]["origin_seq"],r["agreement"]["current_seq"])

    def test_keep_latest_causal_sides_and_same_wrist_depth(self):
        f=Shift()
        h=wrist.preview.preview_host(self.root/"shift",episode_id="shift",fixture=f,
                                     candidate_deltas=ALTERNATIVES)
        report=wrist.inspect_connected(h)
        self.assertEqual(len(f.timeouts),2)
        self.assertLess(f.timeouts[-1],f.timeouts[0])
        self.assertEqual(len(f.calls),1)
        self.assertEqual(report["observation"]["frame_sequences"],dict(hand=2,left=2,right=1))
        path=h.folder/"preview"
        with np.load(path/"0000-input.npz",allow_pickle=False) as raw:
            self.assertTrue(np.all(raw["aligned_z16"]==620))
            self.assertTrue(np.all(raw["hand"]==1))
            self.assertTrue(np.all(raw["left"]==21))
            self.assertTrue(np.all(raw["right"]==40))
        self.assertEqual(wrist.verify_preview(path)["agreement"]["origin_seq"],51)

    def test_side_wait_must_not_hide_timeout_loss_or_missing_depth(self):
        for case in ("timeout","missing","missing_depth"):
            with self.subTest(case=case):
                feed=Shift(case)
                host=wrist.preview.preview_host(self.root/case,episode_id=case,fixture=feed)
                with self.assertRaises((TimeoutError,ValueError,KeyError)):
                    wrist.inspect_connected(host)
                failure=load_json(host.folder/"preview/interrupted.json")
                self.assertEqual(failure["phase"],"camera")
                self.assertTrue(failure["camera"]["reads"])
                self.assertEqual(len(feed.timeouts),1 if case=="missing_depth" else 2)
                self.assertFalse(feed.calls)

    def test_tampering_detected_even_after_refreshing_file_digest(self):
        h=self.host()
        r=wrist.inspect_connected(h)
        root=h.folder/"preview"
        stream=load_json(root/"stream.json")
        stream["rows"][-2]["raw_state"][19]=1.
        (root/"stream.json").write_text(json.dumps(stream))
        r["files"]=wrist.preview._files(root)
        (root/"report.json").write_text(json.dumps(r))
        with self.assertRaisesRegex(ValueError,"callback or timing mismatch"):
            wrist.verify_preview(root)

    def test_motion_handle_or_other_preview_cannot_reuse(self):
        h=self.host()
        h.reader.motion_enabled=True
        with self.assertRaises(ValueError):
            wrist.inspect_connected(h)
        h.reader.motion_enabled=False
        h.inspect_connected()
        with self.assertRaises(FileExistsError):
            wrist.inspect_connected(h)
        self.assertEqual(len(h.client.calls),1)
