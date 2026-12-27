"""Pure mathematical and fake shared-state checks. No hardware dependency."""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from pinexp.v3.geometry import OfflineRM75, _standard_fk, _to_pose, _dh_values

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/"work/bench/20261225-22-coordinate-read/raw/frames-125149.json"
QUERY = json.loads(RAW.read_text(encoding="utf-8-sig"))["queries"]
ARM = QUERY["rm_get_current_arm_state"][1]
DH = QUERY["rm_get_DH_data"][1]


class FakeAlgo:
    """Replicate an SDK where constructing a model resets every instance."""
    ignore_set = False
    mutate_in_call = False
    universal = False

    def __init__(self, model, force):
        assert (model, force) == (75, 5)
        FakeAlgo.shared = deepcopy(DH)
        FakeAlgo.shared["d"][-1] = .1612
        FakeAlgo.frame = [0.]*6

    def rm_algo_get_curr_workframe(self):
        return dict(pose=FakeAlgo.frame)

    rm_algo_get_curr_toolframe = rm_algo_get_curr_workframe

    def rm_algo_set_dh(self, values):
        if not self.ignore_set:
            FakeAlgo.shared = deepcopy(values)

    def rm_algo_get_dh(self):
        return deepcopy(FakeAlgo.shared)

    def rm_algo_forward_kinematics(self, q, mode):
        assert mode == 0
        fk = _standard_fk(np.asarray(q), _dh_values(FakeAlgo.shared))
        if self.mutate_in_call:
            FakeAlgo.shared["d"][-1] = .1
        if self.universal:
            fk[1,3] += .7
        return _to_pose(fk)

    def rm_algo_inverse_kinematics(self, params):
        return 0, params[0]


class DHTests(TestCase):
    def setUp(self):
        lib = SimpleNamespace(Algo=FakeAlgo, rm_dh_t=dict,
                              rm_force_type_e=SimpleNamespace(RM_MODEL_RM_ISFV_E=5),
                              rm_robot_arm_model_e=SimpleNamespace(RM_MODEL_RM_75_E=75),
                              rm_inverse_kinematics_params_t=lambda *args:args)
        p = patch.dict(sys.modules, {"Robotic_Arm":SimpleNamespace(rm_robot_interface=lib),
                                    "Robotic_Arm.rm_robot_interface":lib})
        p.start()
        self.addCleanup(p.stop)

    def test_joint_angles_and_dh_units_match_archived_pose(self):
        for path in (RAW, ROOT.parent/"pi05_deploy/reports/controller_query_20261204.json"):
            state = json.loads(path.read_text(encoding="utf-8-sig"))["queries"]["rm_get_current_arm_state"][1]
            q = np.asarray(state["joint"])
            p = _standard_fk(q,_dh_values(DH))
            self.assertLess(np.linalg.norm(p[:3,3]-state["pose"][:3]),.00002)
            default = OfflineRM75(np.eye(4))
            self.assertGreater(np.linalg.norm(default.fk(q)[:3,3]-state["pose"][:3]),.0227)

    def test_tool_applied_once_after_arm(self):
        tool = np.eye(4)
        tool[:3,3] = [.003,.012,.02]
        data = deepcopy(DH)
        a = OfflineRM75(tool,dh=data)
        data["d"][-1] = 0
        a.dh["d"][0] = 0
        self.assertEqual(a.dh,DH)
        q = ARM["joint"]
        np.testing.assert_allclose(a.fk(q),_standard_fk(np.array(q),_dh_values(DH))@tool, atol=1e-10)
        result = a.sdk_roundtrip(q,[0]*4,position_tol_m=.001,rotation_tol_rad=.002,joint_tol_deg=2)
        self.assertEqual(result["joints_deg"],q)

    def test_shared_config_changes_rejected(self):
        a = OfflineRM75(np.eye(4),dh=DH)
        OfflineRM75(np.eye(4))
        with self.assertRaisesRegex(ValueError,"DH mismatch"):
            a.fk(ARM["joint"])
        a = OfflineRM75(np.eye(4),dh=DH)
        FakeAlgo.frame[1] = .001
        with self.assertRaisesRegex(ValueError,"SDK frame"):
            a.fk(ARM["joint"])

    def test_readback_and_model_changes(self):
        with patch.object(FakeAlgo,"ignore_set",True), self.assertRaisesRegex(ValueError,"DH mismatch"):
            OfflineRM75(np.eye(4),dh=DH)
        for name,reason in (("mutate_in_call","DH mismatch"),("universal","disagrees")):
            with patch.object(FakeAlgo,name,True),self.assertRaisesRegex(ValueError,reason):
                OfflineRM75(np.eye(4),dh=DH).fk(ARM["joint"])

    def test_invalid_tables_rejected(self):
        for d in (None, [0]*6,[0]*8, [0]*6+[True],["1"]*7, [float("nan")]*7, [1e40]*7):
            with self.assertRaises(ValueError):
                OfflineRM75(np.eye(4),dh=dict(DH,d=d))
        for bad in ({"d":DH["d"]},dict(DH,other=[]),[0,DH]):
            with self.assertRaises(ValueError):
                OfflineRM75(np.eye(4),dh=bad)
