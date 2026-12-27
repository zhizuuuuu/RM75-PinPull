"""已知几何真值的离线手眼回归。无 OpenCV 时跳过视觉求解。"""
from copy import deepcopy
import unittest

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

from pinexp.v3 import calibration, handeye as h

K = np.array([[840.,0,638.],[0,857.,357.],[0,0,1.]])
D = np.array([-.085,.032,.0004,-.0007,-.008])


def pose(r,t):
    a = np.eye(4)
    a[:3,:3] = cv2.Rodrigues(np.asarray(r,dtype=float))[0]
    a[:3,3] = t
    return a


def truth(role):
    return {
        "hand":pose([.03,-.06,.08],[.06,-.02,.1]),
        "left":pose([-.06,.12,.03],[-.16,.04,.035]),
        "right":pose([.05,-.14,-.02],[.19,-.06,.06])
    }[role]


def pixels(b, obj, distortion=D):
    return cv2.projectPoints(obj,cv2.Rodrigues(b[:3,:3])[0],b[:3,3],K,distortion)[0].reshape(-1,2)


def synthetic_data(role):
    rng = np.random.default_rng(7517+h.ROLES.index(role))
    board = dict(inner_wh=[9,6],square_m=.026)
    obj = h.board_points(board)
    x = truth(role)
    y = (pose([.15,.04,-.2],[.28,.14,.72]) if role=="hand" else
         pose([.12,.05,.3],[.06,-.08,.13]))
    samples = []
    for j in range(18):
        b = pose(rng.uniform([-.49,-.46,-.31],[.49,.46,.31]),
                 rng.uniform([-.09,-.052,.52],[.09,.055,.76]))
        b[:3,3] -= b[:3,:3] @ obj.mean(axis=0)
        g = y @ np.linalg.inv(b) @ np.linalg.inv(x)
        a = g if role=="hand" else np.linalg.inv(g)
        uv = pixels(b,obj)
        samples.append(dict(sample=f"toy-{role}-{j}",split="fit" if j<14 else "holdout",
                            base_T_flange=a.tolist(),corners_px=uv.tolist()))
    return dict(schema=h.SCHEMA,role=role,synthetic=True,board=board,size_wh=[1280,720],samples=samples)


def tool():
    return dict(synthetic=True,independently_measured=True,evidence="toy-grasp",
                flange_T_tcp=pose([.1,-.2,.3],[.012,-.023,.156]).tolist(), min_angle_rad=.01,
                max_reprojection_px=1.,max_skew_s=.05)


def crosscheck(cal):
    flange = pose([.1,.06,.07],[.01,.07,.09])
    point = np.array([[.034,.027,1.05]])
    sample = dict(sample="toy-independent",synthetic=True,evidence="toy-independent-evidence",
                  flange=flange.tolist(),base_point_m=point[0].tolist(),
                  measured_tcp_m=(flange@tool()["flange_T_tcp"])[:3,3].tolist(),pixels={})
    for role in h.ROLES:
        world = flange@truth(role) if role=="hand" else truth(role)
        sample["pixels"][role] = pixels(np.linalg.inv(world),point)[0].tolist()
    return calibration.check(cal,[sample])


class InputTests(unittest.TestCase):
    def test_corner_order_and_units(self):
        obj = h.board_points(dict(inner_wh=[6,4],square_m=.02))
        np.testing.assert_allclose(obj[[0,1,6]],[[0,0,0],[.02,0,0],[0,.02,0]])
        with self.assertRaises(ValueError):
            h.board_points(dict(inner_wh=[6,4],square_m=0))


@unittest.skipIf(cv2 is None,"requires OpenCV (pi05_client)")
class HandEyeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.reports = [h.solve(synthetic_data(role)) for role in h.ROLES]

    def test_all_three_camera_directions(self):
        self.assertAlmostEqual(h._angle_deg(pose([0,0,1e-7],[0,0,0])[:3,:3]),np.degrees(1e-7))
        for r in self.reports:
            role, c = r["role"], r["camera"]
            np.testing.assert_allclose(c["K"],K,atol=.003)
            np.testing.assert_allclose(c["D"],D,atol=.001)
            np.testing.assert_allclose(c["parent_T_camera"],truth(role),atol=1e-5)
            self.assertEqual(c["parent"],"flange" if role=="hand" else "base")
            self.assertLess(r["maxima"]["holdout"]["fixed_rms_px"],.01)
            self.assertFalse(r["motion_authorized"])

    def test_no_tcp_assumption_and_existing_projection(self):
        self.assertIsNone(h.merge(self.reports)["calibration"])
        with self.assertRaises(ValueError):
            h.merge(self.reports,tcp=dict(tool(), independently_measured=False))
        report = h.merge(self.reports,tcp=tool())
        self.assertFalse(report["control_released"])
        cam = report["calibration"]["cameras"]["hand"]
        self.assertEqual(cam["parent"],"tcp")
        np.testing.assert_allclose(np.array(tool()["flange_T_tcp"])@cam["parent_T_camera"],
                                   truth("hand"),atol=1e-5)
        self.assertLess(crosscheck(report["calibration"])["maxima"]["position_error_mm"],.05)

    def test_heldout_changes_residual_only(self):
        data = synthetic_data("right")
        data["samples"][-1]["base_T_flange"][1][3] += .025
        output = h.solve(data)
        self.assertEqual(output["camera"],self.reports[2]["camera"])
        self.assertEqual(output["fixed_parent_T_board"],self.reports[2]["fixed_parent_T_board"])
        self.assertGreater(output["maxima"]["holdout"]["fixed_error_mm"],24.)
        self.assertGreater(output["maxima"]["holdout"]["fixed_rms_px"],5.)
        self.assertLess(output["maxima"]["holdout"]["pnp_rms_px"],.01)

    def test_insufficient_poses_or_overlap(self):
        for fault in ("single","no_holdout","duplicate","same_pose","parallel","invalid_pixel"):
            data = synthetic_data("hand")
            rows = data["samples"]
            if fault=="single": del rows[1:]
            if fault=="no_holdout": del rows[14:]
            if fault=="duplicate": rows[-1]["sample"] = rows[0]["sample"]
            if fault=="same_pose": rows[-1]["base_T_flange"] = rows[0]["base_T_flange"]
            if fault=="parallel":
                for j,row in enumerate(rows):
                    row["base_T_flange"] = pose([0,0,.02*j],[0,0,.004*j]).tolist()
            if fault=="invalid_pixel": rows[1]["corners_px"][0] = [-1,10]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                h.solve(data)

    def test_mixing_reports(self):
        reports = deepcopy(self.reports)
        reports[0]["camera"]["parent"] = "base"
        with self.assertRaises(ValueError):
            h.merge(reports)
        with self.assertRaises(ValueError):
            h.merge([self.reports[0]]*3)
        with self.assertRaises(ValueError):
            h.merge(self.reports,tcp=dict(tool(),synthetic=False))

    def test_direct_image_and_flip(self):
        board = ((np.indices((7,10)).sum(axis=0)%2)*255).astype("uint8")
        image = np.pad(np.repeat(np.repeat(board,34,axis=0),34,axis=1),50,constant_values=255)
        wh = list(image.shape[::-1])
        uv = h.detect_corners(image,[9,6],wh,flip=False)
        rev = h.detect_corners(image,[9,6],wh,flip=True)
        np.testing.assert_allclose(uv,rev[::-1],atol=.1)
        self.assertEqual(uv.shape,(54,2))
        with self.assertRaises(ValueError):
            h.detect_corners(image,[9,6],[80,60],flip=False)
