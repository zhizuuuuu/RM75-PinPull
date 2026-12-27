"""多姿态棋盘的离线内参与手眼估计。变换 A_T_B 把 B 系米坐标映到 A 系。无设备入口。"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..design import digest, keys, load_json, name, names, number, require
from .geometry import array, frame
from .perception import calibration_version

SCHEMA = "rm75-handeye-1"
ROLES = ("hand", "left", "right")


def _pair(x, minimum):
    require(type(x) is list and len(x) == 2 and all(type(n) is int and n >= minimum for n in x),
            "invalid image or inner corner dimensions")
    return tuple(x)


def board_points(board):
    keys(board, ("inner_wh", "square_m"))
    cols, rows = _pair(board["inner_wh"], 3)
    step = number(board["square_m"], "measured square side in metres", 1e-12)
    return np.array([(i*step,j*step,0.) for j in range(rows) for i in range(cols)], np.float64)


def detect_corners(image, inner_wh, size_wh, *, flip):
    """同一刚性棋盘统一物理原点。普通矩形板需逐图核对 180 度顺序。"""
    import cv2
    cols, rows = _pair(inner_wh, 3)
    require(cols != rows and type(flip) is bool, "square board or unknown flip: supply ordered corners_px")
    require(isinstance(image,np.ndarray) and image.dtype == np.uint8 and image.ndim == 2
            and image.shape[::-1] == _pair(size_wh,1), "expected original resolution grayscale")
    ok, found = cv2.findChessboardCornersSB(image, (cols,rows), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    require(ok and found is not None, "chessboard not detected")
    xy = found.reshape(-1,2).astype(float)
    return xy[::-1].copy() if flip else xy


def _observation(row, board, size, root):
    import cv2
    fields = ("sample","split","base_T_flange")
    keys(row, (*fields,"corners_px") if "corners_px" in row else (*fields,"image","flip"))
    require(row["split"] in ("fit","holdout"), "bad split")
    a = frame(row["base_T_flange"])
    n = len(board_points(board))
    if "image" in row:
        path = root / name(row["image"],"image path")
        raw = path.read_bytes()
        image = cv2.imdecode(np.frombuffer(raw,np.uint8), cv2.IMREAD_GRAYSCALE|cv2.IMREAD_IGNORE_ORIENTATION)
        points = detect_corners(image,board["inner_wh"],size,flip=row["flip"])
        source = sha256(raw).hexdigest()
    else:
        points = array(row["corners_px"],(n,2),"ordered raw corner coordinates")
        source = digest(points.tolist())
    require(points.shape == (n,2) and np.all(points >= 0) and np.all(points < size)
            and len(np.unique(points,axis=0)) == n, "invalid corners")
    return dict(sample=name(row["sample"],"sample"),split=row["split"], A=a, xy=points, source=source)


def _pose(rotation, translation):
    m = np.eye(4)
    m[:3,:3] = rotation
    m[:3,3] = np.asarray(translation).reshape(3)
    return frame(m)


def _rotvec(r):
    import cv2
    return cv2.Rodrigues(r)[0].reshape(3)


def _angle_deg(r):
    # Rodrigues may round very small rotations to exactly zero.
    v = [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]]
    return float(np.degrees(np.arctan2(np.linalg.norm(v), np.trace(r)-1.)))


def _mean_pose(poses):
    u, _, vt = np.linalg.svd(np.mean([m[:3,:3] for m in poses], axis=0))
    correction = np.diag([1.,1.,np.sign(np.linalg.det(u @ vt))])
    return _pose(u @ correction @ vt, np.mean([m[:3,3] for m in poses],axis=0))


def _rms(obj, xy, pose, k, d):
    import cv2
    require(np.all(obj @ pose[2,:3] + pose[2,3] > 0), "board behind camera")
    out = cv2.projectPoints(obj, _rotvec(pose[:3,:3]), pose[:3,3], k, d)[0].reshape(-1,2)
    return float(np.sqrt(np.mean(np.sum((out-xy)**2,axis=1))))


def _excitation(poses):
    ref = poses[0][:3,:3]
    vectors = np.stack([_rotvec(a[:3,:3] @ ref.T) for a in poses[1:]])
    s = np.linalg.svd(vectors,compute_uv=False)
    require(s[1] > max(1e-7,1e-6*s[0]), "need rotations about nonparallel axes")
    return s.tolist()


def _seal(report):
    return {**report,"version":digest(report)}


def solve(data, *, root="."):
    """单路拟合。留出姿态的固定关系重投影不使用留出棋盘位姿修正。"""
    import cv2
    keys(data, ("schema","role","synthetic","board","size_wh","samples"))
    role = data["role"]
    require(data["schema"] == SCHEMA and type(data["synthetic"]) is bool and role in ROLES,
            "wrong schema, role or source")
    size = data["size_wh"]
    wh = _pair(size,1)
    obj = board_points(data["board"])
    require(type(data["samples"]) is list and data["samples"], "no samples")
    names([s["sample"] for s in data["samples"]],"independent sample ids")
    rows = [_observation(s,data["board"],size,Path(root)) for s in data["samples"]]
    fit = [r for r in rows if r["split"] == "fit"]
    require(len(fit) >= 3 and len(rows)>len(fit), "need at least three fit poses and a held-out pose")
    require(len({r["source"] for r in rows}) == len(rows), "duplicate image or points")
    require(len({digest(r["xy"].tolist()) for r in rows}) == len(rows), "duplicate corner sets")
    for i, r in enumerate(rows):
        require(all(not np.allclose(v["A"],r["A"],rtol=0,atol=1e-9) for v in rows[:i]),
                "duplicate flange pose")
        # Hand: base_T_flange @ flange_T_camera @ camera_T_board = base_T_board.
        # Fixed: flange_T_base @ base_T_camera @ camera_T_board = flange_T_board.
        r["G"] = r["A"] if role == "hand" else np.linalg.inv(r["A"])
    singular = _excitation([r["G"] for r in fit])
    rms, k, d, _, _ = cv2.calibrateCamera([obj.astype(np.float32) for _ in fit],
        [r["xy"].astype(np.float32) for r in fit], wh, None, None)
    d = d.ravel()
    require(np.isfinite(rms) and k[0,0] > 0 and k[1,1] > 0 and np.isfinite(k).all()
            and d.shape == (5,) and np.isfinite(d).all(), "invalid camera solution")
    for r in rows:
        ok, v, t = cv2.solvePnP(obj,r["xy"],k,d,flags=cv2.SOLVEPNP_ITERATIVE)
        require(ok, "board pose unavailable")
        r["B"] = _pose(cv2.Rodrigues(v)[0],t)
    _excitation([r["B"] for r in fit])
    rot, trans = cv2.calibrateHandEye(
        [r["G"][:3,:3] for r in fit], [r["G"][:3,3] for r in fit],
        [r["B"][:3,:3] for r in fit], [r["B"][:3,3] for r in fit],
        method=cv2.CALIB_HAND_EYE_PARK)
    x = _pose(rot,trans)
    fixed = _mean_pose([r["G"] @ x @ r["B"] for r in fit])
    diagnostics = []
    for r in rows:
        relation = r["G"] @ x @ r["B"]
        delta = np.linalg.inv(fixed) @ relation
        predicted = np.linalg.inv(r["G"] @ x) @ fixed
        diagnostics.append(dict(sample=r["sample"], split=r["split"], source_sha256=r["source"],
            pnp_rms_px=_rms(obj,r["xy"],r["B"],k,d),
            fixed_rms_px=_rms(obj,r["xy"],predicted,k,d),
            fixed_error_mm=float(1000*np.linalg.norm(delta[:3,3])),
            fixed_error_deg=_angle_deg(delta[:3,:3]),
            corners_px=r["xy"].tolist()))
    maxima = {group:{metric:max(r[metric] for r in diagnostics if r["split"]==group)
                     for metric in ("pnp_rms_px","fixed_rms_px","fixed_error_mm","fixed_error_deg")}
              for group in ("fit","holdout")}
    parent = "flange" if role == "hand" else "base"
    board_parent = "base" if role == "hand" else "flange"
    return _seal(dict(schema=SCHEMA, role=role, synthetic=data["synthetic"], source=digest(data),
        board=data["board"], opencv=cv2.__version__, camera=dict(size_wh=size,K=k.tolist(),D=d.tolist(),
            parent=parent,parent_T_camera=x.tolist()), fixed_parent=board_parent,
        fixed_parent_T_board=fixed.tolist(), intrinsics_fit_rms_px=float(rms),
        rotation_singular_values=singular, samples=diagnostics, maxima=maxima,
        motion_authorized=False, control_released=False))


def merge(reports, *, tcp=None):
    """保留法兰安装关系。仅有独立实测抓取工具时转换为 perception 需要的 TCP 父系。"""
    require(len(reports)==3 and set(r["role"] for r in reports)==set(ROLES), "need distinct three roles")
    synthetic = reports[0]["synthetic"]
    cameras, versions, maxima = {},{},{}
    for r in reports:
        role = r["role"]
        require(r["version"] == digest({k:v for k,v in r.items() if k!="version"})
                and r["schema"] == SCHEMA and r["synthetic"] is synthetic and type(synthetic) is bool
                and r["motion_authorized"] is False and r["control_released"] is False,
                "camera report mismatch")
        camera = r["camera"]
        require(camera["parent"] == ("flange" if role=="hand" else "base"), "camera parent")
        frame(camera["parent_T_camera"])
        cameras[role], versions[role], maxima[role] = camera,r["version"],r["maxima"]["holdout"]
    cal = None
    if tcp is not None:
        keys(tcp, ("synthetic","flange_T_tcp","evidence","independently_measured","min_angle_rad",
                   "max_reprojection_px","max_skew_s"))
        require(tcp["synthetic"] is synthetic and tcp["independently_measured"] is True,
                "independent measured grasp frame required")
        name(tcp["evidence"],"tool evidence")
        number(tcp["min_angle_rad"],"minimum angle",1e-9,np.pi/2)
        number(tcp["max_reprojection_px"],"reprojection threshold",1e-9)
        tool = frame(tcp["flange_T_tcp"])
        hand = np.linalg.inv(tool) @ frame(cameras["hand"]["parent_T_camera"])
        cal = {k:v for k,v in tcp.items() if k!="independently_measured"}
        cal.update(cameras={**cameras,"hand":dict(cameras["hand"], parent="tcp", parent_T_camera=hand.tolist())},
                   evidence=digest(dict(reports=versions,tool=tcp)))
    return _seal(dict(schema="rm75-handeye-candidate-1", synthetic=synthetic, reports=versions,
        mounted_cameras=cameras, holdout_maxima=maxima, tool=tcp, calibration=cal,
        calibration_version=calibration_version(cal) if cal else None,
        motion_authorized=False, control_released=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode",required=True)
    one = modes.add_parser("solve")
    one.add_argument("manifest",type=Path)
    all_views = modes.add_parser("merge")
    all_views.add_argument("reports",nargs=3,type=Path)
    all_views.add_argument("--tcp",type=Path)
    for m in (one, all_views):
        m.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.mode=="solve":
        result = solve(load_json(args.manifest), root=args.manifest.parent)
    else:
        result = merge([load_json(path) for path in args.reports],
                       tcp=load_json(args.tcp) if args.tcp else None)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")
    print(result["version"])


if __name__ == "__main__":
    main()
