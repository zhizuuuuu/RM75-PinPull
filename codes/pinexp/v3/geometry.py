"""Rigid transforms and *offline* acquisition/preview. No client or device handle."""
from __future__ import annotations

from threading import RLock
import numpy as np

from ..design import require, number

# The SDK stores its algorithm configuration at process scope. A second Algo
# constructor can change the DH values used by an earlier instance.
_ALGO_LOCK = RLock()
_DH_FIELDS = ("d", "a", "alpha", "offset")


def _dh_values(data):
    """Canonical SDK float32 values. Lengths in metres, angles in degrees."""
    require(isinstance(data, dict) and set(data) == set(_DH_FIELDS),
            "expected RM75 DH fields d, a, alpha, offset")
    result = []
    for key in _DH_FIELDS:
        values = data[key]
        raw = array(values, (7,), "invalid RM75 DH " + key)
        require(not any(isinstance(x, (bool, np.bool_)) for x in values)
                and np.all(np.abs(raw) <= np.finfo(np.float32).max), "invalid RM75 DH " + key)
        result.append(tuple(raw.astype(np.float32).tolist()))
    return tuple(result)


def _standard_fk(q, dh):
    """Independent standard-DH multiplication for the zero-frame RM75."""
    d, a, alpha, correction = dh
    theta = np.deg2rad(q + correction)
    result = np.eye(4)
    for c, s, u, v, length, shift in zip(np.cos(theta), np.sin(theta),
            np.cos(np.deg2rad(alpha)), np.sin(np.deg2rad(alpha)), a, d):
        result = result @ np.array([[c, -s*u, s*v, length*c],
                                    [s, c*u, -c*v, length*s],
                                    [0, v, u, shift], [0, 0, 0, 1]])
    return result


def array(x, shape, what):
    a = np.asarray(x)
    require(a.shape == shape and a.dtype.kind in 'iuf' and np.isfinite(a).all(), what)
    return a.astype(float)


def frame(x):
    a = array(x, (4, 4), 'homogeneous matrix required')
    r = a[:3, :3]
    require(np.allclose(a[3], [0, 0, 0, 1], atol=1e-8) and
            np.allclose(r.T @ r, np.eye(3), atol=1e-6) and np.linalg.det(r) > 0, 'invalid frame')
    return a


def relative(base, target):
    """Return local translation in m and yaw in rad (residual is 4-D only)."""
    diff = np.linalg.solve(frame(base), frame(target))
    return np.r_[diff[:3, 3], np.arctan2(diff[1, 0], diff[0, 0])]


def offset(tcp, delta):
    x, y, z, angle = array(delta, (4,), 'xyz in metres, yaw in radians')
    c, s = np.cos(angle), np.sin(angle)
    return frame(tcp) @ np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])


def triangulate(cameras, pixels, *, min_angle_rad, max_reprojection_px):
    """Calibrated, undistorted projections only. All cameras use the same metre frame."""
    number(min_angle_rad, 'min ray angle', 1e-9, np.pi/2)
    number(max_reprojection_px, 'reprojection tolerance', 1e-9)
    require(len(cameras) == len(pixels) >= 2, 'need corresponding camera rays')
    constraints, centers = [], []
    for mat, p in zip(cameras, pixels):
        m = array(mat, (3, 4), 'camera projection')
        xy = array(p, (2,), 'correspondence')
        centers.append(-np.linalg.solve(m[:, :3], m[:, 3]))
        constraints.extend(xy[:, None] * m[2] - m[:2])
    _, _, v = np.linalg.svd(constraints)
    require(abs(v[-1, 3]) > 1e-10, 'point at infinity')
    h = v[-1] / v[-1, 3]
    rays = h[:3] - centers
    lengths = np.linalg.norm(rays, axis=1)
    require(np.all(lengths > 1e-9), 'point at camera')
    unit = rays / lengths[:, None]
    angle = np.arccos(np.clip(np.abs(unit @ unit.T), 0, 1)).max()
    require(angle >= min_angle_rad, 'poor baseline')
    proj = np.asarray(cameras) @ h
    require(np.all(proj[:, 2] > 0), 'point behind camera')
    error = np.linalg.norm(proj[:, :2] / proj[:, 2:] - pixels, axis=1)
    require(error.max() <= max_reprojection_px, 'inconsistent correspondence')
    return h[:3], float(error.max())


def alignment(tcp, cameras, centers, axes, *, min_angle_rad, max_reprojection_px):
    """Two corresponding points on the oriented target, expressed at the grasp TCP.

    A detector must identify the designated pin and its oriented grasp axis.
    The two input point lists use the same camera order. No pixel-to-joint mapping.
    """
    args = dict(min_angle_rad=min_angle_rad, max_reprojection_px=max_reprojection_px)
    p, u = triangulate(cameras, centers, **args)
    q, v = triangulate(cameras, axes, **args)
    tool = frame(tcp)
    d = tool[:3, :3].T @ (q-p)
    require(np.linalg.norm(d[:2]) > 1e-8, 'yaw not observable')
    local = tool[:3, :3].T @ (p-tool[:3, 3])
    return dict(error=np.r_[local, np.arctan2(d[1], d[0])].tolist(), reprojection_px=max(u, v))


def _from_pose(pose):
    p = array(pose, (7,), 'xyz wxyz required')
    n = np.linalg.norm(p[3:])
    require(abs(n - 1) < .001, 'bad FK rotation')
    w, x, y, z = p[3:] / n
    a = np.eye(4)
    a[:3, 3] = p[:3]
    a[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    return a


def _to_pose(matrix):
    t = frame(matrix)
    r = t[:3, :3]
    # Principal eigenvector of the symmetric quaternion matrix. Stable near pi.
    skew = np.array([r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]])
    k = np.empty((4, 4))
    k[0, 0] = np.trace(r)
    k[0, 1:] = k[1:, 0] = skew
    k[1:, 1:] = r + r.T - np.trace(r)*np.eye(3)
    return np.r_[t[:3, 3], np.linalg.eigh(k)[1][:, -1]].tolist()


class OfflineRM75:
    """SDK maths only. DH describes the arm. Tool is a separate flange_T_grasp.

    Pass the four arrays from an archived rm_get_DH_data result. Omitting them
    retains the library defaults for historical comparisons. If another user
    reconfigures the process, reject stale FK/IK rather than swapping it back.
    """
    def __init__(self, tool, *, dh=None):
        self.tool = frame(tool)
        expected = _dh_values(dh) if dh is not None else None
        from Robotic_Arm.rm_robot_interface import (
            Algo, rm_force_type_e, rm_robot_arm_model_e, rm_inverse_kinematics_params_t, rm_dh_t)
        self.params = rm_inverse_kinematics_params_t
        with _ALGO_LOCK:
            # Passing DH to Algo(...) instead switches this SDK to its
            # universal model, whose FK is inconsistent with the RM75 poses.
            self.algo = Algo(rm_robot_arm_model_e.RM_MODEL_RM_75_E, rm_force_type_e.RM_MODEL_RM_ISFV_E)
            if expected is not None:
                self._dh = expected
                self.algo.rm_algo_set_dh(rm_dh_t(**self.dh))
            else:
                self._dh = _dh_values(self.algo.rm_algo_get_dh())
            self._check_config()

    @property
    def dh(self):
        return {k:list(v) for k,v in zip(_DH_FIELDS, self._dh)}

    def _check_config(self):
        require(_dh_values(self.algo.rm_algo_get_dh()) == self._dh, "SDK DH mismatch or changed instance")
        for fn in (self.algo.rm_algo_get_curr_workframe, self.algo.rm_algo_get_curr_toolframe):
            require(not np.any(fn()['pose']), 'unexpected SDK frame')

    def _checked(self, fn, *args):
        with _ALGO_LOCK:
            self._check_config()
            result = fn(*args)
            self._check_config()
            return result

    def fk(self, joints_deg):
        q = array(joints_deg, (7,), 'expected RM75 joint degrees')
        flange = _from_pose(self._checked(self.algo.rm_algo_forward_kinematics, q.tolist(), 0))
        # Another SDK consumer can select its universal model while returning
        # the very same DH table. Check the actual flange, before tool offset.
        require(np.allclose(flange, _standard_fk(q, self._dh), rtol=0, atol=1e-5),
                "SDK FK disagrees with RM75 DH")
        return flange @ self.tool

    def sdk_roundtrip(self, reference_deg, delta, *, position_tol_m, rotation_tol_rad, joint_tol_deg):
        """Inverse preview of a corrected waypoint. Does not certify intervening motion."""
        for limit in (position_tol_m, rotation_tol_rad, joint_tol_deg):
            number(limit, 'preview tolerance', 1e-12)
        seed = array(reference_deg, (7,), 'reference')
        target = offset(self.fk(seed), delta)
        pose = _to_pose(target @ np.linalg.inv(self.tool))
        code, q = self._checked(self.algo.rm_algo_inverse_kinematics, self.params(seed.tolist(), pose, 0))
        require(code == 0, f'IK status {code}')
        q = array(q, (7,), 'IK solution')
        actual = self.fk(q)
        distance = np.linalg.norm(actual[:3, 3] - target[:3, 3])
        angle = np.arccos(np.clip((np.trace(actual[:3, :3].T @ target[:3, :3])-1)/2, -1, 1))
        require(distance <= position_tol_m and angle <= rotation_tol_rad and
                np.max(abs(q-seed)) <= joint_tol_deg, 'IK round trip or branch')
        return dict(joints_deg=q.tolist(), error_m=float(distance), error_rad=float(angle),
                    preview_only=True)

    def local_preview(self, reference_deg, delta, *, position_tol_m, rotation_tol_rad, joint_tol_deg):
        """Local least-squares preview, initialized at the actual VLA reference.

        Never re-solve a zero correction. No fallback to another inverse branch.
        This verifies only one endpoint. It does not certify path, speed or collision.
        """
        for tol in (position_tol_m, rotation_tol_rad, joint_tol_deg):
            number(tol, 'preview tolerance', 1e-12)
        seed = array(reference_deg, (7,), 'reference')
        delta = array(delta, (4,), 'xyz yaw')
        q = seed.copy()
        if not delta.any():
            return dict(joints_deg=seed.tolist(), error_m=0., error_rad=0., preview_only=True)
        goal = offset(self.fk(seed), delta)

        def error(q):
            current = self.fk(q)
            wxyz = np.asarray(_to_pose(np.linalg.solve(current, goal))[3:])
            if wxyz[0] < 0:
                wxyz *= -1
            n = np.linalg.norm(wxyz[1:])
            angle = 2*np.arctan2(n, wxyz[0])
            rotvec = wxyz[1:]*(angle/n if n else 0.)
            return np.r_[(current[:3, 3]-goal[:3, 3])/position_tol_m, rotvec/rotation_tol_rad]

        # Finite differences in degrees, weighted least squares in tolerance units.
        h = 1e-2
        for _ in range(16):
            e = error(q)
            pos, rot = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if max(pos, rot) <= 1:
                return dict(joints_deg=q.tolist(), error_m=float(pos*position_tol_m),
                            error_rad=float(rot*rotation_tol_rad), preview_only=True)
            j = np.column_stack([(error(q+d)-error(q-d))/(2*h) for d in h*np.eye(7)])
            step = -j.T @ np.linalg.solve(j @ j.T + .01*np.eye(6), e)
            for factor in (1., .5, .25, .125, .0625):
                candidate = q + factor*step
                if np.max(np.abs(candidate-seed)) <= joint_tol_deg and (
                        np.linalg.norm(error(candidate)) < np.linalg.norm(e)):
                    q = candidate
                    break
            else:
                break
        raise ValueError('no supported local solution')

    def segment(self, reference, residual, **tolerances):
        """Geometry-only preview of a short reference. No release or gripper write."""
        x = np.asarray(reference)
        require(x.ndim==2 and x.shape[1]==13 and 0<len(x)<=50 and
                np.isfinite(x).all() and not x[:,8:].any(), 'invalid VLA segment')
        delta = array(residual, (4,), 'local delta')
        rows = []
        for i, ref in enumerate(x):
            fraction = (i+1)/len(x)
            scale = fraction*fraction*(3-2*fraction)
            rows.append(self.local_preview(ref[:7], delta*scale, **tolerances))
        corrected = np.asarray([r['joints_deg'] for r in rows])
        difference = corrected-x[:,:7]
        change = np.diff(difference, axis=0, prepend=np.zeros((1,7)))
        require(np.max(abs(change)) <= tolerances['joint_tol_deg'], 'residual discontinuity')
        return dict(preview_only=True, rows=rows, max_residual_deg=float(np.max(abs(difference))),
                    max_change_deg=float(np.max(abs(change))))
