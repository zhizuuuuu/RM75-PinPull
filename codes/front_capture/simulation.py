"""Procedural UI rehearsal. No cameras, controller, policy server, or SDK."""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from threading import RLock
from time import perf_counter
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw

from jog_capture_v2.jog_bin import JogBin
from pinexp.design import require

from .kinematics import DemoBackend, Planner

_CODES = Path(__file__).resolve().parents[1]
_FORMAT = "front_capture_simulation_v1"
_TARGET = np.array([4., 2., 8.])  # synthetic fixture degrees, 5 mm / degree


class _DemoBin(JogBin):
    def details(self, folder, *, deleted=False):
        data = self._read(Path(folder), deleted)
        require(data.get("format") == _FORMAT and data.get("synthetic") is True
                and data.get("status") == "saved" and data.get("end_s") is not None,
                "只可移动已结束的离线演练")
        return data


def _view(name, state):
    """Three sketches of one fixed target. There is no contact simulation."""
    t = DemoBackend().fk(state[:7])
    xyz = np.asarray(state[:3])
    gap = 9 + min(90, state[7] * .22)
    image = Image.new("RGB", (640, 360), "#102338")
    draw = ImageDraw.Draw(image)
    for x in range(0, 640, 40):
        draw.line((x, 0, x, 360), fill="#1c3349")
    for y in range(0, 360, 40):
        draw.line((0, y, 640, y), fill="#1c3349")
    draw.text((18, 18), "SIM   /   " + name.upper(), fill="#bfe0ed")
    if name == "hand":
        v = t[:3, :3].T @ (_TARGET - xyz)
        x, y = 320, 180
        px, py = x + 26*v[0], y - 26*v[1]
        radius = np.clip(46 - 2*v[2], 12, 64)
        depth = Image.new("I", image.size, 350)
        z = ImageDraw.Draw(depth)
        distance = int(np.clip(160 + 5*v[2], 1, 349))
    else:
        sign = 1 if name == "left" else -1
        px, py = 320 + sign*60, 150
        x = px + sign*18*(xyz[2]-_TARGET[2]) + 4*(xyz[0]-_TARGET[0])
        y = py - 18*(xyz[1]-_TARGET[1])
        radius = 28
    ring = (px-radius, py-radius, px+radius, py+radius)
    draw.line((px+radius, py, px+radius+70, py), fill="#e39f47", width=13)
    draw.ellipse(ring, outline="#ffbd62", width=10)
    if name == "hand":
        z.line((px+radius, py, px+radius+70, py), fill=distance, width=13)
        z.ellipse(ring, outline=distance, width=10)
    for sign in (-1, 1):
        f = x + sign*(gap+10)
        jaw = [f-11, y-17, f+11, y+160]
        draw.rounded_rectangle(jaw, radius=6, fill="#57728d", outline="#baeada", width=3)
        draw.line((f, y-11, f, y+24), fill="#6ed4c0", width=14)
        if name == "hand":
            z.rounded_rectangle(jaw, radius=6, fill=160)
    draw.line((x-7, y, x+7, y), fill="#d4e0e8", width=2)
    draw.line((x, y-7, x, y+7), fill="#d4e0e8", width=2)
    rgb = np.array(image)
    return (rgb, np.array(depth, dtype=np.uint16)) if name == "hand" else rgb


class Simulation:
    """Single-use stand-in. Only an explicit mark creates an archive folder."""
    simulated = True
    motion = True
    mode = "离线演练"
    max_speed = 100

    def __init__(self, root=None):
        now = datetime.now().astimezone()
        raw = (_CODES/"work"/"sim"/now.strftime("%Y%m%d-front-assisted")/"raw"
               if root is None else Path(root))
        if raw.name != "raw":
            raw = raw/"raw"
        self._bin = _DemoBin(raw, simulated=True)
        self.folder = self._bin.raw / (now.strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8])
        config = _CODES.parent / "pi05_deploy/configs/deployment.json.example"
        self.settings = json.loads(config.read_text(encoding="utf-8"))
        self.settings["execution"]["motion_thresholds_enabled"] = True
        self.backend = DemoBackend()
        self.geometry = dict(synthetic=True, axes_verified=False, axes=np.eye(3).tolist(),
                             max_speed=self.max_speed, max_translation_mm=50)
        self.planner = Planner(self.backend, self.geometry["axes"], self.settings["execution"])
        self._state = np.zeros(56)
        self._state[7] = 1
        self._state[15] = -1.
        self._state[28] = .1
        self._state[44] = 5.
        self._lock = RLock()
        self._seq = 0
        self._idle_since = perf_counter()
        self._idle_seq = self._grip_idle_since = 1
        self._recent = deque(maxlen=32)
        self._record = None
        self._opened = now.isoformat()
        self._closed = False

    def open(self):
        require(not self._closed, "演练已结束")

    def latest(self):
        with self._lock:
            require(not self._closed, "演练已结束")
            stamp = perf_counter()
            # One synthetic packet per read. Preserve intervening preview
            # polls for the endpoint tracker without inventing missing samples.
            self._seq += 1
            row = dict(time_s=stamp, seq=self._seq, state=self._state.tolist(),
                       packet_code=0, force_coordinate=0, online_code=0, system=0,
                       dof_state=2, dof_error=0, arm_mode=0, arm_errors={"err_len": 0, "err": []},
                       joint_errors=[0]*7, joint_enabled=[True]*7, synthetic=True,
                       grip_idle_since=self._grip_idle_since)
            self._recent.append(row)
            guard = dict(idle_since_s=self._idle_since, idle_seq=self._idle_seq, trips=0,
                         time_s=stamp, seq=self._seq, writer_failed=False,
                         tracking_failed=False, last_reason=None, force_seq=None,
                         recent=deepcopy(list(self._recent)))
            return dict(guard=guard, **guard["recent"][-1])

    def capture(self):
        row = self.latest()
        state = row["state"]
        hand, depth = _view("hand", state)
        return dict(hand=hand, left=_view("left", state), right=_view("right", state),
                    depth=depth, times=dict.fromkeys(("hand", "left", "right"), row["time_s"]),
                    row=row, scale=.001, depth_stamp=None)

    def mark(self, reset_batch):
        with self._lock:
            require(self._record is None and not self._closed, "演练不能重复标记")
            require(isinstance(reset_batch, str) and reset_batch.strip(), "请指定复位批次")
            self._bin._check_dir(self.folder.parent)
            self.folder.mkdir(parents=True, exist_ok=False)
            stamp = perf_counter()
            record = dict(format=_FORMAT, synthetic=True, eligible_for_rl=False, autonomous=False,
                          opened_at=self._opened, trial_id=self.folder.name, start_s=stamp,
                          reset_batch=reset_batch, status="recording", end_s=None)
            with (self.folder/"record.json").open("x", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)
            self._record = record
            return stamp

    def infer(self, packet):
        # Deliberate offset: the operator can practise taking over, inspecting
        # a short suggestion and choosing an independent translation.
        current = np.asarray(packet["row"]["state"], dtype=float)
        actions = np.zeros((50, 13), dtype=np.float32)
        actions[:, :8] = current[:8]
        fraction = np.arange(1, 51)[:, None] / 50
        delta = np.clip(_TARGET + [-1., 1., -1.] - current[:3], -3., 3.)
        actions[:, :3] += delta * fraction
        actions[:, 7] += min(60., max(0., 210. - current[7])) * fraction[:, 0]
        return actions

    def _changed(self):
        self._idle_since = perf_counter()
        self._idle_seq = self._seq + 1

    def canfd(self, q):
        with self._lock:
            require(not self._closed and self._record is not None, "请先标记演练")
            if not np.array_equal(self._state[:7], q):
                self._state[:7] = q
                self._changed()
        return 0

    def movej(self, q, speed):
        return self.canfd(q)

    def grip(self, target):
        with self._lock:
            require(not self._closed and self._record is not None, "请先标记演练")
            if self._state[7] != target:
                self._state[7] = target
                self._changed()
                self._grip_idle_since = self._idle_seq
        return 0

    def halt(self):
        return 0

    def inspect_idle(self):
        return self.latest()["state"][:7]

    def close(self):
        with self._lock:
            if not self._closed and self._record is not None:
                self._record.update(status="saved", end_s=perf_counter())
                path = self.folder / "record.json"
                tmp = path.with_suffix(".pending")
                with tmp.open("x", encoding="utf-8") as f:
                    json.dump(self._record, f, ensure_ascii=False, indent=2)
                tmp.replace(path)
            self._closed = True
        return 0

    def discard(self, folder):
        return self._bin.discard(Path(folder))

    def restore(self, deleted):
        return self._bin.restore(Path(deleted))
