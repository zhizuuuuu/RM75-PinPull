"""Exercise the candidate controller in a clean directory with no robot modules."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pinexp.rl_bridge.boundary import Boundary

CODES = Path(__file__).resolve().parents[1]


def candidate(folder):
    """Copy only pinned pure controller dependencies into a new temporary tree."""
    manifest = json.loads((CODES/"work/offline/20261222-04-field-kit/templates/sources.json").read_text())
    for path in ["configs/deployment.json", "shared/__init__.py", "shared/clock.py",
                 *("client/"+n+".py" for n in ("__init__", "execution", "control_timing",
                                              "coordinated", "feedback_capture", "gripper_schedule",
                                              "joint_alignment", "joint_feedback"))]:
        src = "pi05_deploy/"+path
        data = (CODES.parent/src).read_bytes()
        if sha256(data).hexdigest() != manifest[src]:
            raise ValueError("pinned source changed "+src)
        dest = folder/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    patch = CODES/"pinexp/rl_bridge/execution.patch"
    subprocess.run(["patch", "-s", "--batch", "--fuzz=0", "-p1", "-i", str(patch)],
                   cwd=folder, check=True)
    return sha256((folder/"client/execution.py").read_bytes()).hexdigest()


def exercise():
    """Subprocess only. Run both arm and gripper workers against RAM objects."""
    import numpy as np
    from client.execution import ExecutionController, ExecutionFault
    from client.feedback_capture import CommandTrace
    from shared import clock
    from pinexp.rl_bridge.closure import verify_handoff
    from pinexp.rl_bridge.runtime import run
    from tests.test_bridge_runtime import ToyPort, inputs

    class Rig:
        def __init__(self, force):
            self.force = force
            self.raw = np.zeros(56)
            self.raw[7] = 1
            self.rows, self.sent, self.stops = [], [], []
            self.state_buffer = self
            t = clock.monotonic()
            for i in range(14, 0, -1):
                self.append(t-i*.01)

        def append(self, t):
            status = 3 if self.force and self.sent == [101, 1] else 2
            row = SimpleNamespace(sequence=len(self.rows)+1, received_at_s=t,
                                  raw_state=self.raw.copy(), arm_mode=0, grip_idle_since=len(self.sent)+1,
                                  plus_status=SimpleNamespace(dof_state=status, dof_error=0,
                                                              online_code=0, system=0))
            self.rows.append(row)
            return row

        def get_state(self, **kwargs):
            return self.append(clock.monotonic())

        def recent(self):
            return self.rows[-32:]

        def history(self):
            return self.rows[:]

        def command_joints(self, target):
            self.raw[:7] = target

        def command_gripper(self, target):
            self.raw[7] = round(target)
            self.sent.append(round(target))
            return self.sent[-1]

        def stop_arm(self, mode):
            self.stops.append(mode)

    cfg = json.loads(Path("configs/deployment.json").read_text())["execution"]
    cfg.update(execute_steps=50)
    summary = []
    for force in (False, True):
        rig, trace, logs, early = Rig(force), CommandTrace(), [], []
        boundary = Boundary(episode_id="coupled", synthetic=True, min_open_counts=40, min_close_counts=30, max_gap_s=.05)
        c = ExecutionController(rig, rig, cfg, logs.append, boundary=boundary, command_trace=trace,
                                synchronized_probe=True, retire_stopped_observation=True,
                                merge_one_count=True)
        c.start()
        try:
            snap = c.freeze_for_observation()
            actions = np.zeros((50,13))
            actions[:,0] = np.arange(1,51)*.01
            actions[:,7] = [101,101,1,1]+[201]*46
            try:
                result = c.execute_chunk(actions, snap, clock.monotonic(),
                                         on_endpoint=lambda *x: early.append(x))
            except ExecutionFault as exc:
                assert force and "force stop" in str(exc), str(exc)
                assert not boundary.finished
            else:
                assert not force and result["executed_steps"] == 3 and not early
                assert result["approach_cut"]["confirmed_request"]
                proof = boundary.proof(c, visual_s=clock.monotonic(), closure_ref="toy/video",
                                       at_target=True, assisted=False, controller_ready_ref="toy/idle")
                point = verify_handoff(proof)
                try:
                    boundary.proof(c, visual_s=clock.monotonic(), closure_ref="toy/video",
                                   at_target=True, assisted=False, controller_ready_ref="toy/idle")
                except ValueError as exc:
                    assert "consumed" in str(exc)
                else:
                    raise AssertionError("handoff reused")
                assert point["closure_s"] < point["ready_s"]
                try:
                    c.freeze_for_observation()
                except ExecutionFault:
                    pass
                else:
                    raise AssertionError("new SFT observation accepted after closure")
                # Reuse the very same feedback in the high-level transaction.
                port = ToyPort("coupled")
                at = point["ready_s"]
                port.now = at+.01
                opening = port.opening
                opening.update(proof=proof, cutoff_s=at+.005)
                opening["guard"]["at_s"] = at
                for k in ("grip", "constraint"):
                    opening["observation"][k]["at_s"] = at
                for ch, signal in opening["signals"].items():
                    signal.update(first_s=snap.received_at_s, last_s=at,
                                  first_index=snap.sequence, last_index=rig.rows[-1].sequence)
                opts = inputs(port)
                opts["deadline_s"] = at+6
                row = run("coupled.jsonl", **opts)
                assert row["execution"]["actual"] == "advance"
        finally:
            c.stop()
        maximum = max(float(q[0]) for _,_,q in trace.rows)
        assert maximum == .03 and rig.sent == [101,1] and not early
        assert rig.stops == (["slow_stop"] if force else [])
        summary.append(dict(force=force, sent=rig.sent, planned=50, cut=boundary.cut,
                            received_joint_calls=len(trace.rows), max_first_joint=maximum,
                            stop=rig.stops, endpoint_predictions=len(early),
                            high_level_calls=0 if force else len(port.commands)))
    assert "client.robot_io" not in sys.modules
    print(json.dumps(summary))


def isolated():
    with TemporaryDirectory() as d:
        folder = Path(d)
        version = candidate(folder)
        out = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())],
                             cwd=d, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, timeout=20)
        if out.returncode:
            raise AssertionError(out.stdout)
        return dict(controller_sha256=version, synthetic=True, results=json.loads(out.stdout))


class CandidateTests(unittest.TestCase):
    def test_isolated_worker_loops(self):
        self.assertEqual(len(isolated()["results"]), 2)

    def test_cross_block_peak_and_ambiguous_edge(self):
        from dataclasses import make_dataclass
        Plan = make_dataclass("Plan", ["waypoint_ticks", "joints_deg", "duration_s"])
        Grip = make_dataclass("Grip", ["steps"])

        def sync(targets):
            n = len(targets)
            return SimpleNamespace(snapshot=SimpleNamespace(sequence=1), grip_actual=1,
                cfg=SimpleNamespace(command_hz=100), plan=Plan(range(1,n+1),range(n+1), n/100),
                grip=Grip([SimpleNamespace(target=t, key=True, send=True) for t in targets]),
                grip_results=[dict(actual=101)], endpoint_feedback=True)

        b = Boundary(episode_id="coupled", synthetic=True, min_open_counts=40, min_close_counts=30, max_gap_s=.05)
        first = sync([1,101,101])
        self.assertEqual(b.limit(first), 3)
        b.completed(first, {})
        self.assertIsNone(b.cut)
        last = sync([80,50,50,30])
        self.assertEqual(b.limit(last), 4)
        self.assertFalse(b.cut["final_candidate"])
        with self.assertRaisesRegex(ValueError, "retired"):
            b.limit(last)


if __name__ == "__main__":
    sys.path[:0] = [str(Path.cwd()), str(CODES)]
    exercise()
