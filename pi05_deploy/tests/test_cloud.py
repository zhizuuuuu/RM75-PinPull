"""Offline checks for server identity, input validation, and delta handling."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np


DEPLOY = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pi05_cloud_serve", DEPLOY / "cloud/serve_pi05.py")
cloud = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cloud)


def observation():
    state = np.zeros(56, dtype=np.float32)
    state[:7] = [10, 20, 30, 40, 50, 60, 70]
    state[7] = 100
    return {"observation.state": state,
            **{key: np.full((224, 224, 3), 42, np.uint8) for key in cloud.CAMERA_KEYS},
            "prompt": cloud.TASK_PROMPTS["pull_out_lu"]}


class FakePolicy:
    def __init__(self):
        self.calls = []

    def infer(self, value):
        self.calls.append(value)
        actions = np.zeros((50, 13), dtype=np.float32)
        actions[:, :8] = value["observation.state"][:8]
        actions[:, :7] += 0.25
        return {"actions": actions}


class CloudContractTests(unittest.TestCase):
    def test_decoded_actions_are_not_added_to_state_twice(self):
        policy = FakePolicy()
        result = cloud.ContractPolicy(policy).infer({**observation(), "request_id": "request-42"})
        self.assertEqual(result["request_id"], "request-42")
        np.testing.assert_allclose(result["actions"][0, :7], [10.25, 20.25, 30.25, 40.25, 50.25, 60.25, 70.25])
        self.assertNotIn("request_id", policy.calls[0])

    def test_old_lingbot_input_and_reset_never_reach_model(self):
        policy = FakePolicy()
        wrapper = cloud.ContractPolicy(policy)
        with self.assertRaises(ValueError):
            wrapper.infer({"reset": True, "robo_name": "rm75"})
        value = observation()
        value["observation.state"] = np.zeros(13)
        with self.assertRaisesRegex(ValueError, "56"):
            wrapper.infer({**value, "request_id": 1})
        self.assertFalse(policy.calls)

    def test_unknown_task_nonfinite_and_active_reserved_channel_rejected(self):
        for field, change in (("prompt", "new task"), ("observation.state", np.full(56, np.nan))):
            value = observation()
            value[field] = change
            with self.assertRaises(ValueError):
                cloud.validate_observation(value)
        value = observation()
        value["observation.state"][8] = 1
        with self.assertRaisesRegex(ValueError, "discarded"):
            cloud.validate_observation(value)

    def test_bad_wire_action_shape_and_reserved_noise_rejected(self):
        with self.assertRaises(ValueError):
            cloud.validate_actions(np.zeros((50, 32)))
        actions = np.zeros((50, 13))
        actions[1, 8] = 0.1
        with self.assertRaises(ValueError):
            cloud.validate_actions(actions)

    def test_warmup_archive_has_no_pickle_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recorded.npz"
            np.savez(path, **observation())
            loaded = cloud.load_warmup(path)
            self.assertEqual(loaded["prompt"], cloud.TASK_PROMPTS["pull_out_lu"])
            bad = observation()
            bad["prompt"] = np.asarray("invalid", dtype=object)
            np.savez(path, **bad)
            with self.assertRaises(ValueError):
                cloud.load_warmup(path)

    def test_hash_cache_is_invalidated_by_a_changed_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path, cache = Path(directory) / "model", Path(directory) / "cache.json"
            path.write_bytes(b"selected-model")
            expected = cloud.file_sha256(path)
            self.assertEqual(cloud.verified_hash(path, expected, cache), "full_sha256")
            self.assertEqual(cloud.verified_hash(path, expected, cache), "cached_full_sha256")
            path.write_bytes(b"modified-model")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                cloud.verified_hash(path, expected, cache)

    def test_metadata_exposes_absolute_wire_semantics(self):
        metadata = cloud.make_metadata({"checkpoint_model_sha256": cloud.MODEL_SHA256})
        self.assertEqual(metadata["wire_action_representation"], "absolute_joint_degrees")
        self.assertEqual(metadata["raw_state_dim"], 56)
        self.assertEqual(metadata["task_prompts"], cloud.TASK_PROMPTS)
        self.assertEqual(metadata["checkpoint_step"], 135000)


@unittest.skipUnless(sys.platform == "linux" and hasattr(os, "pidfd_open"), "Linux manager")
class CloudManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cloud = self.root / "cloud"
        self.cloud.mkdir()
        self.runtime = self.root / "runtime"
        shutil.copyfile(DEPLOY / "cloud/manage_server.sh", self.cloud / "manage_server.sh")
        (self.root / "shared").mkdir()
        for name in ("checkpoints.py", "__init__.py"):
            shutil.copyfile(DEPLOY / "shared" / name, self.root / "shared" / name)
        # This fake process only sleeps: it imports no model or hardware driver.
        (self.cloud / "serve_pi05.py").write_text("import time\ntime.sleep(60)\n", encoding="utf-8")
        self.observation = self.root / "recorded.npz"
        self.observation.write_bytes(b"manager-test-only")

    def tearDown(self):
        self.manage("stop")
        self.temporary.cleanup()

    def manage(self, command, *args):
        return subprocess.run(["bash", str(self.cloud / "manage_server.sh"), command,
                               "--runtime-dir", str(self.runtime), *args],
                              env={**os.environ, "PI05_PYTHON": sys.executable}, capture_output=True,
                              text=True, timeout=20, check=False)

    def test_detached_lifecycle_and_duplicate_start(self):
        arguments = ("--project-root", str(self.root), "--checkpoint", str(self.root),
                     "--port", "8000", "--warmup-observation", str(self.observation))
        started = self.manage("start", *arguments)
        self.assertEqual(started.returncode, 0, started.stderr)
        self.assertTrue(json.loads(self.manage("status").stdout)["running"])
        duplicate = self.manage("start", *arguments)
        self.assertNotEqual(duplicate.returncode, 0)
        stopped = self.manage("stop")
        self.assertEqual(stopped.returncode, 0, stopped.stderr)
        self.assertFalse(json.loads(self.manage("status").stdout)["running"])

    def test_checkpoint_selection_uses_project_and_explicit_version(self):
        from shared.checkpoints import CHECKPOINTS
        for step, selected in CHECKPOINTS.items():
            with self.subTest(step=step):
                checkpoint = selected.path_in(self.root)
                checkpoint.mkdir(parents=True)
                extra = [] if step == 135000 else ["--checkpoint-step", str(step)]
                started = self.manage("start", "--project-root", str(self.root),
                                      "--port", "8000", "--warmup-observation", str(self.observation), *extra)
                self.assertEqual(started.returncode, 0, started.stderr)
                proc = json.loads(started.stdout)["process"]
                self.assertEqual(proc["checkpoint_step"], step)
                self.assertEqual(proc["checkpoint"], str(checkpoint))
                argv = (Path("/proc") / str(proc["pid"]) / "cmdline").read_bytes().decode().split("\0")
                self.assertEqual(argv[argv.index("--checkpoint-step") + 1], str(step))
                self.assertEqual(self.manage("stop").returncode, 0)

    @unittest.skipUnless(sys.platform == "linux" and os.uname().machine == "x86_64" and
                         Path("/usr/include/x86_64-linux-gnu/asm/unistd_64.h").exists(),
                         "Linux x86-64 UAPI required")
    def test_stop_with_conda_missing_python_pidfd_open(self):
        started = self.manage("start", "--project-root", str(self.root), "--checkpoint", str(self.root),
                              "--port", "8000", "--warmup-observation", str(self.observation))
        self.assertEqual(started.returncode, 0, started.stderr)
        script = self.cloud / "manage_server.sh"
        original = script.read_text()
        try:
            # Patch only the throwaway test manager, not the supervised sleep process.
            script.write_text(original.replace("def open_pidfd(pid):",
                              "del os.pidfd_open\ndef open_pidfd(pid):"))
            stopped = self.manage("stop")
            self.assertEqual(stopped.returncode, 0, stopped.stderr)
            self.assertIn("server stopped", stopped.stdout)
            self.assertFalse(json.loads(self.manage("status").stdout)["running"])
        finally:
            script.write_text(original)

    def test_foreign_process_is_not_signalled(self):
        foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            self.runtime.mkdir()
            (self.runtime / "process.json").write_text(json.dumps({
                "pid": foreign.pid, "start_ticks": -1, "instance_id": "wrong",
                "script": str(self.cloud / "serve_pi05.py")}), encoding="utf-8")
            stopped = self.manage("stop")
            self.assertEqual(stopped.returncode, 0, stopped.stderr)
            self.assertIsNone(foreign.poll())
        finally:
            foreign.terminate()
            foreign.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
