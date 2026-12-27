"""Offline identity and replay invariants. No real model, device, or network use."""
import json
from pathlib import Path
import tempfile
import unittest
import sys
from argparse import Namespace
from unittest.mock import Mock, patch

import numpy as np

import run_client
from client.policy_client import encode
from client.settings import load_settings, validate_hardware_config
from cloud import replay_offline as replay
from cloud.check_archive import audit
from cloud.serve_pi05 import file_sha256, load_warmup, make_metadata, validate_manifest
from shared.checkpoints import CHECKPOINTS, DEFAULT_STEP, selected_checkpoint
from shared.contract import ROOT, validate_metadata


def metadata(step):
    return make_metadata(selected_checkpoint(step).identity())


class Checkpoints(unittest.TestCase):
    def test_config_and_unsupported_steps(self):
        config = load_settings(ROOT / "configs/deployment.json")
        self.assertEqual(DEFAULT_STEP, 135000)
        # A deployment operator may explicitly select either approved version.
        self.assertIn(config["policy"]["checkpoint_step"], CHECKPOINTS)
        for value in (135000.0, "30000", True, 0, None, 27000):
            with self.assertRaises(ValueError):
                selected_checkpoint(value)
        config["confirmations"]["autodl_inference"] = False
        with self.assertRaisesRegex(ValueError, "autodl_inference"):
            validate_hardware_config(config, motion=True)

    def test_cross_version_connection_rejected_before_sending(self):
        for step in CHECKPOINTS:
            for remote in CHECKPOINTS:
                config = load_settings(ROOT / "configs/deployment.json")
                config["policy"]["checkpoint_step"] = step
                client = run_client.client_for(config)
                fake = Mock()
                fake.recv.return_value = encode(metadata(remote))
                with patch("websockets.sync.client.connect", return_value=fake):
                    if step == remote:
                        self.assertEqual(client.connect()["checkpoint_step"], step)
                        client.close()
                    else:
                        with self.assertRaisesRegex(ValueError, "checkpoint_step"):
                            client.connect()
                        with self.assertRaises(RuntimeError):
                            client.infer({})
                        fake.send.assert_not_called()
                fake.close.assert_called_once()

    def test_invalid_hash_fields_and_missing_identity_rejected(self):
        for step in CHECKPOINTS:
            for field in selected_checkpoint(step).identity():
                bad = metadata(step)
                bad[field] = "0" * 64
                with self.assertRaises(ValueError):
                    validate_metadata(bad, step)
                del bad[field]
                with self.assertRaises(ValueError):
                    validate_metadata(bad, step)

    def test_manifests_and_steps_match_local_archives_when_present(self):
        for step, selected in CHECKPOINTS.items():
            archives = list(ROOT.parent.glob(f"rm75_pi05_final_{step}_*"))
            if not archives:
                self.skipTest("Archives are optional for isolated unit tests")
            archive, = archives
            download = json.loads((archive / "download_manifest.json").read_text(encoding="utf-8"))
            group, = [g for g in download["groups"] if g["label"] == "model"]
            self.assertEqual(group["source_root"], str(selected.path_in(Path(download["remote_root"]))))
            self.assertEqual(selected.manifest_sha256, download["checkpoint_manifest_sha256"])
            files = [archive / d / ".rm75_checkpoint.json" for d in ("files/model", ".partial/model")]
            manifest = next((f for f in files if f.exists()), None)
            if manifest is None:
                self.skipTest("Manifest not yet transferred")
            self.assertEqual(validate_manifest(manifest, step)["step"], step)
            wrong, = set(CHECKPOINTS) - {step}
            with self.assertRaisesRegex(ValueError, "SHA256"):
                validate_manifest(manifest, wrong)
            with self.assertRaisesRegex(ValueError, "Download manifest"):
                audit(archive, wrong)

    def test_untrusted_manifest_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".rm75_checkpoint.json"
            path.write_text('{"status": "complete", "step": 135000}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                validate_manifest(path, 135000)

    def test_partial_archive_cannot_claim_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            selected = selected_checkpoint(DEFAULT_STEP)
            record = dict(step=DEFAULT_STEP, experiment=selected.experiment,
                          checkpoint_manifest_sha256=selected.manifest_sha256, groups=[
                              dict(label="model", files=[
                                  dict(path=".rm75_checkpoint.json", sha256=selected.manifest_sha256)])])
            (Path(tmp) / "download_manifest.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertEqual(audit(Path(tmp), DEFAULT_STEP)["status"], "awaiting_checkpoint_manifest")


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "linux", "Linux GPU lock")
    def test_fake_end_to_end_without_service(self):
        fake = Mock()
        fake.infer.return_value = {"actions": np.zeros((50, 13), dtype=np.float32)}
        fake_torch = Mock()
        fake_torch.__version__ = "test-only"
        fake_torch.cuda.get_device_name.return_value = "fake"
        with tempfile.TemporaryDirectory() as tmp:
            selected = selected_checkpoint(DEFAULT_STEP)
            project = Path(tmp)
            selected.path_in(project).mkdir(parents=True)
            args = Namespace(project_root=project, checkpoint_step=DEFAULT_STEP,
                             observation=ROOT / "fixtures/replay_224.npz", out=project / "results",
                             seed=1, requests=2)
            with (patch.object(replay.server, "assert_project"),
                  patch.object(replay.server, "validate_checkpoint", return_value=selected.identity()),
                  patch.object(replay.server, "load_policy", return_value=fake),
                  patch.dict(sys.modules, {"torch": fake_torch})):
                result = replay.replay(args)
                self.assertEqual(result["robot_commands_sent"], 0)
                self.assertEqual(result["action_shape"], [2, 50, 13])
                self.assertEqual(fake.infer.call_count, 4)
                self.assertEqual(replay.read_result(args.out)[0]["gpu"], "fake")
                with self.assertRaises(FileExistsError):
                    replay.replay(args)

    def test_fixed_sampling_and_mismatch_detection(self):
        obs = load_warmup(ROOT / "fixtures/replay_224.npz")

        class Fake:
            def infer(self, value, noise=None):
                actions = np.zeros((50, 13), np.float32)
                if noise is not None:
                    actions[:, :8] = noise[:, :8]
                return {"actions": actions}

        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for i, (step, seed) in enumerate([(30000, 1), (135000, 1), (135000, 2)]):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                actions, noise, elapsed = replay.predict(Fake(), obs, 3, seed, lambda: None)
                self.assertEqual(len(elapsed), 3)
                path = folder / "predictions.npz"
                np.savez_compressed(path, actions=actions, noise=noise)
                report = dict(metadata=metadata(step), status="offline_gpu_replay", robot_commands_sent=0,
                              requests=3, predictions_sha256=file_sha256(path), median_ms=0,
                              observation_sha256=file_sha256(ROOT / "fixtures/replay_224.npz"))
                (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
                runs.append(folder)
            stats = replay.compare(runs[0], runs[1])
            self.assertEqual(stats["steps"], [30000, 135000])
            self.assertEqual(stats["mean_absolute_joint_difference_deg"], [0] * 7)
            with self.assertRaisesRegex(ValueError, "noise"):
                replay.compare(runs[0], runs[2])
            (runs[1] / "predictions.npz").write_bytes(b"induced corruption")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                replay.compare(runs[0], runs[1])
