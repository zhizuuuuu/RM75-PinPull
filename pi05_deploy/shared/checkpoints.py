"""Exact RM75 checkpoint identities. Shared by the Windows client and Linux server."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


DEFAULT_STEP = 135000
MODEL_BYTES = 7473091464
NORMS_SHA256 = "18e97af32d17bf830d6db2ea69c41d590aa1fb293ac16031fa79a3a6460a0a57"


@dataclass(frozen=True)
class Checkpoint:
    step: int
    experiment: str
    model_sha256: str
    manifest_sha256: str

    def path_in(self, project: Path) -> Path:
        return project / "checkpoints/pi05_rm75_multitask" / self.experiment / str(self.step)

    def identity(self) -> dict:
        return {
            "checkpoint_step": self.step,
            "checkpoint_model_sha256": self.model_sha256,
            "checkpoint_manifest_sha256": self.manifest_sha256,
            "normalization_sha256": NORMS_SHA256,
        }


# Anchored to the two archived download manifests. Never choose an identity
# from the server's response, a mutable path, or the latest file on disk.
CHECKPOINTS = {
    135000: Checkpoint(
        135000, "rm75_four_tasks_sft_b64_to135k_save27k_20261209",
        "58899046fa38433198a0e290abee6eaa05435a7051da280af55b0382e4e341b7",
        "f828788a583c88266a11648aa64383487f1bd79984b34ad8b855197ccab59747",
    ),
    30000: Checkpoint(
        30000, "rm75_four_tasks_sft_b32_20261128",
        "5d745d7a4c2263935296e2d451c69d57dfabd6b8aaf1ab80d1cd1076bfc96257",
        "ad39c52bd7e23cba39191b3d8111e4f763c7bd9c74efea211e49783177a8995e",
    ),
}


def selected_checkpoint(step: int) -> Checkpoint:
    if type(step) is not int or step not in CHECKPOINTS:
        raise ValueError(f"Unsupported checkpoint_step {step!r}. Choose from {tuple(CHECKPOINTS)}")
    return CHECKPOINTS[step]
