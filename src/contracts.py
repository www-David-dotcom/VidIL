"""The three handoff contracts shared by Persons A, B, C.

Every module that produces or consumes one of these artifacts MUST import
the types and helpers from this file. Do not redefine these schemas
elsewhere — drift between producer and consumer is the single biggest risk
to parallel development.

The three contracts:

1. STRUCTURE STACK            S(x_t)  — produced by src.structure.stack
                                       consumed by src.teacher.pipeline,
                                                   src.student.train,
                                                   src.student.inference

2. TRAINING TRIPLET           (S, flow, R, alpha, target)
                                     — produced by src.teacher.data_factory
                                       consumed by src.student.train

3. OUTPUT VIDEO + SIDECAR     output.mp4 + output.json
                                     — produced by every method
                                       consumed by src.eval.*
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TypedDict

import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"
OUTPUTS_ROOT = REPO_ROOT / "outputs"
WEIGHTS_ROOT = REPO_ROOT / "weights"

REFERENCES_DIR = DATA_ROOT / "references"
SOURCE_VIDEOS_DIR = DATA_ROOT / "source_videos"
STRUCTURES_DIR = DATA_ROOT / "structures"
TRIPLETS_DIR = DATA_ROOT / "training_triplets"
EVAL_PAIRS_FILE = DATA_ROOT / "eval_pairs.json"


# ---------------------------------------------------------------------------
# Contract 1: per-frame structure stack S(x_t)
# ---------------------------------------------------------------------------
#
# Producer: src.structure.stack.build_structure_stack
# Consumers: src.teacher.pipeline, src.student.{train,inference}
#
# A (T, 5, H, W) float32 tensor in [0, 1]. Channel order is FIXED.
# Channel 4 (landmark heatmap) is an OPTIONAL, face-conditional cue: it is
# all-zeros unless a face is detected at confidence >= 0.7, so the schema is
# well defined on non-face clips (animals, scenes) — see WORKLOAD.md §3.1 step 2.

STRUCTURE_CHANNELS: tuple[str, ...] = (
    "subject_mask",        # ch 0 — SAM 2 union of foreground subjects (any subject)
    "edges",               # ch 1 — Canny + HED combined
    "depth",               # ch 2 — DPT depth, normalized to [0, 1]
    "low_freq_luminance",  # ch 3 — Gaussian-blurred grayscale
    "landmark_heatmap",    # ch 4 — optional MediaPipe face landmarks; ZEROS if no face
)
N_STRUCTURE_CHANNELS = len(STRUCTURE_CHANNELS)


def structure_path(clip_id: str, root: Path = STRUCTURES_DIR) -> Path:
    """Canonical on-disk path for a clip's structure tensor."""
    return root / f"{clip_id}.pt"


def assert_structure_tensor(s: torch.Tensor) -> None:
    """Validate a structure tensor against Contract 1. Raises on violation."""
    if s.ndim != 4:
        raise ValueError(f"structure tensor must be 4D (T,C,H,W); got {s.shape}")
    if s.shape[1] != N_STRUCTURE_CHANNELS:
        raise ValueError(
            f"structure tensor channel dim must be {N_STRUCTURE_CHANNELS} "
            f"(see STRUCTURE_CHANNELS); got {s.shape[1]}"
        )
    if s.dtype != torch.float32:
        raise ValueError(f"structure tensor dtype must be float32; got {s.dtype}")
    if torch.is_floating_point(s):
        s_min, s_max = float(s.min()), float(s.max())
        if s_min < -1e-4 or s_max > 1.0 + 1e-4:
            raise ValueError(
                f"structure tensor values must be in [0,1]; got [{s_min}, {s_max}]"
            )


# ---------------------------------------------------------------------------
# Contract 2: training triplet
# ---------------------------------------------------------------------------
#
# Producer: src.teacher.data_factory
# Consumer: src.student.train (via webdataset DataLoader)
#
# On disk: webdataset shards `data/training_triplets/shard-{i:06d}.tar`.
# Each sample in a shard is keyed by clip_id with extensions:
#   {key}.structure.pt    — (T, 5, H, W) tensor; Contract 1
#   {key}.reference.jpg   — RGB JPEG, 1024x1024
#   {key}.alpha.txt       — one float in [0, 1]
#   {key}.target.mp4      — H.264, 24 fps, 16 frames @ 512x512
#   {key}.flow.pt         — (T-1, 2, H, W) forward flow, dx/dy in pixels

TRIPLET_FRAMES = 16
TRIPLET_REFERENCE_SIZE = 1024
TRIPLET_TARGET_SIZE = 512
TRIPLET_FPS = 24
FLOW_CHANNELS = 2


def assert_flow_tensor(flow: torch.Tensor, n_frames: int | None = None) -> None:
    """Validate a forward-flow tensor used by Contract 2."""
    if flow.ndim != 4:
        raise ValueError(f"flow tensor must be 4D (T-1,2,H,W); got {flow.shape}")
    if flow.shape[1] != FLOW_CHANNELS:
        raise ValueError(f"flow tensor channel dim must be 2 (dx, dy); got {flow.shape[1]}")
    if n_frames is not None and flow.shape[0] != n_frames - 1:
        raise ValueError(
            f"flow tensor time dim must be n_frames-1={n_frames - 1}; got {flow.shape[0]}"
        )
    if flow.dtype != torch.float32:
        raise ValueError(f"flow tensor dtype must be float32; got {flow.dtype}")
    if not torch.isfinite(flow).all():
        raise ValueError("flow tensor must contain only finite values")


class TripletSample(TypedDict):
    """Deserialized training-triplet sample. The shape your DataLoader yields."""

    clip_id: str
    structure: torch.Tensor   # (T, 5, H, W) float32 in [0, 1]
    reference: torch.Tensor   # (3, 1024, 1024) float32 in [0, 1]
    alpha: float              # in [0, 1]
    target: torch.Tensor      # (T, 3, 512, 512) float32 in [0, 1]
    flow: torch.Tensor        # (T-1, 2, 512, 512) float32 forward flow


def triplet_shard_path(index: int, root: Path = TRIPLETS_DIR) -> Path:
    """Canonical on-disk path for a webdataset shard."""
    return root / f"shard-{index:06d}.tar"


# ---------------------------------------------------------------------------
# Contract 3: output video + sidecar JSON
# ---------------------------------------------------------------------------
#
# Producers: src.teacher.pipeline, src.student.inference, src.eval.baselines.*
# Consumer:  src.eval.* (metrics, run_grid, human_study)
#
# Layout:
#   outputs/{method}/{eval_pair_id}.mp4
#   outputs/{method}/{eval_pair_id}.json   (sidecar — OutputSidecar)
#
# `method` is one of {"teacher", "student",
#                     "baseline_adain", "baseline_perframe_cn_ipa",
#                     "baseline_anyv2v_qrm", "baseline_teacher_only"}.


@dataclass
class OutputSidecar:
    """Sidecar JSON that travels with every generated output.mp4."""

    eval_pair_id: str
    method: str
    alpha: float
    source_video_path: str
    reference_image_path: str
    prompt: str
    seed: int
    n_frames: int
    fps: int
    resolution: int
    elapsed_seconds: float
    ablation_axis: str = ""        # e.g. "alpha=0.4" or "temporal=fixed_seed"
    notes: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> "OutputSidecar":
        return cls(**json.loads(text))


def output_paths(
    method: str,
    eval_pair_id: str,
    root: Path = OUTPUTS_ROOT,
) -> tuple[Path, Path]:
    """Return (video_path, sidecar_path) for an output."""
    base = root / method / eval_pair_id
    return base.with_suffix(".mp4"), base.with_suffix(".json")


# ---------------------------------------------------------------------------
# Method-name enum (string constants to avoid typos)
# ---------------------------------------------------------------------------

METHOD_TEACHER = "teacher"
METHOD_STUDENT = "student"
METHOD_BASELINE_ADAIN = "baseline_adain"
METHOD_BASELINE_PERFRAME = "baseline_perframe_cn_ipa"
METHOD_BASELINE_ANYV2V = "baseline_anyv2v_qrm"
METHOD_BASELINE_TEACHER_ONLY = "baseline_teacher_only"

ALL_METHODS = (
    METHOD_TEACHER,
    METHOD_STUDENT,
    METHOD_BASELINE_ADAIN,
    METHOD_BASELINE_PERFRAME,
    METHOD_BASELINE_ANYV2V,
    METHOD_BASELINE_TEACHER_ONLY,
)
