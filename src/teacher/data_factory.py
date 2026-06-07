"""Distributed data factory — produces training triplets.

Owned by: Person A.
See WORKLOAD.md §3.1 step 6.

Driven by `scripts/launch_data_factory.sh` as a SLURM array job. Each shard is
self-contained, so Person B's training loop can stream new shards as they land.

CLI:
    python -m src.teacher.data_factory \
        --shard-index $SLURM_ARRAY_TASK_ID \
        --total-shards 48 \
        --output-dir data/training_triplets
"""

from __future__ import annotations

import argparse
import io
from itertools import product
from pathlib import Path

import torch
import yaml

from ..contracts import (
    REFERENCES_DIR,
    SOURCE_VIDEOS_DIR,
    TRIPLET_FRAMES,
    assert_flow_tensor,
    triplet_shard_path,
)
from ..flow import estimate_flow
from ..io_util import read_video_frames, write_video_frames
from ..structure.stack import build_structure_stack
from .pipeline import run_teacher

DEFAULT_ALPHAS = (0.2, 0.4, 0.6, 0.8)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def shard_jobs(jobs: list, shard_index: int, total_shards: int) -> list:
    """This worker's interleaved slice of the global job list."""
    return jobs[shard_index::total_shards]


def passes_quality_gates(
    dino_similarity: float,
    silhouette_iou: float,
    tau_ref: float = 0.5,
    tau_struct: float = 0.3,
) -> bool:
    """Keep a triplet only if it clears BOTH the reference and structure gates."""
    return dino_similarity > tau_ref and silhouette_iou > tau_struct


def _mask_iou(a: torch.Tensor, b: torch.Tensor, threshold: float = 0.5) -> float:
    """Mean per-frame IoU of two ``(T, H, W)`` masks (both-empty frames score 1)."""
    a_bin = a > threshold
    b_bin = b > threshold
    inter = (a_bin & b_bin).flatten(1).sum(dim=1).float()
    union = (a_bin | b_bin).flatten(1).sum(dim=1).float()
    iou = torch.where(union > 0, inter / union, torch.ones_like(union))
    return float(iou.mean())


def _first_n_frames(frames: torch.Tensor, n_frames: int) -> torch.Tensor:
    if frames.shape[0] < n_frames:
        raise ValueError(f"Need at least {n_frames} frames for a training triplet; got {frames.shape[0]}")
    return frames[:n_frames].contiguous()


def _default_prompt(reference_path: Path) -> str:
    return f"a {Path(reference_path).stem.replace('_', ' ')} scene"


def _load_yaml(config_path: Path | None) -> dict:
    path = Path(config_path) if config_path is not None else Path("configs/teacher.yaml")
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _enumerate_source_clips(root: Path = SOURCE_VIDEOS_DIR) -> list[Path]:
    return sorted(Path(root).rglob("*.mp4")) if Path(root).exists() else []


def _enumerate_references(root: Path = REFERENCES_DIR) -> list[Path]:
    if not Path(root).exists():
        return []
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def _torch_bytes(tensor: torch.Tensor) -> bytes:
    buffer = io.BytesIO()
    torch.save(tensor.cpu().to(torch.float32), buffer)
    return buffer.getvalue()


def _encode_sample(clip_id, structure, flow, reference_path, alpha, target_path) -> dict:
    """Encode one webdataset sample matching Contract 2."""
    return {
        "__key__": clip_id,
        "structure.pt": _torch_bytes(structure),
        "flow.pt": _torch_bytes(flow),
        "reference.jpg": Path(reference_path).read_bytes(),
        "alpha.txt": f"{float(alpha)}",
        "target.mp4": Path(target_path).read_bytes(),
    }


def _dinov2_similarity(frames: torch.Tensor, reference: torch.Tensor) -> float:
    """Mean cosine similarity between DINOv2 embeddings of frames and reference."""
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval()

    def embed(images: torch.Tensor) -> torch.Tensor:
        inputs = processor(images=list(images), return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0]  # CLS token
        return F.normalize(out, dim=-1)

    ref_embed = embed(reference.unsqueeze(0))
    frame_embeds = embed(frames)
    return float((frame_embeds @ ref_embed.T).mean())


def _quality_metrics(target_path: Path, structure: torch.Tensor, reference_path: Path):
    """(DINOv2 reference similarity, silhouette IoU vs source) for a teacher output."""
    from ..io_util import read_image, read_video_frames
    from ..structure.silhouette import subject_mask_from_frames

    frames = read_video_frames(target_path)
    dino_similarity = _dinov2_similarity(frames, read_image(reference_path))
    output_mask = subject_mask_from_frames(frames)
    return dino_similarity, _mask_iou(output_mask, structure[:, 0])


def run_shard(
    shard_index: int,
    total_shards: int,
    output_dir: Path,
    config_path: Path | None = None,
) -> Path:
    """Generate this worker's slice of training triplets into one webdataset shard."""
    import webdataset as wds

    cfg = _load_yaml(config_path)
    resolution = int(cfg.get("generation", {}).get("resolution", 512))
    flow_model = str(cfg.get("temporal", {}).get("flow_model", "raft_large"))
    device = str(cfg.get("device", "cuda"))

    jobs = list(product(_enumerate_source_clips(), _enumerate_references(), DEFAULT_ALPHAS))
    my_jobs = shard_jobs(jobs, shard_index, total_shards)

    output_dir = Path(output_dir)
    staging = output_dir / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    shard_path = triplet_shard_path(shard_index, root=output_dir)

    with wds.TarWriter(str(shard_path)) as writer:
        for clip, reference, alpha in my_jobs:
            # No dots in the key: webdataset splits key/extension at the first dot.
            clip_id = f"{Path(clip).stem}__{Path(reference).stem}__a{round(alpha * 100):03d}"
            structure = build_structure_stack(clip, resolution=resolution, device=device)
            source_frames = _first_n_frames(read_video_frames(clip, resolution=resolution), TRIPLET_FRAMES)
            structure = _first_n_frames(structure, TRIPLET_FRAMES)
            flow = estimate_flow(source_frames, model=flow_model, device=device)
            assert_flow_tensor(flow, n_frames=structure.shape[0])
            target_path = staging / f"{clip_id}.mp4"
            full_target_path = staging / f"{clip_id}.full.mp4"
            run_teacher(clip, reference, _default_prompt(reference), alpha, full_target_path,
                        config_path=config_path)
            teacher_frames = _first_n_frames(read_video_frames(full_target_path, resolution=resolution), TRIPLET_FRAMES)
            write_video_frames(teacher_frames, target_path, fps=int(cfg.get("generation", {}).get("fps", 24)))
            dino_similarity, iou = _quality_metrics(target_path, structure, reference)
            if passes_quality_gates(dino_similarity, iou):
                writer.write(_encode_sample(clip_id, structure, flow, reference, alpha, target_path))
            target_path.unlink(missing_ok=True)
            full_target_path.unlink(missing_ok=True)
            full_target_path.with_suffix(".json").unlink(missing_ok=True)
    return shard_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-index", type=int, required=True)
    p.add_argument("--total-shards", type=int, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("data/training_triplets"))
    p.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    args = p.parse_args()
    run_shard(args.shard_index, args.total_shards, args.output_dir, args.config)


if __name__ == "__main__":
    main()
