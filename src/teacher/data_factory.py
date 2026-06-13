"""Distributed data factory — produces training triplets.

Owned by: Person A.
See WORKLOAD.md §3.1 step 6.

Driven by `scripts/launch_data_factory.sh` (no SLURM): run one shard per job and
launch many jobs in parallel, one per --shard-index, via your cluster's job
submitter. Each shard is self-contained, so Person B's training loop can stream
new shards as they land.

CLI:
    python -m src.teacher.data_factory \
        --shard-index 0 \
        --total-shards 48 \
        --output-dir data/training_triplets
"""

from __future__ import annotations

import argparse
import io
import os
import time
from collections.abc import Callable
from itertools import product
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import yaml
from tqdm import tqdm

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


def _log_stage(shard_index: int, clip_id: str, stage: str, started_at: float | None = None) -> float:
    now = time.time()
    if started_at is None:
        print(f"[shard {shard_index:06d}] {clip_id}: {stage}", flush=True)
    else:
        print(f"[shard {shard_index:06d}] {clip_id}: {stage} ({now - started_at:.1f}s)", flush=True)
    return now


def _cuda_summary() -> str:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
    if not torch.cuda.is_available():
        return f"pid={os.getpid()}; CUDA_VISIBLE_DEVICES={visible}; cuda_available=False; running on CPU"
    current = torch.cuda.current_device()
    return (
        f"pid={os.getpid()}; CUDA_VISIBLE_DEVICES={visible}; cuda_available=True; "
        f"current_device={current}; device_name={torch.cuda.get_device_name(current)!r}; "
        f"device_count={torch.cuda.device_count()}"
    )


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


def _dinov2_similarity(
    frames: torch.Tensor, reference: torch.Tensor, log: Callable[[str], None] | None = None
) -> float:
    """Mean cosine similarity between DINOv2 embeddings of frames and reference."""
    if log:
        log("quality: importing/loading DINOv2 processor/model for reference similarity")
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").eval()

    def embed(images: torch.Tensor) -> torch.Tensor:
        inputs = processor(images=list(images), return_tensors="pt")
        with torch.no_grad():
            out = model(**inputs).last_hidden_state[:, 0]  # CLS token
        return F.normalize(out, dim=-1)

    if log:
        log(f"quality: embedding {frames.shape[0]} generated frame(s) and 1 reference image with DINOv2")
    ref_embed = embed(reference.unsqueeze(0))
    frame_embeds = embed(frames)
    return float((frame_embeds @ ref_embed.T).mean())


def _quality_metrics(
    target_path: Path,
    structure: torch.Tensor,
    reference_path: Path,
    log: Callable[[str], None] | None = None,
):
    """(DINOv2 reference similarity, silhouette IoU vs source) for a teacher output."""
    from ..io_util import read_image, read_video_frames
    from ..structure.silhouette import subject_mask_from_frames

    if log:
        log(f"quality: reading generated target video {target_path}")
    frames = read_video_frames(target_path)
    if log:
        log(f"quality: target frames shape={tuple(frames.shape)}")
    dino_similarity = _dinov2_similarity(frames, read_image(reference_path), log)
    if log:
        log("quality: extracting subject mask from generated target for silhouette IoU")
    output_mask = subject_mask_from_frames(frames, log=log)
    if log:
        log("quality: computing silhouette IoU against source structure channel 0")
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
    flow_batch_size = int(cfg.get("temporal", {}).get("flow_batch_size", 16))
    depth_batch_size = int(cfg.get("structure", {}).get("depth_batch_size", 8))
    device = str(cfg.get("device", "cuda"))
    print(f"[data_factory] starting shard_index={shard_index}, total_shards={total_shards}", flush=True)
    print(
        f"[data_factory] config={config_path}; resolution={resolution}; flow_model={flow_model}; "
        f"flow_batch_size={flow_batch_size}; depth_batch_size={depth_batch_size}; requested_device={device}",
        flush=True,
    )
    print(f"[data_factory] {_cuda_summary()}", flush=True)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "configs/teacher.yaml requests CUDA, but torch.cuda.is_available() is false. "
            "This run would silently fall back to CPU in lower-level helpers and be extremely slow. "
            "Run on a GPU node/session or change the config device intentionally."
        )

    source_clips = _enumerate_source_clips()
    references = _enumerate_references()
    jobs = list(product(source_clips, references, DEFAULT_ALPHAS))
    my_jobs = shard_jobs(jobs, shard_index, total_shards)
    print(
        f"[data_factory] sources={len(source_clips)}, references={len(references)}, "
        f"alphas={len(DEFAULT_ALPHAS)}, total_jobs={len(jobs)}, shard_jobs={len(my_jobs)}",
        flush=True,
    )

    output_dir = Path(output_dir)
    staging = output_dir / "_staging"
    staging.mkdir(parents=True, exist_ok=True)
    shard_path = triplet_shard_path(shard_index, root=output_dir)

    with wds.TarWriter(str(shard_path)) as writer:
        progress = tqdm(my_jobs, desc=f"data_factory shard {shard_index:06d}", unit="sample")
        kept = 0
        failed = 0
        for clip, reference, alpha in progress:
            # No dots in the key: webdataset splits key/extension at the first dot.
            clip_id = f"{Path(clip).stem}__{Path(reference).stem}__a{round(alpha * 100):03d}"
            target_path = staging / f"{clip_id}.mp4"
            full_target_path = staging / f"{clip_id}.full.mp4"
            try:
                def sample_log(message: str, *, sample_clip_id: str = clip_id) -> None:
                    _log_stage(shard_index, sample_clip_id, message)

                sample_start = _log_stage(shard_index, clip_id, "start")
                _log_stage(shard_index, clip_id, f"source={clip}; reference={reference}; alpha={alpha}")
                stage_start = _log_stage(shard_index, clip_id, "building structure stack")
                structure = build_structure_stack(
                    clip,
                    resolution=resolution,
                    device=device,
                    log=sample_log,
                    max_frames=TRIPLET_FRAMES,
                    depth_batch_size=depth_batch_size,
                )
                stage_start = _log_stage(shard_index, clip_id, "structure stack done", stage_start)

                stage_start = _log_stage(shard_index, clip_id, "reading source frames")
                source_frames = _first_n_frames(read_video_frames(clip, resolution=resolution), TRIPLET_FRAMES)
                structure = _first_n_frames(structure, TRIPLET_FRAMES)
                stage_start = _log_stage(shard_index, clip_id, "source frames done", stage_start)

                stage_start = _log_stage(shard_index, clip_id, f"estimating flow ({flow_model})")
                flow = estimate_flow(source_frames, model=flow_model, device=device, batch_size=flow_batch_size)
                assert_flow_tensor(flow, n_frames=structure.shape[0])
                stage_start = _log_stage(shard_index, clip_id, "flow done", stage_start)

                stage_start = _log_stage(shard_index, clip_id, "running teacher")
                run_teacher(
                    clip,
                    reference,
                    _default_prompt(reference),
                    alpha,
                    full_target_path,
                    config_path=config_path,
                    max_frames=TRIPLET_FRAMES,
                )
                stage_start = _log_stage(shard_index, clip_id, "teacher done", stage_start)

                stage_start = _log_stage(shard_index, clip_id, "trimming/writing target")
                teacher_frames = _first_n_frames(
                    read_video_frames(full_target_path, resolution=resolution), TRIPLET_FRAMES
                )
                write_video_frames(teacher_frames, target_path, fps=int(cfg.get("generation", {}).get("fps", 24)))
                stage_start = _log_stage(shard_index, clip_id, "target written", stage_start)

                stage_start = _log_stage(shard_index, clip_id, "computing quality metrics")
                dino_similarity, iou = _quality_metrics(target_path, structure, reference, log=sample_log)
                _log_stage(
                    shard_index,
                    clip_id,
                    f"quality metrics done: dinov2={dino_similarity:.3f}, iou={iou:.3f}",
                    stage_start,
                )

                if passes_quality_gates(dino_similarity, iou):
                    stage_start = _log_stage(shard_index, clip_id, "writing shard sample")
                    writer.write(_encode_sample(clip_id, structure, flow, reference, alpha, target_path))
                    kept += 1
                    _log_stage(shard_index, clip_id, "sample kept", stage_start)
                else:
                    _log_stage(shard_index, clip_id, "sample rejected by quality gates")
                _log_stage(shard_index, clip_id, "sample complete", sample_start)
            except Exception:
                failed += 1
                raise
            finally:
                target_path.unlink(missing_ok=True)
                full_target_path.unlink(missing_ok=True)
                full_target_path.with_suffix(".json").unlink(missing_ok=True)
                progress.set_postfix(kept=kept, failed=failed)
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
