"""Subject silhouette masks — channel 0 of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

Pipeline:
    Grounding DINO on frame 0 ("person . animal . prominent object")
        -> bounding boxes
    SAM 2 video predictor seeded by those boxes
        -> temporally consistent masks for the whole video
    Union the per-subject masks per frame
        -> single (T, H, W) binary mask

Grounding DINO runs via ``transformers``; SAM 2 is source-installed (see
``scripts/install_extras.sh``). Both are imported lazily. ``_union_masks`` is
pure and runs anywhere.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from inspect import signature
from pathlib import Path

import torch

from ..io_util import read_video_frames, resolve_device

DEFAULT_PROMPTS = ["person", "animal", "prominent object"]


def _union_masks(masks: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Union per-subject masks over dim 0.

    Args:
        masks: ``(K, ...)`` probability or binary masks for K subjects.
        threshold: binarization threshold.

    Returns:
        ``masks.shape[1:]`` float32 tensor in {0, 1}; all-zeros if K == 0.
    """
    if masks.shape[0] == 0:
        return torch.zeros(masks.shape[1:], dtype=torch.float32)
    return (masks > threshold).any(dim=0).to(torch.float32)


def _grounding_dino_boxes(frame_rgb_uint8, prompts: list[str], device: torch.device, log: Callable[[str], None] | None = None):
    """Frame-0 bounding boxes (xyxy, px) from Grounding DINO via transformers."""
    if log:
        log("silhouette: importing/loading Grounding DINO processor/model")
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    from ..contracts import WEIGHTS_ROOT

    model_id = "IDEA-Research/grounding-dino-base"
    local = WEIGHTS_ROOT / "grounding-dino-base"
    source = str(local) if local.exists() else model_id
    if log:
        log(f"silhouette: Grounding DINO source={source}; device={device}")

    processor = AutoProcessor.from_pretrained(source)

    image = Image.fromarray(frame_rgb_uint8)
    caption = ". ".join(p.strip(" .") for p in prompts) + "."

    def run_grounding_dino(run_device: torch.device):
        if log:
            log(f"silhouette: loading Grounding DINO on {run_device}")
        model = AutoModelForZeroShotObjectDetection.from_pretrained(source).to(run_device).eval()
        inputs = processor(images=image, text=caption, return_tensors="pt").to(run_device)
        if log:
            log(f"silhouette: running Grounding DINO prompt={caption!r} on {run_device}")
        with torch.no_grad():
            outputs = model(**inputs)
        return outputs, inputs

    try:
        outputs, inputs = run_grounding_dino(device)
    except RuntimeError as exc:
        message = str(exc)
        retryable_cuda_error = device.type == "cuda" and (
            "CUDNN_STATUS_NOT_INITIALIZED" in message
            or "CUDA out of memory" in message
            or "cuDNN" in message
        )
        if not retryable_cuda_error:
            raise
        if log:
            log(f"silhouette: Grounding DINO CUDA/cuDNN failed ({message}); retrying on CPU")
        torch.cuda.empty_cache()
        outputs, inputs = run_grounding_dino(torch.device("cpu"))

    H, W = frame_rgb_uint8.shape[0], frame_rgb_uint8.shape[1]
    postprocess_kwargs = {
        "outputs": outputs,
        "input_ids": inputs.input_ids,
        "text_threshold": 0.3,
        "target_sizes": [(H, W)],
    }
    threshold_name = (
        "box_threshold"
        if "box_threshold" in signature(processor.post_process_grounded_object_detection).parameters
        else "threshold"
    )
    postprocess_kwargs[threshold_name] = 0.4
    results = processor.post_process_grounded_object_detection(**postprocess_kwargs)
    boxes = results[0]["boxes"].detach().cpu()
    if log:
        log(f"silhouette: Grounding DINO found {boxes.shape[0]} boxes")
    return boxes  # (N, 4) xyxy in pixels


def _sam2_video_masks(
    frames: torch.Tensor, boxes: torch.Tensor, device: torch.device, log: Callable[[str], None] | None = None
):
    """Propagate SAM 2 masks from frame-0 boxes -> ``(K, T, H, W)`` bool masks."""
    if log:
        log("silhouette: importing/loading SAM2 video predictor")
    import imageio.v2 as imageio
    try:
        from sam2.build_sam import build_sam2_video_predictor
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "SAM2 is required for subject-mask extraction. Install source extras with: "
            "bash scripts/install_extras.sh"
        ) from exc

    from ..contracts import WEIGHTS_ROOT

    cfg = "sam2_hiera_b+.yaml"
    ckpt_path = WEIGHTS_ROOT / "sam2" / "sam2_hiera_base_plus.pt"
    if not ckpt_path.exists():
        legacy_ckpt_path = WEIGHTS_ROOT / "sam2_hiera_base_plus.pt"
        ckpt_path = legacy_ckpt_path if legacy_ckpt_path.exists() else ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"SAM2 checkpoint not found at {ckpt_path}. Expected the download script to place it under "
            f"{WEIGHTS_ROOT / 'sam2' / 'sam2_hiera_base_plus.pt'}."
        )
    ckpt = str(ckpt_path)
    T, _, H, W = frames.shape
    arr = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()

    def run_sam2(run_device: torch.device) -> torch.Tensor:
        if log:
            log(f"silhouette: SAM2 cfg={cfg}, ckpt={ckpt}, device={run_device}")
        predictor = build_sam2_video_predictor(cfg, ckpt, device=str(run_device))
        with tempfile.TemporaryDirectory() as tmp:
            if log:
                log(f"silhouette: writing {T} temporary frames for SAM2")
            for t in range(T):
                imageio.imwrite(Path(tmp) / f"{t:05d}.jpg", arr[t])
            if log:
                log("silhouette: initializing SAM2 video state")
            state = predictor.init_state(video_path=tmp)
            for obj_id, box in enumerate(boxes.tolist()):
                if log:
                    log(f"silhouette: adding SAM2 box obj_id={obj_id}, box={[round(x, 1) for x in box]}")
                predictor.add_new_points_or_box(state, frame_idx=0, obj_id=obj_id, box=box)

            masks = torch.zeros(len(boxes), T, H, W, dtype=torch.bool)
            if log:
                log(f"silhouette: propagating SAM2 masks for {len(boxes)} object(s), {T} frame(s)")
            for frame_idx, _obj_ids, mask_logits in predictor.propagate_in_video(state):
                masks[:, frame_idx] = (mask_logits[:, 0] > 0.0).cpu()
                if log and (frame_idx == 0 or frame_idx == T - 1 or (frame_idx + 1) % 16 == 0):
                    log(f"silhouette: SAM2 propagated frame {frame_idx + 1}/{T}")
        return masks

    try:
        masks = run_sam2(device)
    except RuntimeError as exc:
        message = str(exc)
        retryable_cuda_error = device.type == "cuda" and (
            "CUDNN_STATUS_NOT_INITIALIZED" in message
            or "CUDA out of memory" in message
            or "cuDNN" in message
        )
        if not retryable_cuda_error:
            raise
        if log:
            log(f"silhouette: SAM2 CUDA/cuDNN failed ({message}); retrying on CPU")
        torch.cuda.empty_cache()
        masks = run_sam2(torch.device("cpu"))

    if log:
        log(f"silhouette: SAM2 masks shape={tuple(masks.shape)}")
    return masks


def subject_mask_from_frames(
    frames: torch.Tensor,
    prompts: list[str] | None = None,
    device: str = "cuda",
    log: Callable[[str], None] | None = None,
) -> torch.Tensor:
    """Union-of-subjects mask for ``(T,3,H,W)`` frames -> ``(T, H, W)`` in {0, 1}."""
    prompts = prompts or DEFAULT_PROMPTS
    dev = resolve_device(device)
    T, _, H, W = frames.shape

    if log:
        log(f"silhouette: input frames shape={tuple(frames.shape)}, prompts={prompts}, resolved device={dev}")
    boxes = _grounding_dino_boxes(
        (frames[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy(),
        prompts,
        dev,
        log,
    )
    if boxes.shape[0] == 0:
        if log:
            log("silhouette: no boxes found; returning all-zero mask")
        return torch.zeros(T, H, W, dtype=torch.float32)
    per_subject = _sam2_video_masks(frames, boxes, dev, log)  # (K, T, H, W)
    if log:
        log("silhouette: unioning per-subject masks")
    return _union_masks(per_subject)


def extract_subject_mask(
    video_path: Path,
    resolution: int = 512,
    prompts: list[str] | None = None,
    device: str = "cuda",
) -> torch.Tensor:
    """Per-frame union-of-subjects mask. Returns ``(T, H, W)`` float32 in {0, 1}."""
    return subject_mask_from_frames(read_video_frames(video_path, resolution), prompts, device)
