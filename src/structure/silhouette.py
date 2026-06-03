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


def _grounding_dino_boxes(frame_rgb_uint8, prompts: list[str], device: torch.device):
    """Frame-0 bounding boxes (xyxy, px) from Grounding DINO via transformers."""
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    from ..contracts import WEIGHTS_ROOT

    model_id = "IDEA-Research/grounding-dino-base"
    local = WEIGHTS_ROOT / "grounding-dino-base"
    source = str(local) if local.exists() else model_id

    processor = AutoProcessor.from_pretrained(source)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(source).to(device).eval()

    image = Image.fromarray(frame_rgb_uint8)
    caption = ". ".join(p.strip(" .") for p in prompts) + "."
    inputs = processor(images=image, text=caption, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    H, W = frame_rgb_uint8.shape[0], frame_rgb_uint8.shape[1]
    results = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, box_threshold=0.4, text_threshold=0.3, target_sizes=[(H, W)]
    )
    return results[0]["boxes"].detach().cpu()  # (N, 4) xyxy in pixels


def _sam2_video_masks(frames: torch.Tensor, boxes: torch.Tensor, device: torch.device):
    """Propagate SAM 2 masks from frame-0 boxes -> ``(K, T, H, W)`` bool masks."""
    import imageio.v2 as imageio
    from sam2.build_sam import build_sam2_video_predictor

    from ..contracts import WEIGHTS_ROOT

    cfg = "sam2_hiera_b+.yaml"
    ckpt = str(WEIGHTS_ROOT / "sam2_hiera_base_plus.pt")
    predictor = build_sam2_video_predictor(cfg, ckpt, device=str(device))

    T, _, H, W = frames.shape
    arr = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    with tempfile.TemporaryDirectory() as tmp:
        for t in range(T):
            imageio.imwrite(Path(tmp) / f"{t:05d}.jpg", arr[t])
        state = predictor.init_state(video_path=tmp)
        for obj_id, box in enumerate(boxes.tolist()):
            predictor.add_new_points_or_box(state, frame_idx=0, obj_id=obj_id, box=box)

        masks = torch.zeros(len(boxes), T, H, W, dtype=torch.bool)
        for frame_idx, _obj_ids, mask_logits in predictor.propagate_in_video(state):
            masks[:, frame_idx] = (mask_logits[:, 0] > 0.0).cpu()
    return masks


def subject_mask_from_frames(
    frames: torch.Tensor,
    prompts: list[str] | None = None,
    device: str = "cuda",
) -> torch.Tensor:
    """Union-of-subjects mask for ``(T,3,H,W)`` frames -> ``(T, H, W)`` in {0, 1}."""
    prompts = prompts or DEFAULT_PROMPTS
    dev = resolve_device(device)
    T, _, H, W = frames.shape

    boxes = _grounding_dino_boxes(
        (frames[0].clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy(),
        prompts,
        dev,
    )
    if boxes.shape[0] == 0:
        return torch.zeros(T, H, W, dtype=torch.float32)
    per_subject = _sam2_video_masks(frames, boxes, dev)  # (K, T, H, W)
    return _union_masks(per_subject)


def extract_subject_mask(
    video_path: Path,
    resolution: int = 512,
    prompts: list[str] | None = None,
    device: str = "cuda",
) -> torch.Tensor:
    """Per-frame union-of-subjects mask. Returns ``(T, H, W)`` float32 in {0, 1}."""
    return subject_mask_from_frames(read_video_frames(video_path, resolution), prompts, device)
