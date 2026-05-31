"""Reference-domain similarity metrics.

Owned by: Person C.
See WORKLOAD.md Section 3.3 step 1.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from .structure import MetricResult

CLIP_I_REF_MODEL = "openai/clip-vit-large-patch14"
OPEN_CLIP_MODEL = "ViT-L-14"
OPEN_CLIP_PRETRAINED = "openai"
CLIP_I_REF_BATCH_SIZE = 32
DINOV2_REF_MODEL = "facebook/dinov2-base"
DINOV2_REF_BATCH_SIZE = 32


def clip_i_ref(
    output_video: Path,
    source_video: Path,
    reference_image: Path,
) -> MetricResult:
    """Mean cosine similarity between CLIP-L image embeddings of every
    output frame and the reference image."""
    _ = source_video
    if not output_video.exists():
        raise FileNotFoundError(f"Output video not found: {output_video}")
    if not reference_image.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image}")

    device = _default_device()
    backend, processor, model = _load_clip_model(CLIP_I_REF_MODEL, device)
    reference_embedding = _encode_images(
        [_load_rgb_image(reference_image)],
        backend,
        processor,
        model,
        device,
    )

    per_frame: list[float] = []
    frame_batch = []
    for frame in _iter_video_frames(output_video):
        frame_batch.append(_frame_to_image(frame))
        if len(frame_batch) == CLIP_I_REF_BATCH_SIZE:
            per_frame.extend(
                _cosine_scores(frame_batch, reference_embedding, backend, processor, model, device)
            )
            frame_batch.clear()

    if frame_batch:
        per_frame.extend(
            _cosine_scores(frame_batch, reference_embedding, backend, processor, model, device)
        )

    if not per_frame:
        raise ValueError(f"No decodable frames found in output video: {output_video}")

    return MetricResult(
        value=float(sum(per_frame) / len(per_frame)),
        per_frame=per_frame,
        sub_metric="clip_i_ref",
        notes=(
            f"model={CLIP_I_REF_MODEL}; backend={backend}; "
            f"n_frames={len(per_frame)}; device={device}"
        ),
    )


def dinov2_ref(
    output_video: Path,
    source_video: Path,
    reference_image: Path,
) -> MetricResult:
    """Same as clip_i_ref but with DINOv2-base embeddings.

    DINOv2 is more reliable for "domain look" than text-aligned CLIP.
    """
    _ = source_video
    if not output_video.exists():
        raise FileNotFoundError(f"Output video not found: {output_video}")
    if not reference_image.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image}")

    device = _default_device()
    processor, model = _load_dinov2_model(DINOV2_REF_MODEL, device)
    reference_embedding = _encode_dinov2_images(
        [_load_rgb_image(reference_image)],
        processor,
        model,
        device,
    )

    per_frame: list[float] = []
    frame_batch = []
    for frame in _iter_video_frames(output_video):
        frame_batch.append(_frame_to_image(frame))
        if len(frame_batch) == DINOV2_REF_BATCH_SIZE:
            per_frame.extend(_dinov2_cosine_scores(frame_batch, reference_embedding, processor, model, device))
            frame_batch.clear()

    if frame_batch:
        per_frame.extend(_dinov2_cosine_scores(frame_batch, reference_embedding, processor, model, device))

    if not per_frame:
        raise ValueError(f"No decodable frames found in output video: {output_video}")

    return MetricResult(
        value=float(sum(per_frame) / len(per_frame)),
        per_frame=per_frame,
        sub_metric="dinov2_ref",
        notes=f"model={DINOV2_REF_MODEL}; n_frames={len(per_frame)}; device={device}",
    )


def _default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=4)
def _load_clip_model(model_name: str, device: str):
    try:
        from transformers import CLIPImageProcessor, CLIPModel
    except ImportError as transformers_error:  # pragma: no cover - depends on local env setup
        return _load_open_clip_model(device, transformers_error)

    processor = CLIPImageProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.eval().to(device)
    return "transformers", processor, model


def _load_open_clip_model(device: str, transformers_error: ImportError):
    try:
        import open_clip
    except ImportError as exc:  # pragma: no cover - depends on local env setup
        raise ImportError(
            "clip_i_ref requires either transformers CLIP support or open_clip_torch. "
            f"Run `uv sync` from the project root. open_clip import error: {exc}"
        ) from transformers_error

    model, _, preprocess = open_clip.create_model_and_transforms(
        OPEN_CLIP_MODEL,
        pretrained=OPEN_CLIP_PRETRAINED,
        device=device,
    )
    model.eval()
    return "open_clip", preprocess, model


@lru_cache(maxsize=2)
def _load_dinov2_model(model_name: str, device: str):
    try:
        from transformers import AutoImageProcessor, AutoModel
    except ImportError as exc:  # pragma: no cover - depends on local env setup
        raise ImportError(
            "dinov2_ref requires transformers. Run `uv sync` from the project root."
        ) from exc

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval().to(device)
    return processor, model


def _encode_images(images, backend: str, processor, model, device: str):
    import torch
    import torch.nn.functional as F

    if backend == "transformers":
        inputs = processor(images=images, return_tensors="pt")
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.inference_mode():
            features = model.get_image_features(**inputs)
    else:
        inputs = torch.stack([processor(image) for image in images], dim=0).to(device)
        with torch.inference_mode():
            features = model.encode_image(inputs)
    return F.normalize(features.float(), dim=-1)


def _cosine_scores(
    images,
    reference_embedding,
    backend: str,
    processor,
    model,
    device: str,
) -> list[float]:
    embeddings = _encode_images(images, backend, processor, model, device)
    scores = embeddings @ reference_embedding.T
    return [float(score) for score in scores.squeeze(1).detach().cpu().tolist()]


def _encode_dinov2_images(images, processor, model, device: str):
    import torch
    import torch.nn.functional as F

    inputs = processor(images=images, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    features = getattr(outputs, "pooler_output", None)
    if features is None:
        features = outputs.last_hidden_state[:, 0]
    return F.normalize(features.float(), dim=-1)


def _dinov2_cosine_scores(images, reference_embedding, processor, model, device: str) -> list[float]:
    embeddings = _encode_dinov2_images(images, processor, model, device)
    scores = embeddings @ reference_embedding.T
    return [float(score) for score in scores.squeeze(1).detach().cpu().tolist()]


def _load_rgb_image(image_path: Path):
    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on local env setup
        raise ImportError("clip_i_ref requires Pillow. Run `uv sync` from the project root.") from exc

    with Image.open(image_path) as image:
        return image.convert("RGB")


def _frame_to_image(frame):
    from PIL import Image

    return Image.fromarray(_as_rgb_uint8(frame)).convert("RGB")


def _iter_video_frames(video_path: Path):
    try:
        import imageio.v2 as imageio
    except ImportError as exc:  # pragma: no cover - depends on local env setup
        raise ImportError("clip_i_ref requires imageio[ffmpeg]. Run `uv sync`.") from exc

    reader = imageio.get_reader(str(video_path))
    try:
        yield from reader
    finally:
        reader.close()


def _as_rgb_uint8(frame):
    import numpy as np

    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA video frame, got shape {frame.shape}")
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return frame
