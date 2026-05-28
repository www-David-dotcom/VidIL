"""Reference-domain similarity metrics.

Owned by: Person C.
See WORKLOAD.md §3.3 step 1.
"""

from __future__ import annotations

from pathlib import Path

from .structure import MetricResult


def clip_i_ref(
    output_video: Path,
    source_video: Path,
    reference_image: Path,
) -> MetricResult:
    """Mean cosine similarity between CLIP-L image embeddings of every
    output frame and the reference image."""
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 1. "
        "Use openai/clip-vit-large-patch14."
    )


def dinov2_ref(
    output_video: Path,
    source_video: Path,
    reference_image: Path,
) -> MetricResult:
    """Same as clip_i_ref but with DINOv2-base embeddings.

    DINOv2 is more reliable for "domain look" than text-aligned CLIP.
    """
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 1. "
        "Use facebook/dinov2-base."
    )
