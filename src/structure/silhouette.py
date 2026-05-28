"""Subject silhouette masks — channel 0 of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

Pipeline:
    Grounding DINO on frame 0 ("person . animal . prominent object")
        -> bounding boxes
    SAM 2 video predictor seeded by those boxes
        -> temporally consistent masks for the whole video
    Union the masks per frame
        -> single (T, H, W) binary mask
"""

from __future__ import annotations

from pathlib import Path

import torch


def extract_subject_mask(
    video_path: Path,
    resolution: int = 512,
    prompts: list[str] | None = None,
    device: str = "cuda",
) -> torch.Tensor:
    """Extract per-frame union-of-subjects mask.

    Args:
        video_path: source video.
        resolution: output H = W.
        prompts: Grounding DINO prompts. Default: ["person", "animal",
            "prominent object"].

    Returns:
        Tensor of shape (T, H, W), float32 in {0, 1}.
    """
    if prompts is None:
        prompts = ["person", "animal", "prominent object"]
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 2. "
        "Use Grounding DINO -> SAM 2 video predictor."
    )
