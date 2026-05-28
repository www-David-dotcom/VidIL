"""AdaIN baseline — per-frame neural style transfer.

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

Sanity floor. No hidden structure, no temporal model — produces obviously
inferior outputs that confirm the eval pipeline is working.
"""

from __future__ import annotations

from pathlib import Path

from ...contracts import METHOD_BASELINE_ADAIN, OutputSidecar


def run_adain(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
) -> OutputSidecar:
    """Per-frame AdaIN style transfer (Huang & Belongie 2017)."""
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 2. "
        "Use xunhuang1995/AdaIN-style pretrained or kornia.augmentation.AdaIN."
    )
