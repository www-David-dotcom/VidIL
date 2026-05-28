"""Per-frame ControlNet + IP-Adapter baseline.

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

SD 1.5 + ControlNet (softedge + depth) + IP-Adapter, run independently on
every frame. No temporal model — exposes the flicker problem that
motivates Person B's student.
"""

from __future__ import annotations

from pathlib import Path

from ...contracts import METHOD_BASELINE_PERFRAME, OutputSidecar


def run_perframe_cn_ipa(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
) -> OutputSidecar:
    """Per-frame SD 1.5 + ControlNet + IP-Adapter (no temporal)."""
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 2. "
        "Use StableDiffusionControlNetPipeline with softedge + depth + IPA."
    )
