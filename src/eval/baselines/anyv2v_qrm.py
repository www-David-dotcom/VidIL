"""AnyV2V + QR-Code-Monster baseline.

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

Edit the first frame with SD 1.5 + QR-Monster ControlNet + IP-Adapter,
then propagate via AnyV2V (TIGER-AI-Lab) to the rest of the clip.

Tests: "could a 2024 tuning-free vid2vid method do this without our
structure pipeline and temporal module?"
"""

from __future__ import annotations

from pathlib import Path

from ...contracts import METHOD_BASELINE_ANYV2V, OutputSidecar


def run_anyv2v_qrm(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
) -> OutputSidecar:
    """AnyV2V wrapping a QR-Monster-edited first frame."""
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 2. "
        "Vendor TIGER-AI-Lab/AnyV2V; edit frame 0 via QR-Monster + IPA; "
        "use i2vgen-xl pipeline as in the AnyV2V README."
    )
