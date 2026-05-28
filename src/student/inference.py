"""Single-call student inference.

Owned by: Person B.
See WORKLOAD.md §3.2 step 4.

Target wall-time: < 30 s for a 10-second clip on one A100.
"""

from __future__ import annotations

from pathlib import Path

from ..contracts import OutputSidecar


def run_student(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> OutputSidecar:
    """Run the trained student on one (source, reference) pair.

    Pipeline:
        1. structure = src.structure.build_structure_stack(source_video)
        2. Run AnimateDiffControlNetPipeline-style call with:
             - frozen SD 1.5 UNet + motion adapter v3
             - trained HiddenIllusionConditioner producing residuals
             - IP-Adapter on the reference image
             - α as FiLM input
        3. Encode result as mp4; write OutputSidecar.

    Writes:
        output_path                       — H.264 mp4.
        output_path.with_suffix('.json')  — OutputSidecar JSON.
    """
    raise NotImplementedError("Person B: implement per WORKLOAD.md §3.2 step 4.")
