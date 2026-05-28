"""End-to-end teacher pipeline.

Owned by: Person A.
See WORKLOAD.md §3.1 steps 4–5, 8.

Workflow:
    1. Build S(x_t) for the source video (src.structure.stack).
    2. Estimate flow between consecutive frames (src.flow.estimate_flow).
    3. Choose keyframes (src.teacher.keyframe.select_keyframe_indices).
    4. Run PTDiffusion on each keyframe with shared seed
       (src.teacher.ptdiffusion.PTDiffusionGenerator).
    5. Warp keyframes to intermediates and refine
       (src.teacher.refine.refine_intermediate).
    6. Encode the (T, 3, H, W) result as an .mp4 and write its sidecar
       (src.contracts.OutputSidecar).
"""

from __future__ import annotations

from pathlib import Path

from ..contracts import OutputSidecar


def run_teacher(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    config_path: Path | None = None,
) -> OutputSidecar:
    """Run the teacher pipeline on one (source, reference) pair.

    Writes:
        output_path                       — H.264 mp4 at 24 fps.
        output_path.with_suffix('.json')  — OutputSidecar JSON.

    Returns the sidecar object.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 5. "
        "Compose: src.structure.build_structure_stack -> "
        "src.flow.estimate_flow -> "
        "src.teacher.keyframe.select_keyframe_indices -> "
        "src.teacher.ptdiffusion.PTDiffusionGenerator.generate (per keyframe) -> "
        "src.flow.softmax_splat_warp + src.teacher.refine.refine_intermediate "
        "(per intermediate) -> imageio writer + OutputSidecar."
    )
