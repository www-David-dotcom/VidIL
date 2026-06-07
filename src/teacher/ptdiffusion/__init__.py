"""Vendored PTDiffusion (XiangGao1102/PTDiffusion, CVPR 2025).

DO NOT WRITE CODE HERE YET. Person A vendors the upstream repository into
this directory during Week 1:

    cd src/teacher
    git clone --depth 1 https://github.com/XiangGao1102/PTDiffusion ptdiffusion_upstream
    # then refactor `ptdiffusion_upstream/inference.py` into a stateful
    # PTDiffusionGenerator class under this package, exposing:
    #     PTDiffusionGenerator.generate(reference, prompt, structure, alpha)

The alpha parameter is internally composed from:
    direct_transfer_steps     (configs/teacher.yaml)
    decayed_transfer_steps
    async_ahead_steps
    exponent

See WORKLOAD.md §3.1 step 4.
"""

from __future__ import annotations


class PTDiffusionGenerator:
    """Placeholder — replace by refactoring upstream PTDiffusion."""

    def __init__(self, config_path=None) -> None:
        raise NotImplementedError(
            "Person A: vendor XiangGao1102/PTDiffusion and refactor into a "
            "stateful generator (WORKLOAD.md §3.1 step 4)."
        )

    def generate(self, reference, prompt: str, structure, alpha: float):
        raise NotImplementedError(
            "Person A: implement after vendoring upstream PTDiffusion "
            "(WORKLOAD.md §3.1 step 4)."
        )
