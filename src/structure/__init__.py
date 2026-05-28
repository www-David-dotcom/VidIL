"""Per-frame structure extraction — Person A.

Public API:
    build_structure_stack(video) -> Tensor of shape (T, 5, H, W)

See WORKLOAD.md §3.1 step 2.
"""

from .stack import build_structure_stack

__all__ = ["build_structure_stack"]
