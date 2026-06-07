"""Teacher pipeline + data factory — Person A.

Public API:
    run_teacher(...)        — end-to-end teacher inference for one clip
    run_data_factory(...)   — distributed training-triplet generation

See WORKLOAD.md §3.1 steps 4-8.
"""

from .pipeline import run_teacher

__all__ = ["run_teacher"]
