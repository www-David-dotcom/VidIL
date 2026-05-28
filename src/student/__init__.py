"""Student model + training — Person B.

Public API:
    HiddenIllusionConditioner   — the trained adapter (architecture)
    run_student(...)            — single-call inference

See WORKLOAD.md §3.2.
"""

from .conditioner import HiddenIllusionConditioner
from .inference import run_student

__all__ = ["HiddenIllusionConditioner", "run_student"]
