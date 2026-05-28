"""Streamlit app for the human study.

Owned by: Person C.
See WORKLOAD.md §3.3 step 6.

Each participant sees:
    - 30 clips, randomly sampled across {teacher, student, baseline mix}
    - For each clip, two 5-point Likert questions:
        Q1: "Does this look like a <domain>?"   (reference recognizability)
        Q2: "Can you see <source content> hidden in it?"  (illusion strength)

Saves responses to outputs/metrics/human_study/{participant_id}.csv.
"""

from __future__ import annotations


def main() -> None:
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 6. "
        "Use streamlit; one page per clip with a 5-point radio for each "
        "Likert question; randomize clip order per participant; persist "
        "responses to CSV after each page."
    )


if __name__ == "__main__":
    main()
