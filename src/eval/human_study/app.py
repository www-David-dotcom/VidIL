"""Streamlit human-study app for generated videos.

Owned by: Person C. The app reads committed eval pairs and generated method
outputs, presents clips for Likert scoring, and writes one CSV row per rating.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from ...contracts import OUTPUTS_ROOT

DEFAULT_METHODS = ("student", "teacher", "baseline_perframe_cn_ipa", "baseline_anyv2v_qrm")
QUESTIONS = (
    "Does this look like the reference domain?",
    "Can you see the source content hidden in it?",
)


def load_eval_pairs(path: Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    pairs = payload.get("pairs", [])
    if not isinstance(pairs, list):
        raise ValueError(f"eval-pair file must contain a list at key 'pairs': {path}")
    return pairs


def output_video_for(method: str, pair_id: str, outputs_root: Path) -> Path:
    return Path(outputs_root) / method / f"{pair_id}.mp4"


def append_response(
    csv_path: Path,
    participant_id: str,
    method: str,
    pair: dict[str, Any],
    reference_domain_score: int,
    hidden_source_score: int,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "participant_id",
                "method",
                "eval_pair_id",
                "alpha",
                "reference_domain_score",
                "hidden_source_score",
                "source_video",
                "reference",
                "prompt",
            ),
        )
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "participant_id": participant_id,
                "method": method,
                "eval_pair_id": pair["id"],
                "alpha": pair.get("alpha", ""),
                "reference_domain_score": reference_domain_score,
                "hidden_source_score": hidden_source_score,
                "source_video": pair.get("source_video", ""),
                "reference": pair.get("reference", ""),
                "prompt": pair.get("prompt", ""),
            }
        )


def run_streamlit_app(
    eval_pairs_path: Path,
    outputs_root: Path,
    responses_csv: Path,
    methods: tuple[str, ...] = DEFAULT_METHODS,
) -> None:
    import streamlit as st

    st.set_page_config(page_title="Temporal Hidden-Portrait Human Study", layout="wide")
    st.title("Temporal Hidden-Portrait Human Study")
    participant_id = st.text_input("Participant ID")
    pairs = load_eval_pairs(eval_pairs_path)
    if not pairs:
        st.warning(f"No eval pairs found in {eval_pairs_path}")
        return

    pair_ids = [pair["id"] for pair in pairs]
    selected_pair_id = st.selectbox("Eval pair", pair_ids)
    method = st.selectbox("Method", methods)
    pair = next(pair for pair in pairs if pair["id"] == selected_pair_id)
    video_path = output_video_for(method, selected_pair_id, outputs_root)

    st.write("Prompt:", pair.get("prompt", ""))
    st.write("Reference:", pair.get("reference", ""))
    st.write("Source:", pair.get("source_video", ""))
    if video_path.exists():
        st.video(str(video_path))
    else:
        st.error(f"Output video not found: {video_path}")

    ref_score = st.slider(QUESTIONS[0], 1, 5, 3)
    hidden_score = st.slider(QUESTIONS[1], 1, 5, 3)
    if st.button("Save rating", disabled=not participant_id or not video_path.exists()):
        append_response(responses_csv, participant_id, method, pair, ref_score, hidden_score)
        st.success(f"Saved to {responses_csv}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-pairs", type=Path, default=Path("data/eval_pairs.json"))
    parser.add_argument("--outputs-root", type=Path, default=OUTPUTS_ROOT)
    parser.add_argument("--responses", type=Path, default=Path("outputs/metrics/human_study_responses.csv"))
    parser.add_argument("--methods", nargs="*", default=list(DEFAULT_METHODS))
    args = parser.parse_args(argv)
    run_streamlit_app(args.eval_pairs, args.outputs_root, args.responses, tuple(args.methods))


if __name__ == "__main__":
    main()
