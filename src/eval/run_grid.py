"""Ablation grid runner — Person C.

See WORKLOAD.md §3.3 step 4.

For each (method × ablation_axis × eval_pair), compute all 6 metrics and
write `outputs/metrics/{method}/{axis}/{eval_pair_id}.json`.

CLI:
    python -m src.eval.run_grid --config configs/eval.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def run_grid(config_path: Path, methods: list[str] | None = None) -> None:
    """Run the full ablation grid.

    Skeleton:
        cfg = load_yaml(config_path)
        eval_pairs = json.load(open(cfg["eval_pairs"]))["pairs"]
        for method in (methods or cfg["methods"]):
            for axis_name, axis_values in cfg["ablations"].items():
                for value in axis_values:
                    for pair in eval_pairs:
                        out_mp4, out_json = output_paths(method, pair["id"])
                        if not out_mp4.exists():
                            continue  # this method+axis+pair was never generated
                        metrics = compute_all_metrics(out_mp4, pair)
                        write_metrics_json(method, axis_name, value,
                                           pair["id"], metrics)
    """
    raise NotImplementedError("Person C: implement per WORKLOAD.md §3.3 step 4.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    p.add_argument("--methods", nargs="*", default=None,
                   help="Subset of methods to evaluate; default = all in config.")
    args = p.parse_args()
    run_grid(args.config, args.methods)


if __name__ == "__main__":
    main()
