"""Training loop for the Hidden-Illusion Conditioner.

Owned by: Person B.
See WORKLOAD.md §3.2 steps 2–3.

Launched by `scripts/launch_student_train.sh` (8× A100 per run, up to 5
parallel hyperparam configurations).

CLI:
    accelerate launch -m src.student.train --config configs/student.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path


def train(config_path: Path) -> None:
    """Main training loop.

    Skeleton:
        cfg = load_yaml(config_path)
        adapter = HiddenIllusionConditioner(**cfg["adapter"])
        unet, motion_adapter, vae, text_encoder = load_animatediff(cfg)
        freeze(unet); freeze(motion_adapter)
        dataloader = make_triplet_dataloader(cfg["data"]["triplet_shards"])
        optimizer = AdamW(adapter.parameters(), lr=cfg["train"]["lr"])
        accelerator = Accelerator(mixed_precision=cfg["train"]["precision"])
        adapter, optimizer, dataloader = accelerator.prepare(...)
        for step, batch in enumerate(dataloader):
            loss_dict = total_loss(...)
            accelerator.backward(loss_dict["total"])
            optimizer.step(); optimizer.zero_grad()
            if step % cfg["train"]["checkpoint_every"] == 0:
                save_checkpoint(...)
            if step % cfg["train"]["eval_every"] == 0:
                run_eval(...)  # imports from src.eval.metrics
    """
    raise NotImplementedError("Person B: implement per WORKLOAD.md §3.2 step 2.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/student.yaml"))
    args = p.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
