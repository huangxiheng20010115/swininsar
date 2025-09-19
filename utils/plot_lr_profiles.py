from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    ConstantLR,
    OneCycleLR,
    SequentialLR,
)


def _build_optimizer(lr: float) -> AdamW:
    # Single-parameter optimizer is enough for scheduler simulation
    return AdamW([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def _build_scheduler(
    name: str,
    optimizer: AdamW,
    total_epochs: int,
    steps_per_epoch: int,
    lr: float,
    **cfg,
):
    total_steps = max(total_epochs * steps_per_epoch, 1)
    if name == "onecycle":
        return OneCycleLR(
            optimizer,
            max_lr=lr,
            steps_per_epoch=steps_per_epoch,
            epochs=total_epochs,
            anneal_strategy="cos",
        )
    if name == "cosine":
        warmup_frac = cfg.get("cosine_warmup_frac", 0.0)
        warmup_steps = int(total_steps * warmup_frac)
        warmup_steps = min(warmup_steps, max(total_steps - 1, 0))
        decay_steps = max(total_steps - warmup_steps, 1)

        cosine = CosineAnnealingLR(
            optimizer,
            T_max=decay_steps,
            eta_min=lr * cfg.get("cosine_min_lr_ratio", 1e-3),
        )

        if warmup_steps > 0:
            warmup = LinearLR(
                optimizer,
                start_factor=min(max(cfg.get("cosine_warmup_start", 0.1), 1e-6), 1.0),
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
        return cosine
    if name == "wsd":
        warmup_steps = int(total_steps * cfg.get("wsd_warmup_frac", 0.1))
        warmup_steps = min(warmup_steps, max(total_steps - 1, 0))
        remaining = max(total_steps - warmup_steps, 1)

        stable_steps = int(total_steps * cfg.get("wsd_stable_frac", 0.4))
        stable_steps = min(stable_steps, max(remaining - 1, 0))
        decay_steps = max(total_steps - warmup_steps - stable_steps, 1)

        schedulers = []
        milestones = []
        cumulative = 0

        if warmup_steps > 0:
            schedulers.append(
                LinearLR(
                    optimizer,
                    start_factor=min(max(cfg.get("wsd_warmup_start", 0.1), 1e-6), 1.0),
                    end_factor=1.0,
                    total_iters=warmup_steps,
                )
            )
            cumulative += warmup_steps
            milestones.append(cumulative)

        if stable_steps > 0:
            schedulers.append(
                ConstantLR(
                    optimizer,
                    factor=1.0,
                    total_iters=stable_steps,
                )
            )
            cumulative += stable_steps
            milestones.append(cumulative)

        schedulers.append(
            CosineAnnealingLR(
                optimizer,
                T_max=decay_steps,
                eta_min=lr * cfg.get("wsd_min_lr_ratio", 1e-3),
            )
        )

        if len(schedulers) == 1:
            return schedulers[0]
        return SequentialLR(optimizer, schedulers, milestones=milestones)

    raise ValueError(f"Unsupported scheduler: {name}")


def sample_scheduler_curve(
    name: str,
    total_epochs: int,
    steps_per_epoch: int,
    lr: float = 3e-4,
    **cfg,
) -> List[float]:
    optimizer = _build_optimizer(lr)
    scheduler = _build_scheduler(
        name,
        optimizer,
        total_epochs,
        steps_per_epoch,
        lr,
        **cfg,
    )

    lrs: List[float] = []
    total_steps = total_epochs * steps_per_epoch
    for _ in range(total_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


def plot_lr_profiles(
    schedulers: Dict[str, Dict[str, float]],
    total_epochs: int,
    steps_per_epoch: int,
    output_path: Path,
) -> None:
    plt.figure(figsize=(10, 5))
    x = range(total_epochs * steps_per_epoch)

    for name, cfg in schedulers.items():
        lrs = sample_scheduler_curve(name, total_epochs, steps_per_epoch, **cfg)
        plt.plot(x, lrs, label=name)

    plt.xlabel("Iteration")
    plt.ylabel("Learning Rate")
    plt.title(f"LR Schedules over {total_epochs} epochs (steps/epoch={steps_per_epoch})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    print(f"Saved LR profile plot to {output_path}")


if __name__ == "__main__":
    total_epochs = 10
    steps_per_epoch = 100
    schedulers_config = {
        "onecycle": {"lr": 3e-4},
        "cosine": {
            "lr": 3e-4,
            "cosine_warmup_frac": 0.1,
            "cosine_warmup_start": 0.05,
            "cosine_min_lr_ratio": 1e-3,
        },
        "wsd": {
            "lr": 3e-4,
            "wsd_warmup_frac": 0.1,
            "wsd_stable_frac": 0.3,
            "wsd_warmup_start": 0.05,
            "wsd_min_lr_ratio": 1e-3,
        },
    }
    output = Path("runs/lr_profiles/lr_schedulers_10ep.png")
    plot_lr_profiles(schedulers_config, total_epochs, steps_per_epoch, output)
