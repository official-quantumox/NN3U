from __future__ import annotations

import math

import torch


class WarmupLRScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int = 1000,
        min_lr: float = 1e-5,
        mode: str = "cosine",
    ) -> None:
        if mode not in ("cosine", "linear", "constant"):
            raise ValueError("scheduler mode must be 'cosine', 'linear', or 'constant'")
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.min_lr = float(min_lr)
        self.mode = mode
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.current_step = 0

    def _compute_factor(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        if self.mode == "constant":
            return 1.0
        decay_steps = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, max(0.0, float(step - self.warmup_steps) / float(decay_steps)))
        if self.mode == "linear":
            return 1.0 - progress
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def step(self) -> float:
        factor = self._compute_factor(self.current_step)
        last_lr = 0.0
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            if self.warmup_steps > 0 and self.current_step < self.warmup_steps:
                lr = base_lr * factor
            else:
                lr = self.min_lr + (base_lr - self.min_lr) * factor
            group["lr"] = lr
            last_lr = lr
        self.current_step += 1
        return last_lr

    def state_dict(self) -> dict:
        return {"current_step": self.current_step}

    def load_state_dict(self, state: dict) -> None:
        self.current_step = int(state.get("current_step", 0))
