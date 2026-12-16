from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
from torch.optim.optimizer import Optimizer

from model.config import OptimizerConfig
from model.optimizers.adamw import build_adamw


class Ranger(Optimizer):
    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.95, 0.999),
        eps: float = 1e-5,
        weight_decay: float = 0.0,
        alpha: float = 0.5,
        k: int = 6,
    ) -> None:
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            alpha=alpha,
            k=k,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            wd = group["weight_decay"]
            alpha = group["alpha"]
            k = group["k"]
            sma_inf = 2.0 / (1.0 - beta2) - 1.0

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("Ranger does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["slow_buffer"] = p.detach().clone()

                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step = state["step"]

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                beta2_t = beta2 ** step
                sma_t = sma_inf - 2.0 * step * beta2_t / (1.0 - beta2_t)

                if sma_t >= 5.0:
                    r_t = math.sqrt(
                        ((sma_t - 4.0) * (sma_t - 2.0) * sma_inf)
                        / ((sma_inf - 4.0) * (sma_inf - 2.0) * sma_t)
                    )
                    denom = exp_avg_sq.sqrt().div_(math.sqrt(1.0 - beta2_t)).add_(eps)
                    step_size = lr * r_t / (1.0 - beta1 ** step)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
                else:
                    step_size = lr / (1.0 - beta1 ** step)
                    p.add_(exp_avg, alpha=-step_size)

                if step % k == 0:
                    slow = state["slow_buffer"]
                    slow.add_(p - slow, alpha=alpha)
                    p.copy_(slow)

        return loss


def build_optimizer(param_groups, opt_cfg: OptimizerConfig) -> Optimizer:
    name = opt_cfg.name.lower()
    if name == "adamw":
        return build_adamw(param_groups, opt_cfg)
    if name == "ranger":
        return Ranger(
            param_groups,
            lr=opt_cfg.lr,
            betas=opt_cfg.betas,
            eps=opt_cfg.eps,
            weight_decay=opt_cfg.weight_decay,
        )
    raise ValueError(f"unsupported optimizer: {opt_cfg.name}")
