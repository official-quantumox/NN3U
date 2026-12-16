from __future__ import annotations

import inspect
from typing import Iterable, Optional, Tuple

import torch
from torch.optim import AdamW as TorchAdamW
from torch.optim.optimizer import Optimizer

from model.config import OptimizerConfig


def _can_use_fused_adamw(param_groups: Iterable) -> bool:
    if not torch.cuda.is_available():
        return False
    sig = inspect.signature(TorchAdamW.__init__)
    if "fused" not in sig.parameters:
        return False

    has_params = False
    for group in param_groups:
        params = group["params"] if isinstance(group, dict) else (group,)
        for p in params:
            has_params = True
            if not isinstance(p, torch.Tensor) or not p.is_cuda or not p.is_floating_point():
                return False
    return has_params


def build_adamw(
    param_groups,
    opt_cfg: OptimizerConfig,
    fused: Optional[bool] = None,
    amsgrad: bool = False,
) -> Optimizer:
    groups = list(param_groups)
    use_fused = _can_use_fused_adamw(groups) if fused is None else bool(fused)

    kwargs = {
        "lr": float(opt_cfg.lr),
        "betas": tuple(float(b) for b in opt_cfg.betas),
        "eps": float(opt_cfg.eps),
        "weight_decay": float(opt_cfg.weight_decay),
        "amsgrad": bool(amsgrad),
    }

    sig = inspect.signature(TorchAdamW.__init__)
    if use_fused and "fused" in sig.parameters:
        kwargs["fused"] = True
    elif "foreach" in sig.parameters:
        kwargs["foreach"] = True

    return TorchAdamW(groups, **kwargs)


class NN3UAdamW(TorchAdamW):
    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        amsgrad: bool = False,
        fused: Optional[bool] = None,
    ) -> None:
        groups = list(params)
        use_fused = _can_use_fused_adamw(groups) if fused is None else bool(fused)
        kwargs = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
            "amsgrad": amsgrad,
        }
        sig = inspect.signature(TorchAdamW.__init__)
        if use_fused and "fused" in sig.parameters:
            kwargs["fused"] = True
        elif "foreach" in sig.parameters:
            kwargs["foreach"] = True
        super().__init__(groups, **kwargs)


__all__ = ["NN3UAdamW", "build_adamw"]
