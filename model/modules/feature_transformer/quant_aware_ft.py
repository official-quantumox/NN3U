from __future__ import annotations

import torch
import torch.nn as nn


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return RoundSTE.apply(x)


def fake_quant_weight(weight: torch.Tensor, scale: int, clip_val: float, qmax: int) -> torch.Tensor:
    clamped = torch.clamp(weight, -clip_val, clip_val)
    q = torch.clamp(round_ste(clamped * float(scale)), -float(qmax), float(qmax))
    return q / float(scale)


def fake_quant_activation(x: torch.Tensor, qa: int, squared: bool) -> torch.Tensor:
    clamped = torch.clamp(x, 0.0, 1.0)
    q = round_ste(clamped * float(qa)) / float(qa)
    if squared:
        return q * q
    return q


class QuantAwareActivation(nn.Module):
    def __init__(self, mode: str = "screlu", qa: int = 255, qat_enabled: bool = True) -> None:
        super().__init__()
        if mode not in ("screlu", "crelu"):
            raise ValueError("mode must be 'screlu' or 'crelu'")
        self.squared = mode == "screlu"
        self.qa = qa
        self.qat_enabled = qat_enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat_enabled:
            return fake_quant_activation(x, self.qa, self.squared)
        clamped = torch.clamp(x, 0.0, 1.0)
        return clamped * clamped if self.squared else clamped
