from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import NN3UConfig
from model.modules.feature_transformer.quant_aware_ft import QuantAwareActivation, fake_quant_weight


class MultiHeadGridLinear(nn.Module):
    def __init__(
        self,
        num_heads: int,
        in_features: int,
        out_features: int,
        weight_scale: int = 64,
        weight_clip: float = 1.98,
        qmax: int = 127,
        qat_enabled: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.in_features = in_features
        self.out_features = out_features
        self.weight_scale = weight_scale
        self.weight_clip = weight_clip
        self.qmax = qmax
        self.qat_enabled = qat_enabled

        self.weight = nn.Parameter(torch.empty(num_heads, out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(num_heads, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(float(self.in_features))
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.bias)

    @torch.no_grad()
    def clip_weights_(self) -> None:
        self.weight.clamp_(-self.weight_clip, self.weight_clip)

    def _effective_weight(self) -> torch.Tensor:
        if self.qat_enabled:
            return fake_quant_weight(self.weight, self.weight_scale, self.weight_clip, self.qmax)
        return self.weight

    def forward_single_head(self, x: torch.Tensor, head_id: int) -> torch.Tensor:
        w = self._effective_weight()[head_id]
        b = self.bias[head_id]
        return F.linear(x, w, b)

    def forward(self, x: torch.Tensor, grid_ids: torch.Tensor, uniform_head: Optional[int] = None) -> torch.Tensor:
        if uniform_head is not None:
            return self.forward_single_head(x, uniform_head)
        w = self._effective_weight()
        w_sel = w.index_select(0, grid_ids)
        b_sel = self.bias.index_select(0, grid_ids)
        return torch.bmm(w_sel, x.unsqueeze(-1)).squeeze(-1) + b_sel


class MultiHeadMLP(nn.Module):
    def __init__(self, cfg: NN3UConfig, qat_enabled: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        arch = cfg.arch
        q = cfg.quant
        self.num_heads = arch.num_heads
        self.residual_l2_l3 = arch.residual_l2_l3 and (arch.l2_dim == arch.l3_dim)

        self.l1 = MultiHeadGridLinear(
            num_heads=arch.num_heads,
            in_features=arch.ft_concat_dim,
            out_features=arch.l1_dim,
            weight_scale=q.hidden_weight_scale,
            weight_clip=q.hidden_weight_clip,
            qmax=127,
            qat_enabled=qat_enabled,
        )
        self.l2 = MultiHeadGridLinear(
            num_heads=arch.num_heads,
            in_features=arch.l1_dim,
            out_features=arch.l2_dim,
            weight_scale=q.hidden_weight_scale,
            weight_clip=q.hidden_weight_clip,
            qmax=127,
            qat_enabled=qat_enabled,
        )
        self.l3 = MultiHeadGridLinear(
            num_heads=arch.num_heads,
            in_features=arch.l2_dim,
            out_features=arch.l3_dim,
            weight_scale=q.hidden_weight_scale,
            weight_clip=q.hidden_weight_clip,
            qmax=127,
            qat_enabled=qat_enabled,
        )
        self.out = MultiHeadGridLinear(
            num_heads=arch.num_heads,
            in_features=arch.l3_dim,
            out_features=arch.out_dim,
            weight_scale=q.hidden_weight_scale,
            weight_clip=q.hidden_weight_clip,
            qmax=127,
            qat_enabled=qat_enabled,
        )
        self.act = QuantAwareActivation(mode=arch.activation, qa=q.qa, qat_enabled=qat_enabled)

    def set_qat(self, enabled: bool) -> None:
        self.l1.qat_enabled = enabled
        self.l2.qat_enabled = enabled
        self.l3.qat_enabled = enabled
        self.out.qat_enabled = enabled
        self.act.qat_enabled = enabled

    @torch.no_grad()
    def clip_weights_(self) -> None:
        self.l1.clip_weights_()
        self.l2.clip_weights_()
        self.l3.clip_weights_()
        self.out.clip_weights_()

    @torch.no_grad()
    def zero_grad_heads(self, frozen_heads: Iterable[int]) -> None:
        frozen = [h for h in frozen_heads if 0 <= h < self.num_heads]
        if not frozen:
            return
        for layer in (self.l1, self.l2, self.l3, self.out):
            if layer.weight.grad is not None:
                layer.weight.grad[frozen] = 0.0
            if layer.bias.grad is not None:
                layer.bias.grad[frozen] = 0.0

    def forward(
        self,
        x: torch.Tensor,
        grid_ids: torch.Tensor,
        uniform_head: Optional[int] = None,
    ) -> torch.Tensor:
        h1 = self.act(self.l1(x, grid_ids, uniform_head=uniform_head))
        h2 = self.act(self.l2(h1, grid_ids, uniform_head=uniform_head))
        h3 = self.act(self.l3(h2, grid_ids, uniform_head=uniform_head))
        if self.residual_l2_l3:
            h3 = h3 + h2
        return self.out(h3, grid_ids, uniform_head=uniform_head)
