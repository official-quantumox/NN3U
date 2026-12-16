from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from model.config import NN3UConfig
from model.modules.feature_transformer.sparse_kernel import (
    fused_dual_sparse_linear,
    fused_sparse_linear,
)


class DualPerspectiveFeatureTransformer(nn.Module):
    def __init__(self, cfg: NN3UConfig, use_triton: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_dim = cfg.features.total_dim
        self.primary_dim = cfg.features.primary_dim
        self.ft_dim = cfg.arch.ft_dim
        self.use_pairwise = cfg.arch.use_pairwise_ft
        self.weight_clip = cfg.quant.ft_weight_clip
        self.use_triton = use_triton

        self.weight = nn.Parameter(torch.empty(self.input_dim, self.ft_dim))
        self.bias = nn.Parameter(torch.zeros(self.ft_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = 1.0 / math.sqrt(float(self.ft_dim))
        nn.init.normal_(self.weight, mean=0.0, std=std)
        nn.init.zeros_(self.bias)

    @torch.no_grad()
    def clip_weights_(self) -> None:
        self.weight.clamp_(-self.weight_clip, self.weight_clip)

    def forward_single(
        self,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        per_sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return fused_sparse_linear(
            indices,
            offsets,
            self.weight,
            self.bias,
            per_sample_weights=per_sample_weights,
            use_triton=self.use_triton,
        )

    def forward(
        self,
        stm_indices: torch.Tensor,
        stm_offsets: torch.Tensor,
        nstm_indices: torch.Tensor,
        nstm_offsets: torch.Tensor,
        stm_weights: Optional[torch.Tensor] = None,
        nstm_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return fused_dual_sparse_linear(
            stm_indices,
            stm_offsets,
            nstm_indices,
            nstm_offsets,
            self.weight,
            self.bias,
            stm_weights=stm_weights,
            nstm_weights=nstm_weights,
            use_triton=self.use_triton,
        )

    @torch.no_grad()
    def refresh_accumulator(self, active_indices: torch.Tensor) -> torch.Tensor:
        if active_indices.numel() == 0:
            return self.bias.clone()
        return self.bias + self.weight.index_select(0, active_indices).sum(dim=0)

    @torch.no_grad()
    def update_accumulator(
        self,
        acc: torch.Tensor,
        added_indices: torch.Tensor,
        removed_indices: torch.Tensor,
    ) -> torch.Tensor:
        out = acc.clone()
        if added_indices.numel() > 0:
            out.add_(self.weight.index_select(0, added_indices).sum(dim=0))
        if removed_indices.numel() > 0:
            out.sub_(self.weight.index_select(0, removed_indices).sum(dim=0))
        return out

    def coalesce_primary_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.weight[: self.primary_dim].detach().clone(), self.bias.detach().clone()
