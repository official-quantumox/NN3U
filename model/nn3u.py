from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Set, Tuple

import torch
import torch.nn as nn

from model.config import NN3UConfig, TOTAL_GRID_CELLS
from model.modules.feature_transformer.quant_aware_ft import QuantAwareActivation, fake_quant_weight
from model.modules.feature_transformer.sparse_accumulator import DualPerspectiveFeatureTransformer
from model.modules.feature_transformer.sparse_kernel import fused_dual_sparse_linear, fused_sparse_linear
from model.modules.features.base import cell_role
from model.modules.layers import MultiHeadMLP


class NN3UNet(nn.Module):
    def __init__(self, cfg: Optional[NN3UConfig] = None, qat_enabled: bool = True) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else NN3UConfig()
        self.cfg.validate()
        self.qat_enabled = qat_enabled
        self.frozen_heads: Set[int] = set()
        self._frozen_snapshots: Dict[int, Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = {}

        self.ft = DualPerspectiveFeatureTransformer(self.cfg)
        self.ft_act = QuantAwareActivation(
            mode=self.cfg.arch.activation,
            qa=self.cfg.quant.qa,
            qat_enabled=qat_enabled,
        )
        self.head = MultiHeadMLP(self.cfg, qat_enabled=qat_enabled)

        k_vals = [float(g.k_scale) for g in self.cfg.grids]
        self.register_buffer("k_scales", torch.tensor(k_vals, dtype=torch.float32), persistent=False)

    def set_qat(self, enabled: bool) -> None:
        self.qat_enabled = enabled
        self.ft_act.qat_enabled = enabled
        self.head.set_qat(enabled)

    @torch.no_grad()
    def freeze_heads(self, head_ids: Iterable[int]) -> None:
        self.frozen_heads = {int(h) for h in head_ids if 0 <= int(h) < self.cfg.arch.num_heads}
        self._frozen_snapshots.clear()
        for h in self.frozen_heads:
            self._frozen_snapshots[h] = tuple(
                (layer.weight[h].detach().clone(), layer.bias[h].detach().clone())
                for layer in (self.head.l1, self.head.l2, self.head.l3, self.head.out)
            )

    def unfreeze_all_heads(self) -> None:
        self.frozen_heads.clear()
        self._frozen_snapshots.clear()

    @torch.no_grad()
    def apply_head_freeze_mask_(self) -> None:
        if self.frozen_heads:
            self.head.zero_grad_heads(self.frozen_heads)

    @torch.no_grad()
    def restore_frozen_heads_(self) -> None:
        if not self._frozen_snapshots:
            return
        layers = (self.head.l1, self.head.l2, self.head.l3, self.head.out)
        for h, snaps in self._frozen_snapshots.items():
            for layer, (w_snap, b_snap) in zip(layers, snaps):
                layer.weight[h].copy_(w_snap)
                layer.bias[h].copy_(b_snap)

    @torch.no_grad()
    def clip_weights_(self) -> None:
        self.ft.clip_weights_()
        self.head.clip_weights_()

    def _activate_dual_accumulators(self, acc_stm: torch.Tensor, acc_nstm: torch.Tensor) -> torch.Tensor:
        if self.cfg.arch.use_pairwise_ft:
            half = self.cfg.arch.ft_dim // 2
            s_a, s_b = acc_stm[:, :half], acc_stm[:, half:]
            n_a, n_b = acc_nstm[:, :half], acc_nstm[:, half:]
            s_pair = self.ft_act(s_a) * torch.clamp(s_b, 0.0, 1.0)
            n_pair = self.ft_act(n_a) * torch.clamp(n_b, 0.0, 1.0)
            return torch.cat((s_pair, n_pair), dim=-1)
        return torch.cat((self.ft_act(acc_stm), self.ft_act(acc_nstm)), dim=-1)

    def _effective_ft_weight(self) -> torch.Tensor:
        if self.qat_enabled:
            return fake_quant_weight(
                self.ft.weight,
                self.cfg.quant.ft_weight_scale,
                self.cfg.quant.ft_weight_clip,
                32767,
            )
        return self.ft.weight

    def _forward_ft_with_qat(
        self,
        indices: torch.Tensor,
        offsets: torch.Tensor,
        per_sample_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return fused_sparse_linear(
            indices,
            offsets,
            self._effective_ft_weight(),
            self.ft.bias,
            per_sample_weights=per_sample_weights,
            use_triton=self.ft.use_triton,
        )

    def forward_from_accumulators(
        self,
        acc_stm: torch.Tensor,
        acc_nstm: torch.Tensor,
        grid_ids: torch.Tensor,
        uniform_head: Optional[int] = None,
    ) -> torch.Tensor:
        ft_out = self._activate_dual_accumulators(acc_stm, acc_nstm)
        raw = self.head(ft_out, grid_ids, uniform_head=uniform_head)
        return raw.squeeze(-1) * float(self.cfg.quant.out_scale)

    def forward(
        self,
        stm_indices: torch.Tensor,
        stm_offsets: torch.Tensor,
        nstm_indices: torch.Tensor,
        nstm_offsets: torch.Tensor,
        grid_ids: torch.Tensor,
        stm_weights: Optional[torch.Tensor] = None,
        nstm_weights: Optional[torch.Tensor] = None,
        uniform_head: Optional[int] = None,
    ) -> torch.Tensor:
        acc_stm, acc_nstm = fused_dual_sparse_linear(
            stm_indices,
            stm_offsets,
            nstm_indices,
            nstm_offsets,
            self._effective_ft_weight(),
            self.ft.bias,
            stm_weights=stm_weights,
            nstm_weights=nstm_weights,
            use_triton=self.ft.use_triton,
        )
        return self.forward_from_accumulators(acc_stm, acc_nstm, grid_ids, uniform_head=uniform_head)

    @torch.no_grad()
    def predict_cb(
        self,
        stm_indices: torch.Tensor,
        stm_offsets: torch.Tensor,
        nstm_indices: torch.Tensor,
        nstm_offsets: torch.Tensor,
        grid_ids: torch.Tensor,
        uniform_head: Optional[int] = None,
    ) -> torch.Tensor:
        return self.forward(
            stm_indices,
            stm_offsets,
            nstm_indices,
            nstm_offsets,
            grid_ids,
            uniform_head=uniform_head,
        )

    @torch.no_grad()
    def predict_wdl(
        self,
        stm_indices: torch.Tensor,
        stm_offsets: torch.Tensor,
        nstm_indices: torch.Tensor,
        nstm_offsets: torch.Tensor,
        grid_ids: torch.Tensor,
        uniform_head: Optional[int] = None,
    ) -> torch.Tensor:
        cb = self.predict_cb(
            stm_indices,
            stm_offsets,
            nstm_indices,
            nstm_offsets,
            grid_ids,
            uniform_head=uniform_head,
        )
        k = self.k_scales.to(cb.device).index_select(0, grid_ids)
        return torch.sigmoid(cb * (4.0 / k))

    @torch.no_grad()
    def export_coalesced_ft_weights(self) -> Tuple[torch.Tensor, torch.Tensor]:
        primary_dim = self.cfg.features.primary_dim
        w_out = self.ft.weight[:primary_dim].detach().clone()
        b_out = self.ft.bias.detach().clone()

        if self.cfg.features.use_factorizer:
            v_off = self.cfg.features.virtual_offset
            v_w = self.ft.weight[v_off : v_off + self.cfg.features.virtual_factorizer_dim].detach()
            cell_base = self.cfg.features.cell_offset
            for spec in self.cfg.grids:
                n = spec.n
                n2 = spec.num_miniboards
                own_grid_base = cell_base + spec.cell_offset
                opp_grid_base = own_grid_base + TOTAL_GRID_CELLS
                for mb in range(n2):
                    m_role = cell_role(mb, n)
                    mb_base = mb * n2
                    for lc in range(n2):
                        l_role = cell_role(lc, n)
                        own_v_idx = m_role * 4 + l_role
                        opp_v_idx = 16 + own_v_idx
                        w_out[own_grid_base + mb_base + lc].add_(v_w[own_v_idx])
                        w_out[opp_grid_base + mb_base + lc].add_(v_w[opp_v_idx])

        w_out.clamp_(-self.cfg.quant.ft_weight_clip, self.cfg.quant.ft_weight_clip)
        return w_out, b_out

    def param_groups(self, weight_decay: Optional[float] = None) -> List[Dict[str, object]]:
        wd = self.cfg.optimizer.weight_decay if weight_decay is None else weight_decay
        decay_params: List[nn.Parameter] = []
        no_decay_params: List[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith("bias") or name.startswith("ft."):
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        return [
            {"params": decay_params, "weight_decay": wd},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    @torch.no_grad()
    def active_head_counts(self, grid_ids: torch.Tensor) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for g in self.cfg.grids:
            counts[g.name] = int((grid_ids == g.grid_id).sum().item())
        return counts
