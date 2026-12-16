from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import NN3UConfig


class WDLCentiboardLoss(nn.Module):
    def __init__(self, cfg: NN3UConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wdl_lambda = float(cfg.loss.wdl_lambda)
        self.eval_power = float(cfg.loss.eval_power)
        self.use_huber = bool(cfg.loss.use_huber)
        self.huber_delta = float(cfg.loss.huber_delta)
        self.label_smoothing = float(cfg.loss.label_smoothing)

        k_vals = [float(g.k_scale) for g in cfg.grids]
        gw_vals = [float(w) for w in cfg.loss.grid_loss_weights]
        self.register_buffer("k_scales", torch.tensor(k_vals, dtype=torch.float32), persistent=False)
        self.register_buffer("grid_weights", torch.tensor(gw_vals, dtype=torch.float32), persistent=False)

    def forward(
        self,
        pred_cb: torch.Tensor,
        target_cb: torch.Tensor,
        target_wdl: torch.Tensor,
        grid_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        k = self.k_scales.to(pred_cb.device).index_select(0, grid_ids)
        inv_scale = 4.0 / k

        pred_prob = torch.sigmoid(pred_cb * inv_scale)
        eval_prob = torch.sigmoid(target_cb * inv_scale)

        wdl_t = target_wdl
        if self.label_smoothing > 0.0:
            wdl_t = wdl_t * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing

        blended_target = self.wdl_lambda * wdl_t + (1.0 - self.wdl_lambda) * eval_prob

        if self.use_huber:
            per_sample = F.huber_loss(pred_prob, blended_target, reduction="none", delta=self.huber_delta)
        else:
            per_sample = torch.abs(pred_prob - blended_target).pow(self.eval_power)

        gw = self.grid_weights.to(pred_cb.device).index_select(0, grid_ids)
        weighted = per_sample * gw
        total_loss = weighted.sum() / gw.sum().clamp_min(1e-8)

        metrics: Dict[str, float] = {
            "loss": float(total_loss.detach().item()),
            "mae_prob": float(torch.abs(pred_prob - blended_target).mean().detach().item()),
        }
        with torch.no_grad():
            for g in self.cfg.grids:
                mask = grid_ids == g.grid_id
                if mask.any():
                    metrics[f"loss_{g.name}"] = float(per_sample[mask].mean().item())
        return total_loss, metrics
