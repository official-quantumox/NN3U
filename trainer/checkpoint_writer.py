from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from model.config import NN3UConfig
from model.nn3u import NN3UNet
from model.serialize import save_nn3u


class CheckpointWriter:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.net_dir = self.out_dir / "nets"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.net_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        tag: str,
        model: NN3UNet,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        epoch: int,
        global_step: int,
        ema_state: Optional[Dict[str, torch.Tensor]] = None,
        best_val_loss: Optional[float] = None,
    ) -> Path:
        target = self.ckpt_dir / f"nn3u_{tag}.pt"
        tmp = self.ckpt_dir / f".nn3u_{tag}.pt.tmp"
        payload = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_val_loss": best_val_loss,
            "config": model.cfg.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "ema_state": ema_state,
        }
        torch.save(payload, tmp)
        tmp.replace(target)
        return target

    def export_nn3u(
        self,
        model: NN3UNet,
        ema_state: Optional[Dict[str, torch.Tensor]] = None,
        filename: Optional[str] = None,
    ) -> Path:
        if ema_state is not None:
            orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state, strict=False)
            try:
                dest = (self.net_dir / filename) if filename else self.net_dir
                return save_nn3u(model, dest)
            finally:
                model.load_state_dict(orig_state, strict=True)
        dest = (self.net_dir / filename) if filename else self.net_dir
        return save_nn3u(model, dest)

    @staticmethod
    def load_checkpoint(
        path: Path,
        model: NN3UNet,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        map_location: str = "cpu",
    ) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        if optimizer is not None and ckpt.get("optimizer_state") is not None:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        return {
            "epoch": int(ckpt.get("epoch", 0)),
            "global_step": int(ckpt.get("global_step", 0)),
            "best_val_loss": ckpt.get("best_val_loss", None),
            "ema_state": ckpt.get("ema_state", None),
            "config": NN3UConfig.from_dict(ckpt["config"]) if "config" in ckpt else model.cfg,
        }
