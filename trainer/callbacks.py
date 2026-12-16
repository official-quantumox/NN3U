from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence


class Callback:
    def on_train_start(self, trainer: Any) -> None:
        pass

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        pass

    def on_step_end(
        self,
        trainer: Any,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
        lr: float,
    ) -> None:
        pass

    def on_validation_end(
        self,
        trainer: Any,
        epoch: int,
        val_metrics: Dict[str, float],
    ) -> None:
        pass

    def on_epoch_end(
        self,
        trainer: Any,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ) -> None:
        pass

    def on_train_end(self, trainer: Any) -> None:
        pass


class CallbackList:
    def __init__(self, callbacks: Optional[Sequence[Callback]] = None) -> None:
        self.callbacks: List[Callback] = list(callbacks) if callbacks else []

    def append(self, cb: Callback) -> None:
        self.callbacks.append(cb)

    def extend(self, cbs: Iterable[Callback]) -> None:
        self.callbacks.extend(cbs)

    def __len__(self) -> int:
        return len(self.callbacks)

    def on_train_start(self, trainer: Any) -> None:
        for cb in self.callbacks:
            cb.on_train_start(trainer)

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        for cb in self.callbacks:
            cb.on_epoch_start(trainer, epoch)

    def on_step_end(
        self,
        trainer: Any,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
        lr: float,
    ) -> None:
        for cb in self.callbacks:
            cb.on_step_end(trainer, epoch, step, metrics, lr)

    def on_validation_end(
        self,
        trainer: Any,
        epoch: int,
        val_metrics: Dict[str, float],
    ) -> None:
        for cb in self.callbacks:
            cb.on_validation_end(trainer, epoch, val_metrics)

    def on_epoch_end(
        self,
        trainer: Any,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ) -> None:
        for cb in self.callbacks:
            cb.on_epoch_end(trainer, epoch, train_metrics, val_metrics)

    def on_train_end(self, trainer: Any) -> None:
        for cb in self.callbacks:
            cb.on_train_end(trainer)


class NaNGuardCallback(Callback):
    def __init__(self, monitor: str = "loss", raise_on_error: bool = False) -> None:
        self.monitor = monitor
        self.raise_on_error = bool(raise_on_error)

    def on_step_end(
        self,
        trainer: Any,
        epoch: int,
        step: int,
        metrics: Dict[str, float],
        lr: float,
    ) -> None:
        val = metrics.get(self.monitor)
        if val is not None and not math.isfinite(float(val)):
            msg = f"[nan-guard] non-finite {self.monitor}={val} at ep={epoch} step={step} lr={lr:.2e}"
            if self.raise_on_error:
                raise FloatingPointError(msg)
            print(msg + " — stopping training cleanly", flush=True)
            trainer.should_stop = True


class EarlyStoppingCallback(Callback):
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 1e-5,
        monitor: str = "loss",
    ) -> None:
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self.monitor = monitor
        self.best_value: Optional[float] = None
        self.bad_epochs: int = 0

    def on_validation_end(
        self,
        trainer: Any,
        epoch: int,
        val_metrics: Dict[str, float],
    ) -> None:
        val = val_metrics.get(self.monitor)
        if val is None or not math.isfinite(float(val)):
            return
        cur = float(val)
        if self.best_value is None or cur < (self.best_value - self.min_delta):
            self.best_value = cur
            self.bad_epochs = 0
            return
        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            print(
                f"[early-stop] ep={epoch} no {self.monitor} improvement for "
                f"{self.bad_epochs} checks (best={self.best_value:.6f})",
                flush=True,
            )
            trainer.should_stop = True


class QATScheduleCallback(Callback):
    def __init__(self, start_epoch: int) -> None:
        self.start_epoch = max(1, int(start_epoch))
        self._activated = False

    def on_train_start(self, trainer: Any) -> None:
        if trainer.start_epoch + 1 < self.start_epoch:
            trainer.model.set_qat(False)
            self._activated = False
        else:
            trainer.model.set_qat(True)
            self._activated = True

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        if not self._activated and epoch >= self.start_epoch:
            trainer.model.set_qat(True)
            self._activated = True
            print(f"[qat] enabled quantization-aware training at ep={epoch}", flush=True)


class DeadNeuronMonitorCallback(Callback):
    def __init__(self, every_n_epochs: int = 5, norm_threshold: float = 1e-3) -> None:
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.norm_threshold = float(norm_threshold)

    def on_epoch_end(
        self,
        trainer: Any,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Dict[str, float],
    ) -> None:
        if (epoch % self.every_n_epochs) != 0:
            return
        ft = getattr(trainer.model, "ft", None)
        if ft is None or not hasattr(ft, "weight"):
            return
        w = ft.weight.detach()
        col_norms = w.float().norm(dim=0)
        dead = int((col_norms < self.norm_threshold).sum().item())
        total = int(col_norms.numel())
        clip_lim = float(getattr(ft, "weight_clip", 0.0))
        clipped_pct = 0.0
        if clip_lim > 0.0:
            clipped_pct = 100.0 * float((w.abs() >= (clip_lim - 1e-4)).float().mean().item())
        print(
            f"[ft-audit] ep={epoch} near_dead={dead}/{total} "
            f"col_norm_min={col_norms.min().item():.4f} clipped={clipped_pct:.2f}%",
            flush=True,
        )


__all__ = [
    "Callback",
    "CallbackList",
    "NaNGuardCallback",
    "EarlyStoppingCallback",
    "QATScheduleCallback",
    "DeadNeuronMonitorCallback",
]
