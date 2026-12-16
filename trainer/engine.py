from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import time
from typing import Dict, Optional, Sequence

import torch

from dataloader.dataset import NN3UDataLoader
from model.losses.wdl_cb import WDLCentiboardLoss
from model.nn3u import NN3UNet
from model.optimizers.lr_scheduler import WarmupLRScheduler
from model.optimizers import build_optimizer
from trainer.callbacks import Callback, CallbackList
from trainer.checkpoint_writer import CheckpointWriter
from trainer.loggers import TrainingLogger


class NN3UTrainer:
    def __init__(
        self,
        model: NN3UNet,
        train_loader: NN3UDataLoader,
        val_loader: Optional[NN3UDataLoader],
        out_dir: Path,
        device: str = "cuda",
        amp_mode: str = "bf16",
        grad_accum: int = 1,
        log_interval: int = 100,
        val_steps: int = 100,
        save_every: int = 5,
        export_every: int = 0,
        jsonl_log: bool = True,
        callbacks: Optional[Sequence[Callback]] = None,
    ) -> None:
        self.cfg = model.cfg
        self.use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.device = torch.device(device if (self.use_cuda or device != "cuda") else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.grad_accum = max(1, int(grad_accum))
        self.log_interval = max(1, int(log_interval))
        self.val_steps = max(1, int(val_steps))
        self.save_every = max(0, int(save_every))
        self.export_every = max(0, int(export_every))

        self.amp_mode = amp_mode.lower()
        self.use_amp = self.use_cuda and self.amp_mode in ("bf16", "fp16")
        self.amp_dtype = torch.bfloat16 if self.amp_mode == "bf16" else torch.float16
        self.scaler = torch.cuda.amp.GradScaler(enabled=(self.use_cuda and self.amp_mode == "fp16"))

        self.criterion = WDLCentiboardLoss(self.cfg).to(self.device)
        self.optimizer = build_optimizer(self.model.param_groups(), self.cfg.optimizer)
        total_steps = self.cfg.train.epochs * self.cfg.train.steps_per_epoch
        self.scheduler = WarmupLRScheduler(
            self.optimizer,
            total_steps=total_steps,
            warmup_steps=self.cfg.optimizer.warmup_steps,
            min_lr=self.cfg.optimizer.min_lr,
            mode=self.cfg.optimizer.scheduler,
        )

        self.ema_decay = float(self.cfg.train.ema_decay)
        self.ema_state: Optional[Dict[str, torch.Tensor]] = None
        if self.ema_decay > 0.0:
            self.ema_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}

        self.ckpt_writer = CheckpointWriter(out_dir)
        self.logger = TrainingLogger(out_dir / "metrics.jsonl" if jsonl_log else None)
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss: Optional[float] = None
        self.callbacks = CallbackList(callbacks)
        self.should_stop: bool = False

    def resume(self, ckpt_path: Path) -> None:
        info = CheckpointWriter.load_checkpoint(
            ckpt_path,
            self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            map_location=str(self.device),
        )
        self.start_epoch = info["epoch"]
        self.global_step = info["global_step"]
        self.best_val_loss = info["best_val_loss"]
        if info["ema_state"] is not None:
            self.ema_state = {k: v.to(self.device) for k, v in info["ema_state"].items()}

    @torch.no_grad()
    def _update_ema(self) -> None:
        if self.ema_state is None:
            return
        d = self.ema_decay
        for k, v in self.model.state_dict().items():
            if k in self.ema_state and v.is_floating_point():
                self.ema_state[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.ema_state[k] = v.detach().clone()

    def _autocast_ctx(self):
        if self.use_amp:
            return torch.cuda.amp.autocast(dtype=self.amp_dtype)
        return nullcontext()

    @torch.no_grad()
    def validate(self, epoch: int) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        totals: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        t0 = time.perf_counter()
        seen_pos = 0

        it = iter(self.val_loader)
        for _ in range(self.val_steps):
            try:
                batch = next(it)
            except StopIteration:
                break
            with self._autocast_ctx():
                pred = self.model(
                    batch["stm_indices"],
                    batch["stm_offsets"],
                    batch["nstm_indices"],
                    batch["nstm_offsets"],
                    batch["grid_ids"],
                )
                _, metrics = self.criterion(pred, batch["score_cb"], batch["wdl"], batch["grid_ids"])
            seen_pos += int(batch["grid_ids"].numel())
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v
                counts[k] = counts.get(k, 0) + 1

        avg = {k: totals[k] / max(1, counts[k]) for k in totals}
        dt = max(1e-6, time.perf_counter() - t0)
        self.logger.log_step(
            epoch=epoch,
            total_epochs=self.cfg.train.epochs,
            step=self.global_step,
            total_steps=self.cfg.train.epochs * self.cfg.train.steps_per_epoch,
            lr=self.optimizer.param_groups[0]["lr"],
            pos_per_sec=seen_pos / dt,
            metrics=avg,
            phase="val",
        )
        self.model.train()
        return avg

    def fit(self, export_final_nn3u: bool = True) -> Optional[Path]:
        self.model.train()
        total_steps = self.cfg.train.epochs * self.cfg.train.steps_per_epoch
        train_iter = iter(self.train_loader)
        grad_clip = float(self.cfg.optimizer.grad_clip_norm)
        self.should_stop = False
        self.callbacks.on_train_start(self)

        for epoch in range(self.start_epoch + 1, self.cfg.train.epochs + 1):
            if self.should_stop:
                break
            self.callbacks.on_epoch_start(self, epoch)
            ep_t0 = time.perf_counter()
            ep_pos = 0
            ep_metrics: Dict[str, float] = {}
            ep_counts: Dict[str, int] = {}
            win_t0 = ep_t0
            win_pos = 0
            acc_metrics: Dict[str, float] = {}
            acc_counts: Dict[str, int] = {}
            last_lr = self.optimizer.param_groups[0]["lr"]

            for ep_step in range(1, self.cfg.train.steps_per_epoch + 1):
                self.optimizer.zero_grad(set_to_none=True)
                step_metrics: Dict[str, float] = {}

                for _a in range(self.grad_accum):
                    try:
                        batch = next(train_iter)
                    except StopIteration:
                        train_iter = iter(self.train_loader)
                        batch = next(train_iter)

                    with self._autocast_ctx():
                        pred = self.model(
                            batch["stm_indices"],
                            batch["stm_offsets"],
                            batch["nstm_indices"],
                            batch["nstm_offsets"],
                            batch["grid_ids"],
                        )
                        loss, metrics = self.criterion(pred, batch["score_cb"], batch["wdl"], batch["grid_ids"])
                        scaled_loss = loss / float(self.grad_accum)

                    self.scaler.scale(scaled_loss).backward()
                    b_sz = int(batch["grid_ids"].numel())
                    win_pos += b_sz
                    ep_pos += b_sz
                    step_metrics = metrics

                self.scaler.unscale_(self.optimizer)
                self.model.apply_head_freeze_mask_()
                if grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.model.restore_frozen_heads_()
                self.model.clip_weights_()
                lr = self.scheduler.step()
                self._update_ema()
                self.global_step += 1
                self.callbacks.on_step_end(self, epoch, self.global_step, step_metrics, lr)

                last_lr = lr
                for k, v in step_metrics.items():
                    acc_metrics[k] = acc_metrics.get(k, 0.0) + v
                    acc_counts[k] = acc_counts.get(k, 0) + 1
                    ep_metrics[k] = ep_metrics.get(k, 0.0) + v
                    ep_counts[k] = ep_counts.get(k, 0) + 1

                now = time.perf_counter()
                ep_dt = max(1e-6, now - ep_t0)
                steps_left = max(0, self.cfg.train.steps_per_epoch - ep_step)
                ep_eta = (ep_dt / ep_step) * steps_left

                if (self.global_step % self.log_interval) == 0:
                    dt = max(1e-6, now - win_t0)
                    avg = {k: acc_metrics[k] / max(1, acc_counts[k]) for k in acc_metrics}
                    self.logger.log_step(
                        epoch=epoch,
                        total_epochs=self.cfg.train.epochs,
                        step=self.global_step,
                        total_steps=total_steps,
                        lr=lr,
                        pos_per_sec=win_pos / dt,
                        metrics=avg,
                        phase="train",
                        eta_s=ep_eta,
                    )
                    win_t0 = time.perf_counter()
                    win_pos = 0
                    acc_metrics.clear()
                    acc_counts.clear()
                else:
                    avg = {k: ep_metrics[k] / max(1, ep_counts[k]) for k in ep_metrics}
                    self.logger.log_progress(
                        epoch=epoch,
                        total_epochs=self.cfg.train.epochs,
                        epoch_step=ep_step,
                        steps_per_epoch=self.cfg.train.steps_per_epoch,
                        lr=lr,
                        pos_per_sec=ep_pos / ep_dt if ep_pos > 0 else win_pos / ep_dt,
                        metrics=avg,
                        eta_s=ep_eta,
                    )
                if self.should_stop:
                    break

            ep_dt = max(1e-6, time.perf_counter() - ep_t0)
            ep_avg = {k: ep_metrics[k] / max(1, ep_counts[k]) for k in ep_metrics}
            self.logger.log_step(
                epoch=epoch,
                total_epochs=self.cfg.train.epochs,
                step=self.global_step,
                total_steps=total_steps,
                lr=last_lr,
                pos_per_sec=(ep_pos if ep_pos > 0 else self.cfg.train.steps_per_epoch * self.cfg.train.batch_size) / ep_dt,
                metrics=ep_avg,
                phase="epoch",
            )

            val_m: Dict[str, float] = {}
            if not self.should_stop and self.val_loader is not None and (epoch % max(1, self.cfg.train.val_interval)) == 0:
                val_m = self.validate(epoch)
                self.callbacks.on_validation_end(self, epoch, val_m)
                vloss = val_m.get("loss")
                if vloss is not None and (self.best_val_loss is None or vloss < self.best_val_loss):
                    self.best_val_loss = vloss
                    self.ckpt_writer.save_checkpoint(
                        "best",
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        epoch,
                        self.global_step,
                        ema_state=self.ema_state,
                        best_val_loss=self.best_val_loss,
                    )

            if self.save_every > 0 and (epoch % self.save_every) == 0:
                self.ckpt_writer.save_checkpoint(
                    f"ep{epoch:04d}",
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch,
                    self.global_step,
                    ema_state=self.ema_state,
                    best_val_loss=self.best_val_loss,
                )

            if self.export_every > 0 and (epoch % self.export_every) == 0:
                exported = self.ckpt_writer.export_nn3u(self.model, ema_state=self.ema_state)
                print(f"[export] ep={epoch} saved {exported}", flush=True)

            self.callbacks.on_epoch_end(self, epoch, ep_avg, val_m)
            if self.should_stop:
                break

        self.callbacks.on_train_end(self)
        self.ckpt_writer.save_checkpoint(
            "last",
            self.model,
            self.optimizer,
            self.scheduler,
            self.cfg.train.epochs,
            self.global_step,
            ema_state=self.ema_state,
            best_val_loss=self.best_val_loss,
        )

        if export_final_nn3u:
            out_net = self.ckpt_writer.export_nn3u(self.model, ema_state=self.ema_state)
            print(f"[export] final quantized network saved to {out_net}", flush=True)
            return out_net
        return None
