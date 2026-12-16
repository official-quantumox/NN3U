from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
from typing import List, Optional, Tuple

import numpy as np

from dataloader.config import DataloaderConfig
from model.config import (
    ArchitectureConfig,
    DEFAULT_GRID_SPECS,
    FeatureConfig,
    GridSpec,
    LossConfig,
    NN3UConfig,
    OptimizerConfig,
    QuantConfig,
    TrainConfig,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="NN3U Multi-Grid Ultimate Tic-Tac-Toe Neural Network Trainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g_data = parser.add_argument_group("Data & Loading")
    g_data.add_argument("--data", nargs="+", required=True, help="Training dataset path(s) or globs (.bin QOXD or .utttn)")
    g_data.add_argument("--val-data", nargs="+", default=None, help="Validation dataset path(s) or globs")
    g_data.add_argument("--preload", action="store_true", help="Load entire dataset into RAM as a compact CSR store before training")
    g_data.add_argument("--chunk-size", type=int, default=0, help="Positions per streaming shuffle chunk when not using --preload (0 = use --shuffle-buffer)")
    g_data.add_argument("--batch-size", type=int, default=16384, help="Training batch size")
    g_data.add_argument("--shuffle-buffer", type=int, default=65536, help="Reservoir shuffle buffer size for streaming mode")
    g_data.add_argument("--num-workers", type=int, default=4, help="Native C++ dataloader worker threads")
    g_data.add_argument("--queue-depth", type=int, default=8, help="Prefetch batch queue depth")
    g_data.add_argument("--drop-last", action="store_true", help="Drop incomplete trailing batches")
    g_data.add_argument("--no-native", action="store_true", help="Force pure-Python dataloader fallback instead of C++ library")
    g_data.add_argument("--no-pin-memory", action="store_true", help="Disable CUDA pinned host memory")

    g_arch = parser.add_argument_group("Architecture & Multi-Grid Heads")
    g_arch.add_argument("--ft-dim", type=int, default=512, help="Feature transformer width per perspective (multiple of 32)")
    g_arch.add_argument("--l1-dim", type=int, default=32, help="L1 neurons per grid head")
    g_arch.add_argument("--l2-dim", type=int, default=32, help="L2 neurons per grid head")
    g_arch.add_argument("--l3-dim", type=int, default=32, help="L3 neurons per grid head")
    g_arch.add_argument("--activation", choices=("screlu", "crelu"), default="screlu", help="Hidden activation function")
    g_arch.add_argument("--pairwise-ft", action="store_true", help="Enable pairwise feature transformer multiplication")
    g_arch.add_argument("--no-residual", action="store_true", help="Disable L2 -> L3 residual skip connection")
    g_arch.add_argument("--no-factorizer", action="store_true", help="Disable shared 32-feature cross-grid geometry factorizer")
    g_arch.add_argument("--freeze-heads", type=str, default="", help="Comma-separated grid head IDs to freeze (0=3x3, 1=4x4, 2=5x5)")
    g_arch.add_argument("--no-qat", action="store_true", help="Disable quantization-aware fake-quantization during training")

    g_loss = parser.add_argument_group("Loss & Centiboard Scaling")
    g_loss.add_argument("--wdl-lambda", type=float, default=0.5, help="Blend weight on game outcome WDL (1 - lambda on eval score)")
    g_loss.add_argument("--eval-power", type=float, default=2.0, help="Exponent for probability error loss (e.g. 2.0 MSE, 2.6 power)")
    g_loss.add_argument("--use-huber", action="store_true", help="Use Huber loss instead of power loss")
    g_loss.add_argument("--huber-delta", type=float, default=0.25, help="Delta threshold for Huber loss")
    g_loss.add_argument("--label-smoothing", type=float, default=0.0, help="Label smoothing factor for WDL targets")
    g_loss.add_argument("--grid-loss-weights", nargs=3, type=float, default=[1.0, 1.0, 1.0], metavar=("W3", "W4", "W5"), help="Per-grid loss weights for 3x3, 4x4, 5x5")
    g_loss.add_argument("--k-scales", nargs=3, type=float, default=[588.45, 887.95, 1450.0], metavar=("K3", "K4", "K5"), help="Calibrated Centiboard K scales for 3x3, 4x4, 5x5")

    g_opt = parser.add_argument_group("Optimizer & LR Schedule")
    g_opt.add_argument("--optimizer", choices=("adamw", "ranger"), default="adamw", help="Optimizer algorithm")
    g_opt.add_argument("--betas", nargs=2, type=float, default=None, metavar=("B1", "B2"), help="Optimizer beta1 beta2 (default: 0.9 0.999 for adamw, 0.95 0.999 for ranger)")
    g_opt.add_argument("--eps", type=float, default=None, help="Optimizer epsilon (default: 1e-8 for adamw, 1e-5 for ranger)")
    g_opt.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate")
    g_opt.add_argument("--min-lr", type=float, default=1e-5, help="Minimum learning rate after decay")
    g_opt.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for MLP head weights")
    g_opt.add_argument("--warmup-steps", type=int, default=1000, help="Linear LR warmup steps")
    g_opt.add_argument("--scheduler", choices=("cosine", "linear", "constant"), default="cosine", help="Learning rate schedule")
    g_opt.add_argument("--grad-clip", type=float, default=1.0, help="Max gradient L2 norm (0 = disabled)")
    g_opt.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")

    g_train = parser.add_argument_group("Training Loop & Hardware")
    g_train.add_argument("--epochs", type=int, default=100, help="Total training epochs")
    g_train.add_argument("--steps-per-epoch", type=int, default=5000, help="Optimizer steps per epoch")
    g_train.add_argument("--val-steps", type=int, default=100, help="Validation batches per evaluation")
    g_train.add_argument("--val-interval", type=int, default=1, help="Run validation every N epochs")
    g_train.add_argument("--ema-decay", type=float, default=0.999, help="EMA shadow weight decay (0 = disabled)")
    g_train.add_argument("--amp", choices=("bf16", "fp16", "none"), default="bf16", help="Automatic mixed precision mode")
    g_train.add_argument("--device", type=str, default="cuda", help="Compute device (cuda, cuda:0, cpu, mps)")
    g_train.add_argument("--compile", action="store_true", help="Enable torch.compile on NN3UNet")
    g_train.add_argument("--seed", type=int, default=20261210, help="Global RNG seed")
    g_train.add_argument("--early-stop-patience", type=int, default=0, help="Stop after N validation checks without loss improvement (0 = disabled)")
    g_train.add_argument("--early-stop-min-delta", type=float, default=1e-5, help="Minimum validation loss drop to reset early stopping")
    g_train.add_argument("--qat-start-epoch", type=int, default=0, help="Enable QAT starting at epoch N (0 = immediate unless --no-qat)")
    g_train.add_argument("--dead-neuron-interval", type=int, default=0, help="Audit near-dead FT neurons every N epochs (0 = disabled)")

    g_io = parser.add_argument_group("Checkpoints, Export & Logging")
    g_io.add_argument("--out-dir", type=str, default="runs/nn3u", help="Output directory for checkpoints, logs, and .nn3u nets")
    g_io.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt file to resume training")
    g_io.add_argument("--save-every", type=int, default=5, help="Save .pt checkpoint every N epochs (0 = only last/best)")
    g_io.add_argument("--export-every", type=int, default=0, help="Export quantized .nn3u every N epochs (0 = only at end)")
    g_io.add_argument("--no-export-final", action="store_true", help="Skip final quantized .nn3u export after training")
    g_io.add_argument("--log-interval", type=int, default=100, help="Print training metrics every N steps")
    g_io.add_argument("--no-jsonl", action="store_true", help="Disable writing metrics.jsonl log file")

    return parser


def _parse_frozen_heads(spec: str) -> List[int]:
    if not spec.strip():
        return []
    out: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok:
            out.append(int(tok))
    return out


def build_configs(args: argparse.Namespace) -> Tuple[NN3UConfig, DataloaderConfig, Optional[DataloaderConfig]]:
    grids = tuple(
        GridSpec(
            grid_id=g.grid_id,
            name=g.name,
            n=g.n,
            k_scale=float(args.k_scales[i]),
            cell_offset=g.cell_offset,
            miniboard_offset=g.miniboard_offset,
        )
        for i, g in enumerate(DEFAULT_GRID_SPECS)
    )
    model_cfg = NN3UConfig(
        grids=grids,
        features=FeatureConfig(use_factorizer=not args.no_factorizer),
        arch=ArchitectureConfig(
            ft_dim=args.ft_dim,
            l1_dim=args.l1_dim,
            l2_dim=args.l2_dim,
            l3_dim=args.l3_dim,
            activation=args.activation,
            use_pairwise_ft=args.pairwise_ft,
            residual_l2_l3=not args.no_residual,
        ),
        quant=QuantConfig(),
        loss=LossConfig(
            wdl_lambda=args.wdl_lambda,
            eval_power=args.eval_power,
            use_huber=args.use_huber,
            huber_delta=args.huber_delta,
            label_smoothing=args.label_smoothing,
            grid_loss_weights=(
                float(args.grid_loss_weights[0]),
                float(args.grid_loss_weights[1]),
                float(args.grid_loss_weights[2]),
            ),
        ),
        optimizer=OptimizerConfig(
            name=args.optimizer,
            lr=args.lr,
            min_lr=args.min_lr,
            weight_decay=args.weight_decay,
            betas=(
                (float(args.betas[0]), float(args.betas[1]))
                if args.betas is not None
                else ((0.95, 0.999) if args.optimizer == "ranger" else (0.9, 0.999))
            ),
            eps=(
                float(args.eps)
                if args.eps is not None
                else (1e-5 if args.optimizer == "ranger" else 1e-8)
            ),
            grad_clip_norm=args.grad_clip,
            warmup_steps=args.warmup_steps,
            scheduler=args.scheduler,
        ),
        train=TrainConfig(
            batch_size=args.batch_size,
            epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            val_interval=args.val_interval,
            checkpoint_interval=args.save_every,
            ema_decay=args.ema_decay,
            amp_dtype=args.amp,
            seed=args.seed,
            num_workers=args.num_workers,
        ),
    )
    model_cfg.validate()

    train_dl_cfg = DataloaderConfig(
        data_paths=tuple(args.data),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        queue_depth=args.queue_depth,
        shuffle_buffer=args.shuffle_buffer,
        seed=args.seed,
        cyclic=True,
        include_virtual=not args.no_factorizer,
        pin_memory=not args.no_pin_memory,
        device=args.device,
        preload=args.preload,
        chunk_size=max(0, args.chunk_size),
        drop_last=args.drop_last,
    )

    val_dl_cfg: Optional[DataloaderConfig] = None
    if args.val_data:
        val_dl_cfg = DataloaderConfig(
            data_paths=tuple(args.val_data),
            batch_size=args.batch_size,
            num_workers=max(1, args.num_workers // 2),
            queue_depth=4,
            shuffle_buffer=1,
            seed=args.seed + 1,
            cyclic=False,
            include_virtual=not args.no_factorizer,
            pin_memory=not args.no_pin_memory,
            device=args.device,
            preload=args.preload,
            chunk_size=max(0, args.chunk_size),
            drop_last=False,
        )

    return model_cfg, train_dl_cfg, val_dl_cfg


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    import torch
    from dataloader.dataset import NN3UDataLoader
    from model.nn3u import NN3UNet
    from trainer.callbacks import (
        DeadNeuronMonitorCallback,
        EarlyStoppingCallback,
        NaNGuardCallback,
        QATScheduleCallback,
    )
    from trainer.engine import NN3UTrainer

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model_cfg, train_dl_cfg, val_dl_cfg = build_configs(args)
    prefer_native = not args.no_native

    mode_str = "preload-RAM" if args.preload else (
        f"chunked(chunk={args.chunk_size})" if args.chunk_size > 0 else f"streaming(buf={args.shuffle_buffer})"
    )
    print(
        f"NN3U Trainer | arch={model_cfg.architecture_hash()} | "
        f"FT({model_cfg.arch.ft_dim}) -> L1(3x{model_cfg.arch.l1_dim}) -> "
        f"L2(3x{model_cfg.arch.l2_dim}) -> L3(3x{model_cfg.arch.l3_dim}) -> Out(3x1) | "
        f"params={model_cfg.arch.total_param_count(model_cfg.features.total_dim):,} | mode={mode_str}",
        flush=True,
    )

    train_loader = NN3UDataLoader(train_dl_cfg, model_cfg=model_cfg, prefer_native=prefer_native)
    if args.preload:
        print(f"Preloaded {train_loader.preloaded_count:,} training positions into RAM", flush=True)

    val_loader = None
    if val_dl_cfg is not None:
        val_loader = NN3UDataLoader(val_dl_cfg, model_cfg=model_cfg, prefer_native=prefer_native)
        if args.preload:
            print(f"Preloaded {val_loader.preloaded_count:,} validation positions into RAM", flush=True)

    model = NN3UNet(model_cfg, qat_enabled=not args.no_qat)
    frozen = _parse_frozen_heads(args.freeze_heads)
    if frozen:
        model.freeze_heads(frozen)

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    callbacks = [NaNGuardCallback()]
    if args.early_stop_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                patience=args.early_stop_patience,
                min_delta=args.early_stop_min_delta,
            )
        )
    if not args.no_qat and args.qat_start_epoch > 0:
        callbacks.append(QATScheduleCallback(start_epoch=args.qat_start_epoch))
    if args.dead_neuron_interval > 0:
        callbacks.append(DeadNeuronMonitorCallback(every_n_epochs=args.dead_neuron_interval))

    trainer = NN3UTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        out_dir=Path(args.out_dir),
        device=args.device,
        amp_mode=args.amp,
        grad_accum=args.grad_accum,
        log_interval=args.log_interval,
        val_steps=args.val_steps,
        save_every=args.save_every,
        export_every=args.export_every,
        jsonl_log=not args.no_jsonl,
        callbacks=callbacks,
    )

    if args.resume:
        trainer.resume(Path(args.resume))

    trainer.fit(export_final_nn3u=not args.no_export_final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
