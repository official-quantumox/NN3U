from __future__ import annotations

import argparse
import sys
import time
from typing import List, Optional

from dataloader.config import DataloaderConfig
from dataloader.dataset import NN3UDataLoader


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench_dataloader.py",
        description="Benchmark NN3U dataloader throughput (positions/sec and batches/sec)",
    )
    parser.add_argument("--data", nargs="+", required=True, help="Dataset path(s) or globs")
    parser.add_argument("--batch-size", type=int, default=16384, help="Batch size")
    parser.add_argument("--batches", type=int, default=50, help="Number of batches to measure")
    parser.add_argument("--num-workers", type=int, default=4, help="C++ worker threads")
    parser.add_argument("--shuffle-buffer", type=int, default=65536, help="Shuffle buffer size")
    parser.add_argument("--preload", action="store_true", help="Benchmark --preload in-memory CSR mode")
    parser.add_argument("--no-native", action="store_true", help="Force Python fallback")
    args = parser.parse_args(argv)

    cfg = DataloaderConfig(
        data_paths=tuple(args.data),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        shuffle_buffer=args.shuffle_buffer,
        cyclic=True,
        preload=args.preload,
        device="cpu",
    )

    t_init0 = time.perf_counter()
    dl = NN3UDataLoader(cfg, prefer_native=not args.no_native)
    t_init = time.perf_counter() - t_init0

    backend = "preload-CSR" if args.preload else ("native-C++" if dl.use_native else "python-fallback")
    print(f"Backend: {backend} | init={t_init:.3f}s | batch_size={args.batch_size}")

    t0 = time.perf_counter()
    total_pos = 0
    total_nnz = 0
    count = 0
    for batch in dl.iter_numpy():
        total_pos += len(batch["grid_ids"])
        total_nnz += len(batch["stm_indices"]) + len(batch["nstm_indices"])
        count += 1
        if count >= args.batches:
            break
    dt = max(1e-6, time.perf_counter() - t0)

    print(
        f"Measured {count} batches ({total_pos:,} positions) in {dt:.3f}s | "
        f"{total_pos / dt:,.0f} pos/s | {count / dt:.1f} batches/s | "
        f"avg_nnz_per_persp={total_nnz / max(1, 2 * total_pos):.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
