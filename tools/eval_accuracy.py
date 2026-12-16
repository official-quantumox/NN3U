from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np

from dataloader.config import DataloaderConfig
from dataloader.dataset import NN3UDataLoader
from model.config import DEFAULT_GRID_SPECS
from model.quantize import quantized_eval_cb
from model.serialize import load_nn3u


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval_accuracy.py",
        description="Audit quantized .nn3u predictions against dataset targets",
    )
    parser.add_argument("--net", required=True, help="Path to quantized .nn3u file")
    parser.add_argument("--data", nargs="+", required=True, help="Validation dataset path(s) or globs")
    parser.add_argument("--max-positions", type=int, default=10000, help="Maximum positions to evaluate")
    parser.add_argument("--no-native", action="store_true", help="Force Python dataloader fallback")
    args = parser.parse_args(argv)

    hdr, qnet = load_nn3u(Path(args.net))
    cfg = DataloaderConfig(
        data_paths=tuple(args.data),
        batch_size=1024,
        num_workers=1,
        shuffle_buffer=1,
        cyclic=False,
        include_virtual=False,
        device="cpu",
    )
    dl = NN3UDataLoader(cfg, prefer_native=not args.no_native)

    cb_err: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    wdl_err: Dict[int, List[float]] = {0: [], 1: [], 2: []}
    k_by_gid = {g.grid_id: g.k_scale for g in DEFAULT_GRID_SPECS}

    seen = 0
    for batch in dl.iter_numpy():
        b = len(batch["grid_ids"])
        s_idx = batch["stm_indices"]
        s_off = batch["stm_offsets"]
        n_idx = batch["nstm_indices"]
        n_off = batch["nstm_offsets"]
        gids = batch["grid_ids"]
        scores = batch["score_cb"]
        wdls = batch["wdl"]

        for i in range(b):
            if seen >= args.max_positions:
                break
            s_a = int(s_off[i])
            s_b = int(s_off[i + 1]) if (i + 1 < b) else len(s_idx)
            n_a = int(n_off[i])
            n_b = int(n_off[i + 1]) if (i + 1 < b) else len(n_idx)
            gid = int(gids[i])
            pred_cb = quantized_eval_cb(qnet, s_idx[s_a:s_b], n_idx[n_a:n_b], gid)
            cb_err[gid].append(abs(pred_cb - float(scores[i])))
            pred_p = _sigmoid(pred_cb * 4.0 / k_by_gid[gid])
            wdl_err[gid].append(abs(pred_p - float(wdls[i])))
            seen += 1
        if seen >= args.max_positions:
            break

    print(f"Evaluated {seen:,} positions on {args.net} (arch={hdr.arch_hash.decode('ascii', errors='ignore').rstrip(chr(0))})")
    for g in DEFAULT_GRID_SPECS:
        ce = cb_err[g.grid_id]
        we = wdl_err[g.grid_id]
        if not ce:
            continue
        print(
            f"  Grid {g.name}: n={len(ce):,} | "
            f"cb_MAE={float(np.mean(ce)):.2f} | "
            f"cb_RMSE={float(np.sqrt(np.mean(np.square(ce)))):.2f} | "
            f"wdl_MAE={float(np.mean(we)):.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
