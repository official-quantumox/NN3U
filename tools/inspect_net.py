from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

import numpy as np

from model.format import FLAG_PAIRWISE_FT, FLAG_RESIDUAL_L2_L3, FLAG_SCRELU
from model.serialize import load_nn3u


def _fmt_stats(name: str, arr: np.ndarray) -> str:
    f = arr.astype(np.float64)
    zero_pct = 100.0 * float(np.count_nonzero(arr == 0)) / max(1, arr.size)
    return (
        f"  {name:<14} shape={str(tuple(arr.shape)):<16} dtype={str(arr.dtype):<6} "
        f"min={f.min():>8.1f} max={f.max():>8.1f} mean={f.mean():>7.2f} std={f.std():>7.2f} zero={zero_pct:>5.1f}%"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="inspect_net.py",
        description="Inspect a quantized .nn3u network file header and per-head layer statistics",
    )
    parser.add_argument("net", type=str, help="Path to .nn3u file")
    args = parser.parse_args(argv)

    path = Path(args.net)
    hdr, qnet = load_nn3u(path)
    act_name = "SCReLU" if (hdr.flags & FLAG_SCRELU) else "CReLU"
    pairwise = bool(hdr.flags & FLAG_PAIRWISE_FT)
    residual = bool(hdr.flags & FLAG_RESIDUAL_L2_L3)

    print(f"File:         {path} ({path.stat().st_size:,} bytes)")
    print(f"Magic/Ver:    {hdr.magic.decode('ascii')} v{hdr.version}")
    print(f"Arch Hash:    {hdr.arch_hash.decode('ascii', errors='ignore').rstrip(chr(0))}")
    print(f"Payload SHA:  {hdr.payload_sha256_prefix.decode('ascii', errors='ignore').rstrip(chr(0))}")
    print(f"Feature Hash: 0x{hdr.feature_hash:08x}")
    print(
        f"Topology:     In({hdr.primary_dim}) -> Dual-FT({hdr.ft_dim}) -> "
        f"L1({hdr.num_heads}x{hdr.l1_dim}) -> L2({hdr.num_heads}x{hdr.l2_dim}) -> "
        f"L3({hdr.num_heads}x{hdr.l3_dim}) -> Out({hdr.num_heads}x1)"
    )
    print(f"Flags:        act={act_name} pairwise_ft={pairwise} residual_l2_l3={residual}")
    print(f"Quantization: qa={hdr.qa} qb={hdr.qb} out_scale={hdr.out_scale}")
    print("Shared Feature Transformer:")
    print(_fmt_stats("ft.weight", qnet.ft_weight))
    print(_fmt_stats("ft.bias", qnet.ft_bias))

    grid_names = ("3x3", "4x4", "5x5")
    for h in range(hdr.num_heads):
        gname = grid_names[h] if h < len(grid_names) else f"head{h}"
        print(f"Head {h} ({gname}):")
        print(_fmt_stats("l1.weight", qnet.l1_weight[h]))
        print(_fmt_stats("l1.bias", qnet.l1_bias[h]))
        print(_fmt_stats("l2.weight", qnet.l2_weight[h]))
        print(_fmt_stats("l2.bias", qnet.l2_bias[h]))
        print(_fmt_stats("l3.weight", qnet.l3_weight[h]))
        print(_fmt_stats("l3.bias", qnet.l3_bias[h]))
        print(_fmt_stats("out.weight", qnet.out_weight[h]))
        print(_fmt_stats("out.bias", qnet.out_bias[h]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
