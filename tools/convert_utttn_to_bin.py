from __future__ import annotations

import argparse
from pathlib import Path
import struct
import sys
from typing import Dict, List, Optional, Tuple

from dataloader.dataset import QOXD_HEADER_STRUCT, QOXD_PLY_STRUCT, _parse_utttn_py
from model.modules.features.base import PositionState


def convert_utttn_to_qoxd(
    input_paths: List[Path],
    output_path: Path,
    chunk_plies: int = 64,
) -> Tuple[int, Dict[int, int]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    counts_by_n: Dict[int, int] = {3: 0, 4: 0, 5: 0}
    buckets: Dict[Tuple[int, int], List[Tuple[PositionState, int]]] = {}

    def flush_bucket(out_f, grid_n: int, wdl_code: int, items: List[Tuple[PositionState, int]], seed: int) -> None:
        if not items:
            return
        n2 = grid_n * grid_n
        hdr = QOXD_HEADER_STRUCT.pack(b"QOXD", 1, grid_n, wdl_code, len(items), seed)
        out_f.write(hdr)
        board_fmt = f"<{n2}I"
        for st, sc_cb in items:
            pref = QOXD_PLY_STRUCT.pack(
                0,
                max(-32000, min(32000, sc_cb)),
                st.side_to_move,
                st.target_miniboard,
                st.macro_x,
                st.macro_o,
                st.macro_draw,
            )
            out_f.write(pref)
            out_f.write(struct.pack(board_fmt, *st.x_boards))
            out_f.write(struct.pack(board_fmt, *st.o_boards))

    seed_counter = 1
    with output_path.open("wb") as out_f:
        for ip in input_paths:
            with ip.open("r", encoding="utf-8", errors="ignore") as in_f:
                for line in in_f:
                    parsed = _parse_utttn_py(line)
                    if parsed is None:
                        continue
                    st, sc_cb, wdl = parsed
                    wdl_x = wdl if st.side_to_move == 0 else (1.0 - wdl)
                    wdl_code = 2 if wdl_x >= 0.75 else (0 if wdl_x <= 0.25 else 1)
                    key = (st.n, wdl_code)
                    buf = buckets.setdefault(key, [])
                    buf.append((st, int(round(sc_cb))))
                    total += 1
                    counts_by_n[st.n] = counts_by_n.get(st.n, 0) + 1
                    if len(buf) >= chunk_plies:
                        flush_bucket(out_f, st.n, wdl_code, buf, seed_counter)
                        seed_counter += 1
                        buf.clear()

        for (grid_n, wdl_code), buf in buckets.items():
            if buf:
                flush_bucket(out_f, grid_n, wdl_code, buf, seed_counter)
                seed_counter += 1
                buf.clear()

    return total, counts_by_n


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="convert_utttn_to_bin.py",
        description="Convert .utttn text datasets into packed QuantumOX QOXD .bin format",
    )
    parser.add_argument("--input", nargs="+", required=True, help="Input .utttn file(s)")
    parser.add_argument("--output", required=True, help="Output QOXD .bin file path")
    parser.add_argument("--chunk-plies", type=int, default=64, help="Positions packed per QOXD block")
    args = parser.parse_args(argv)

    in_paths = [Path(p) for p in args.input]
    out_path = Path(args.output)
    total, counts = convert_utttn_to_qoxd(in_paths, out_path, chunk_plies=max(1, args.chunk_plies))
    print(
        f"Converted {total:,} positions -> {out_path} "
        f"(3x3={counts[3]:,}, 4x4={counts[4]:,}, 5x5={counts[5]:,})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
