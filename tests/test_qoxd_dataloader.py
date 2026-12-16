from __future__ import annotations

from pathlib import Path
import struct

import numpy as np

from dataloader._native import find_native_library
from dataloader.config import DataloaderConfig
from dataloader.dataset import NN3UDataLoader


def _write_sample_files(tmp_path: Path):
    utttn_file = tmp_path / "sample.utttn"
    utttn_file.write_text(
        "9/3X3O1/9/4OX3/1O2X4/3X5/9/1O7/9 x - 5 | 262 | 1.0\n"
        "2X6/1O7/9/3XO4/4X4/5O3/9/6X2/7O1 x 9* 4 | 70 | 0.5\n"
    )

    bin_file = tmp_path / "sample.bin"
    with bin_file.open("wb") as f:
        for grid_n in (3, 4, 5):
            n2 = grid_n * grid_n
            hdr = struct.pack("<4sHBBIQ", b"QOXD", 1, grid_n, 2, 1, 99)
            xb = [0] * n2
            ob = [0] * n2
            xb[0] = (1 << 0) | (1 << 1)
            ob[1] = (1 << 0) | (1 << grid_n)
            pref = struct.pack("<HhBBIII", 5, 42, 0, 0, 1 << 2, 0, 0)
            f.write(hdr + pref + struct.pack(f"<{n2}I", *xb) + struct.pack(f"<{n2}I", *ob))
    return utttn_file, bin_file


def test_python_streaming_and_preload(tmp_path: Path) -> None:
    utttn_file, bin_file = _write_sample_files(tmp_path)

    for fp, expected_n in ((utttn_file, 2), (bin_file, 3)):
        cfg_stream = DataloaderConfig(
            data_paths=(str(fp),),
            batch_size=2,
            shuffle_buffer=1,
            cyclic=False,
            preload=False,
            seed=11,
        )
        dl_stream = NN3UDataLoader(cfg_stream, prefer_native=False)
        batches = list(dl_stream.iter_numpy())
        assert sum(len(b["grid_ids"]) for b in batches) == expected_n

        cfg_pre = DataloaderConfig(
            data_paths=(str(fp),),
            batch_size=2,
            cyclic=False,
            preload=True,
            seed=11,
        )
        dl_pre = NN3UDataLoader(cfg_pre, prefer_native=False)
        assert dl_pre.preloaded_count == expected_n
        pre_batches = list(dl_pre.iter_numpy())
        assert sum(len(b["grid_ids"]) for b in pre_batches) == expected_n


def test_native_vs_python_parity_if_built(tmp_path: Path) -> None:
    if find_native_library() is None:
        return
    utttn_file, bin_file = _write_sample_files(tmp_path)
    for fp in (utttn_file, bin_file):
        cfg = DataloaderConfig(
            data_paths=(str(fp),),
            batch_size=16,
            num_workers=1,
            queue_depth=4,
            shuffle_buffer=1,
            seed=42,
            cyclic=False,
        )
        b_cpp = next(NN3UDataLoader(cfg, prefer_native=True).iter_numpy())
        b_py = next(NN3UDataLoader(cfg, prefer_native=False).iter_numpy())
        for k in ("stm_indices", "stm_offsets", "nstm_indices", "nstm_offsets", "grid_ids", "score_cb", "wdl"):
            assert np.array_equal(b_cpp[k], b_py[k])
