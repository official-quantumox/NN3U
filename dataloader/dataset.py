from __future__ import annotations

import random
import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from _native import NativeBatchStream, find_native_library
from config import DataloaderConfig
from model.config import NN3UConfig
from model.modules.features.base import LINE_MASKS_BY_N, PositionState
from model.modules.features.feature_set import UTTTFeatureSet


QOXD_HEADER_STRUCT = struct.Struct("<4sHBBIQ")
QOXD_PLY_STRUCT = struct.Struct("<HhBBIII")


def _parse_utttn_py(line: str) -> Optional[Tuple[PositionState, float, float]]:
    s = line.strip()
    if not s:
        return None
    parts = s.split("|")
    tokens = parts[0].strip().split()
    if len(tokens) < 4:
        return None
    rows = tokens[0].split("/")
    side_len = len(rows)
    n = 3 if side_len == 9 else (4 if side_len == 16 else (5 if side_len == 25 else 0))
    if n == 0:
        return None
    gid = n - 3
    n2 = n * n
    xb = [0] * n2
    ob = [0] * n2
    for gr, rstr in enumerate(rows):
        gc = 0
        i = 0
        while i < len(rstr):
            ch = rstr[i]
            if ch.isdigit():
                run = 0
                while i < len(rstr) and rstr[i].isdigit():
                    run = run * 10 + (ord(rstr[i]) - 48)
                    i += 1
                gc += run
            else:
                mb = (gr // n) * n + (gc // n)
                lc = (gr % n) * n + (gc % n)
                if ch in ("X", "x"):
                    xb[mb] |= 1 << lc
                elif ch in ("O", "o"):
                    ob[mb] |= 1 << lc
                else:
                    return None
                gc += 1
                i += 1
        if gc != side_len:
            return None

    side = 0 if tokens[1].lower() == "x" else 1
    tgt_tok = tokens[2]
    if tgt_tok == "-":
        target = 255
    else:
        target = int(tgt_tok.rstrip("*")) - 1

    mx = 0
    mo = 0
    md = 0
    full_mask = (1 << n2) - 1
    lines = LINE_MASKS_BY_N[n]
    for mb in range(n2):
        xw = any((xb[mb] & lm) == lm for lm in lines)
        ow = any((ob[mb] & lm) == lm for lm in lines)
        if xw:
            mx |= 1 << mb
        elif ow:
            mo |= 1 << mb
        elif (xb[mb] | ob[mb]) == full_mask:
            md |= 1 << mb

    score_cb = float(int(parts[1].strip())) if len(parts) >= 2 and parts[1].strip() else 0.0
    wdl = float(parts[2].strip()) if len(parts) >= 3 and parts[2].strip() else 0.5
    state = PositionState(
        grid_id=gid,
        n=n,
        side_to_move=side,
        target_miniboard=target,
        x_boards=tuple(xb),
        o_boards=tuple(ob),
        macro_x=mx,
        macro_o=mo,
        macro_draw=md,
    )
    return state, score_cb, wdl


def _iter_python_samples(file_paths: List[str], cyclic: bool) -> Iterator[Tuple[PositionState, float, float]]:
    while True:
        yielded_any = False
        for fp in file_paths:
            p = Path(fp)
            if not p.is_file():
                continue
            with p.open("rb") as f:
                magic = f.read(4)
                f.seek(0)
                if magic == b"QOXD":
                    while True:
                        hbytes = f.read(QOXD_HEADER_STRUCT.size)
                        if len(hbytes) < QOXD_HEADER_STRUCT.size:
                            break
                        m, _ver, grid_n, wdl_code, num_plies, _seed = QOXD_HEADER_STRUCT.unpack(hbytes)
                        if m != b"QOXD" or grid_n not in (3, 4, 5):
                            break
                        gid = grid_n - 3
                        n2 = grid_n * grid_n
                        wdl_x = 1.0 if wdl_code == 2 else (0.0 if wdl_code == 0 else 0.5)
                        board_fmt = f"<{n2}I"
                        board_bytes = n2 * 4
                        for _ in range(num_plies):
                            pbytes = f.read(QOXD_PLY_STRUCT.size)
                            if len(pbytes) < QOXD_PLY_STRUCT.size:
                                break
                            _mv, sc_cb, side, target, mx, mo, md = QOXD_PLY_STRUCT.unpack(pbytes)
                            xb_raw = f.read(board_bytes)
                            ob_raw = f.read(board_bytes)
                            if len(xb_raw) < board_bytes or len(ob_raw) < board_bytes:
                                break
                            xb = struct.unpack(board_fmt, xb_raw)
                            ob = struct.unpack(board_fmt, ob_raw)
                            wdl = wdl_x if side == 0 else (1.0 - wdl_x)
                            state = PositionState(
                                grid_id=gid,
                                n=grid_n,
                                side_to_move=side,
                                target_miniboard=target,
                                x_boards=xb,
                                o_boards=ob,
                                macro_x=mx,
                                macro_o=mo,
                                macro_draw=md,
                            )
                            yielded_any = True
                            yield state, float(sc_cb), wdl
                else:
                    for raw_line in f:
                        parsed = _parse_utttn_py(raw_line.decode("utf-8", errors="ignore"))
                        if parsed is not None:
                            yielded_any = True
                            yield parsed
        if not cyclic or not yielded_any:
            break


class PreloadedCSRDataset:
    def __init__(
        self,
        file_paths: List[str],
        dl_cfg: DataloaderConfig,
        model_cfg: NN3UConfig,
        prefer_native: bool = True,
    ) -> None:
        self.stm_indices: np.ndarray
        self.stm_ptr: np.ndarray
        self.nstm_indices: np.ndarray
        self.nstm_ptr: np.ndarray
        self.grid_ids: np.ndarray
        self.score_cb: np.ndarray
        self.wdl: np.ndarray

        stm_chunks: List[np.ndarray] = []
        nstm_chunks: List[np.ndarray] = []
        stm_lens: List[np.ndarray] = []
        nstm_lens: List[np.ndarray] = []
        gid_chunks: List[np.ndarray] = []
        sc_chunks: List[np.ndarray] = []
        wdl_chunks: List[np.ndarray] = []

        use_native = prefer_native and (find_native_library() is not None)
        if use_native:
            scan_cfg = DataloaderConfig(
                data_paths=dl_cfg.data_paths,
                batch_size=max(4096, dl_cfg.batch_size),
                num_workers=dl_cfg.num_workers,
                queue_depth=dl_cfg.queue_depth,
                shuffle_buffer=1,
                seed=dl_cfg.seed,
                cyclic=False,
                include_virtual=dl_cfg.include_virtual,
                pin_memory=False,
                device="cpu",
            )
            stream = NativeBatchStream(file_paths, scan_cfg)
            try:
                while True:
                    b = stream.next_numpy_batch()
                    if b is None:
                        break
                    stm_chunks.append(b["stm_indices"])
                    nstm_chunks.append(b["nstm_indices"])
                    s_off = b["stm_offsets"]
                    n_off = b["nstm_offsets"]
                    s_end = np.append(s_off[1:], len(b["stm_indices"])).astype(np.int32)
                    n_end = np.append(n_off[1:], len(b["nstm_indices"])).astype(np.int32)
                    stm_lens.append(s_end - s_off)
                    nstm_lens.append(n_end - n_off)
                    gid_chunks.append(b["grid_ids"])
                    sc_chunks.append(b["score_cb"])
                    wdl_chunks.append(b["wdl"])
            finally:
                stream.close()
        else:
            fset = UTTTFeatureSet(model_cfg)
            s_flat: List[int] = []
            n_flat: List[int] = []
            s_len: List[int] = []
            n_len: List[int] = []
            g_list: List[int] = []
            sc_list: List[float] = []
            w_list: List[float] = []
            for state, sc, w in _iter_python_samples(file_paths, cyclic=False):
                dual = fset.extract_dual(state, include_virtual=dl_cfg.include_virtual)
                s_flat.extend(dual.stm_indices)
                n_flat.extend(dual.nstm_indices)
                s_len.append(len(dual.stm_indices))
                n_len.append(len(dual.nstm_indices))
                g_list.append(dual.grid_id)
                sc_list.append(sc)
                w_list.append(w)
            if g_list:
                stm_chunks.append(np.asarray(s_flat, dtype=np.int32))
                nstm_chunks.append(np.asarray(n_flat, dtype=np.int32))
                stm_lens.append(np.asarray(s_len, dtype=np.int32))
                nstm_lens.append(np.asarray(n_len, dtype=np.int32))
                gid_chunks.append(np.asarray(g_list, dtype=np.int32))
                sc_chunks.append(np.asarray(sc_list, dtype=np.float32))
                wdl_chunks.append(np.asarray(w_list, dtype=np.float32))

        if not gid_chunks:
            raise ValueError("preloaded dataset is empty")

        self.stm_indices = np.concatenate(stm_chunks)
        self.nstm_indices = np.concatenate(nstm_chunks)
        s_all_lens = np.concatenate(stm_lens)
        n_all_lens = np.concatenate(nstm_lens)
        self.stm_ptr = np.zeros(len(s_all_lens) + 1, dtype=np.int64)
        self.nstm_ptr = np.zeros(len(n_all_lens) + 1, dtype=np.int64)
        np.cumsum(s_all_lens, out=self.stm_ptr[1:])
        np.cumsum(n_all_lens, out=self.nstm_ptr[1:])
        self.grid_ids = np.concatenate(gid_chunks)
        self.score_cb = np.concatenate(sc_chunks)
        self.wdl = np.concatenate(wdl_chunks)

    @property
    def num_samples(self) -> int:
        return int(len(self.grid_ids))

    def iter_batches(
        self,
        batch_size: int,
        seed: int,
        cyclic: bool,
        drop_last: bool = False,
    ) -> Iterator[Dict[str, np.ndarray]]:
        rng = np.random.default_rng(seed)
        n = self.num_samples
        while True:
            perm = rng.permutation(n)
            limit = (n // batch_size) * batch_size if drop_last else n
            for start in range(0, limit, batch_size):
                sel = perm[start : start + batch_size]
                if len(sel) == 0:
                    continue
                s_starts = self.stm_ptr[sel]
                s_ends = self.stm_ptr[sel + 1]
                s_lens = (s_ends - s_starts).astype(np.int32)
                s_off = np.zeros(len(sel), dtype=np.int32)
                if len(sel) > 1:
                    np.cumsum(s_lens[:-1], out=s_off[1:])
                s_total = int(s_lens.sum())
                s_out = np.empty(s_total, dtype=np.int32)
                pos = 0
                for a, b in zip(s_starts, s_ends):
                    ln = int(b - a)
                    s_out[pos : pos + ln] = self.stm_indices[a:b]
                    pos += ln

                n_starts = self.nstm_ptr[sel]
                n_ends = self.nstm_ptr[sel + 1]
                n_lens = (n_ends - n_starts).astype(np.int32)
                n_off = np.zeros(len(sel), dtype=np.int32)
                if len(sel) > 1:
                    np.cumsum(n_lens[:-1], out=n_off[1:])
                n_total = int(n_lens.sum())
                n_out = np.empty(n_total, dtype=np.int32)
                pos = 0
                for a, b in zip(n_starts, n_ends):
                    ln = int(b - a)
                    n_out[pos : pos + ln] = self.nstm_indices[a:b]
                    pos += ln

                yield {
                    "stm_indices": s_out,
                    "stm_offsets": s_off,
                    "nstm_indices": n_out,
                    "nstm_offsets": n_off,
                    "grid_ids": self.grid_ids[sel],
                    "score_cb": self.score_cb[sel],
                    "wdl": self.wdl[sel],
                }
            if not cyclic:
                break


class NN3UDataLoader:
    def __init__(
        self,
        dl_cfg: DataloaderConfig,
        model_cfg: Optional[NN3UConfig] = None,
        prefer_native: bool = True,
    ) -> None:
        self.dl_cfg = dl_cfg
        self.model_cfg = model_cfg if model_cfg is not None else NN3UConfig()
        self.file_paths = dl_cfg.resolve_files()
        if not self.file_paths:
            raise FileNotFoundError("no dataset files matched DataloaderConfig.data_paths")
        self.use_native = prefer_native and (find_native_library() is not None)
        self._preloaded: Optional[PreloadedCSRDataset] = None
        if dl_cfg.preload:
            self._preloaded = PreloadedCSRDataset(
                self.file_paths,
                dl_cfg,
                self.model_cfg,
                prefer_native=prefer_native,
            )
            self._fset = None
        else:
            self._fset = None if self.use_native else UTTTFeatureSet(self.model_cfg)

    @property
    def preloaded_count(self) -> int:
        return 0 if self._preloaded is None else self._preloaded.num_samples

    def _iter_numpy_native(self) -> Iterator[Dict[str, np.ndarray]]:
        eff_cfg = self.dl_cfg
        if self.dl_cfg.chunk_size > 0 and self.dl_cfg.chunk_size < self.dl_cfg.shuffle_buffer:
            eff_cfg = DataloaderConfig(
                data_paths=self.dl_cfg.data_paths,
                batch_size=self.dl_cfg.batch_size,
                num_workers=self.dl_cfg.num_workers,
                queue_depth=self.dl_cfg.queue_depth,
                shuffle_buffer=self.dl_cfg.chunk_size,
                seed=self.dl_cfg.seed,
                cyclic=self.dl_cfg.cyclic,
                include_virtual=self.dl_cfg.include_virtual,
                pin_memory=self.dl_cfg.pin_memory,
                device=self.dl_cfg.device,
                preload=False,
                chunk_size=self.dl_cfg.chunk_size,
                drop_last=self.dl_cfg.drop_last,
            )
        stream = NativeBatchStream(self.file_paths, eff_cfg)
        try:
            while True:
                batch = stream.next_numpy_batch()
                if batch is None:
                    break
                if self.dl_cfg.drop_last and len(batch["grid_ids"]) < self.dl_cfg.batch_size:
                    continue
                yield batch
        finally:
            stream.close()

    def _iter_numpy_python(self) -> Iterator[Dict[str, np.ndarray]]:
        assert self._fset is not None
        rng = random.Random(self.dl_cfg.seed)
        gen = _iter_python_samples(self.file_paths, self.dl_cfg.cyclic)
        buf_cap = self.dl_cfg.chunk_size if self.dl_cfg.chunk_size > 0 else self.dl_cfg.shuffle_buffer
        buf_cap = max(1, buf_cap)
        reservoir: List[Tuple[PositionState, float, float]] = []
        for _ in range(buf_cap):
            try:
                reservoir.append(next(gen))
            except StopIteration:
                break

        while reservoir:
            stm_flat: List[int] = []
            stm_off: List[int] = []
            nstm_flat: List[int] = []
            nstm_off: List[int] = []
            gids: List[int] = []
            scores: List[float] = []
            wdls: List[float] = []

            for _ in range(self.dl_cfg.batch_size):
                if not reservoir:
                    break
                idx = rng.randrange(len(reservoir))
                state, sc, w = reservoir[idx]
                try:
                    reservoir[idx] = next(gen)
                except StopIteration:
                    reservoir[idx] = reservoir[-1]
                    reservoir.pop()

                dual = self._fset.extract_dual(state, include_virtual=self.dl_cfg.include_virtual)
                stm_off.append(len(stm_flat))
                stm_flat.extend(dual.stm_indices)
                nstm_off.append(len(nstm_flat))
                nstm_flat.extend(dual.nstm_indices)
                gids.append(dual.grid_id)
                scores.append(sc)
                wdls.append(w)

            if not gids:
                break
            if self.dl_cfg.drop_last and len(gids) < self.dl_cfg.batch_size:
                continue
            yield {
                "stm_indices": np.asarray(stm_flat, dtype=np.int32),
                "stm_offsets": np.asarray(stm_off, dtype=np.int32),
                "nstm_indices": np.asarray(nstm_flat, dtype=np.int32),
                "nstm_offsets": np.asarray(nstm_off, dtype=np.int32),
                "grid_ids": np.asarray(gids, dtype=np.int32),
                "score_cb": np.asarray(scores, dtype=np.float32),
                "wdl": np.asarray(wdls, dtype=np.float32),
            }

    def iter_numpy(self) -> Iterator[Dict[str, np.ndarray]]:
        if self._preloaded is not None:
            return self._preloaded.iter_batches(
                batch_size=self.dl_cfg.batch_size,
                seed=self.dl_cfg.seed,
                cyclic=self.dl_cfg.cyclic,
                drop_last=self.dl_cfg.drop_last,
            )
        if self.use_native:
            return self._iter_numpy_native()
        return self._iter_numpy_python()

    def __iter__(self):
        import torch

        use_cuda = self.dl_cfg.device.startswith("cuda") and torch.cuda.is_available()
        target_dev = torch.device(self.dl_cfg.device if use_cuda else "cpu")
        pin = self.dl_cfg.pin_memory and use_cuda

        for batch in self.iter_numpy():
            out = {
                "stm_indices": torch.from_numpy(batch["stm_indices"]).to(dtype=torch.long),
                "stm_offsets": torch.from_numpy(batch["stm_offsets"]).to(dtype=torch.long),
                "nstm_indices": torch.from_numpy(batch["nstm_indices"]).to(dtype=torch.long),
                "nstm_offsets": torch.from_numpy(batch["nstm_offsets"]).to(dtype=torch.long),
                "grid_ids": torch.from_numpy(batch["grid_ids"]).to(dtype=torch.long),
                "score_cb": torch.from_numpy(batch["score_cb"]).to(dtype=torch.float32),
                "wdl": torch.from_numpy(batch["wdl"]).to(dtype=torch.float32),
            }
            if pin:
                out = {k: v.pin_memory().to(target_dev, non_blocking=True) for k, v in out.items()}
            elif target_dev.type != "cpu":
                out = {k: v.to(target_dev) for k, v in out.items()}
            yield out
