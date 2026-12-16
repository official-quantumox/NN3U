from __future__ import annotations

import ctypes
import os
from pathlib import Path
import platform
from typing import Dict, List, Optional, Sequence

import numpy as np

from dataloader.config import DataloaderConfig


class _CConfig(ctypes.Structure):
    _fields_ = [
        ("batch_size", ctypes.c_int32),
        ("num_workers", ctypes.c_int32),
        ("queue_depth", ctypes.c_int32),
        ("shuffle_buffer", ctypes.c_int32),
        ("seed", ctypes.c_uint64),
        ("cyclic", ctypes.c_int32),
        ("include_virtual", ctypes.c_int32),
    ]


class _CBatch(ctypes.Structure):
    _fields_ = [
        ("batch_size", ctypes.c_int32),
        ("stm_nnz", ctypes.c_int32),
        ("nstm_nnz", ctypes.c_int32),
        ("stm_indices", ctypes.POINTER(ctypes.c_int32)),
        ("stm_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("nstm_indices", ctypes.POINTER(ctypes.c_int32)),
        ("nstm_offsets", ctypes.POINTER(ctypes.c_int32)),
        ("grid_ids", ctypes.POINTER(ctypes.c_int32)),
        ("score_cb", ctypes.POINTER(ctypes.c_float)),
        ("wdl", ctypes.POINTER(ctypes.c_float)),
        ("_opaque", ctypes.c_void_p),
    ]


def find_native_library() -> Optional[Path]:
    sys_name = platform.system()
    if sys_name == "Windows":
        names = ("nn3u_dataloader.dll", "libnn3u_dataloader.dll")
    elif sys_name == "Darwin":
        names = ("libnn3u_dataloader.dylib",)
    else:
        names = ("libnn3u_dataloader.so",)

    base_dir = Path(__file__).resolve().parent
    search_dirs = (base_dir, base_dir / "cpp" / "build", base_dir / "cpp")
    for d in search_dirs:
        for name in names:
            cand = d / name
            if cand.is_file():
                return cand
    return None


def _load_library(lib_path: Optional[Path] = None) -> ctypes.CDLL:
    path = lib_path if lib_path is not None else find_native_library()
    if path is None:
        raise FileNotFoundError("libnn3u_dataloader shared library not found")

    if os.name == "nt" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(path.parent))
        for entry in os.environ.get("PATH", "").split(os.pathsep):
            if entry and os.path.isdir(entry):
                try:
                    os.add_dll_directory(entry)
                except OSError:
                    pass
        try:
            lib = ctypes.CDLL(str(path))
        except OSError:
            lib = ctypes.CDLL(str(path), winmode=0)
    else:
        lib = ctypes.CDLL(str(path))

    lib.nn3u_loader_create.argtypes = [
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int32,
        ctypes.POINTER(_CConfig),
    ]
    lib.nn3u_loader_create.restype = ctypes.c_void_p

    lib.nn3u_loader_next_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CBatch)]
    lib.nn3u_loader_next_batch.restype = ctypes.c_int32

    lib.nn3u_batch_free.argtypes = [ctypes.POINTER(_CBatch)]
    lib.nn3u_batch_free.restype = None

    lib.nn3u_loader_destroy.argtypes = [ctypes.c_void_p]
    lib.nn3u_loader_destroy.restype = None
    return lib


class NativeBatchStream:
    def __init__(self, file_paths: Sequence[str], cfg: DataloaderConfig, lib_path: Optional[Path] = None) -> None:
        if not file_paths:
            raise ValueError("file_paths must be non-empty")
        self._lib = _load_library(lib_path)
        self._handle: Optional[int] = None

        encoded: List[bytes] = [p.encode("utf-8") for p in file_paths]
        arr_type = ctypes.c_char_p * len(encoded)
        c_paths = arr_type(*encoded)

        c_cfg = _CConfig(
            batch_size=int(cfg.batch_size),
            num_workers=int(cfg.num_workers),
            queue_depth=int(cfg.queue_depth),
            shuffle_buffer=int(cfg.shuffle_buffer),
            seed=int(cfg.seed),
            cyclic=1 if cfg.cyclic else 0,
            include_virtual=1 if cfg.include_virtual else 0,
        )

        handle = self._lib.nn3u_loader_create(c_paths, len(encoded), ctypes.byref(c_cfg))
        if not handle:
            raise RuntimeError("nn3u_loader_create failed")
        self._handle = int(handle)

    def next_numpy_batch(self) -> Optional[Dict[str, np.ndarray]]:
        if not self._handle:
            return None
        cb = _CBatch()
        ok = self._lib.nn3u_loader_next_batch(self._handle, ctypes.byref(cb))
        if not ok:
            return None
        try:
            b = int(cb.batch_size)
            stm_n = int(cb.stm_nnz)
            nstm_n = int(cb.nstm_nnz)
            out = {
                "stm_indices": np.ctypeslib.as_array(cb.stm_indices, shape=(stm_n,)).copy(),
                "stm_offsets": np.ctypeslib.as_array(cb.stm_offsets, shape=(b,)).copy(),
                "nstm_indices": np.ctypeslib.as_array(cb.nstm_indices, shape=(nstm_n,)).copy(),
                "nstm_offsets": np.ctypeslib.as_array(cb.nstm_offsets, shape=(b,)).copy(),
                "grid_ids": np.ctypeslib.as_array(cb.grid_ids, shape=(b,)).copy(),
                "score_cb": np.ctypeslib.as_array(cb.score_cb, shape=(b,)).copy(),
                "wdl": np.ctypeslib.as_array(cb.wdl, shape=(b,)).copy(),
            }
            return out
        finally:
            self._lib.nn3u_batch_free(ctypes.byref(cb))

    def close(self) -> None:
        if self._handle:
            self._lib.nn3u_loader_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
