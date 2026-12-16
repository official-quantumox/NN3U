from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Tuple, Union

import numpy as np

from model.format import (
    FLAG_PAIRWISE_FT,
    FLAG_RESIDUAL_L2_L3,
    FLAG_SCRELU,
    NN3U_HEADER_SIZE,
    NN3UHeader,
)
from model.nn3u import NN3UNet
from model.quantize import QuantizedNN3U, quantize_model


SIMD_ALIGN = 64


def _pad_to_align(buf: bytearray, align: int = SIMD_ALIGN) -> None:
    rem = len(buf) % align
    if rem != 0:
        buf.extend(b"\x00" * (align - rem))


def _append_aligned(buf: bytearray, arr: np.ndarray) -> None:
    _pad_to_align(buf, SIMD_ALIGN)
    buf.extend(np.ascontiguousarray(arr).tobytes())


def _read_aligned(data: bytes, offset: int, shape: Tuple[int, ...], dtype: np.dtype) -> Tuple[np.ndarray, int]:
    rem = offset % SIMD_ALIGN
    if rem != 0:
        offset += SIMD_ALIGN - rem
    count = 1
    for d in shape:
        count *= d
    nbytes = count * np.dtype(dtype).itemsize
    if offset + nbytes > len(data):
        raise ValueError("unexpected end of NN3U binary file")
    arr = np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape).copy()
    return arr, offset + nbytes


def serialize_quantized(model: NN3UNet) -> Tuple[bytes, str]:
    qnet = quantize_model(model)
    payload = bytearray()
    for arr in (
        qnet.ft_weight,
        qnet.ft_bias,
        qnet.l1_weight,
        qnet.l1_bias,
        qnet.l2_weight,
        qnet.l2_bias,
        qnet.l3_weight,
        qnet.l3_bias,
        qnet.out_weight,
        qnet.out_bias,
    ):
        _append_aligned(payload, arr)
    _pad_to_align(payload, SIMD_ALIGN)

    sha_hex = hashlib.sha256(payload).hexdigest()
    hdr = NN3UHeader.from_config(model.cfg, sha_hex[:16].encode("ascii"))
    return hdr.pack() + bytes(payload), sha_hex[:16]


def save_nn3u(model: NN3UNet, destination: Union[str, Path]) -> Path:
    blob, short_hash = serialize_quantized(model)
    dest = Path(destination)
    if dest.suffix == "":
        dest.mkdir(parents=True, exist_ok=True)
        out_path = dest / f"{short_hash}.nn3u"
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        out_path = dest
    out_path.write_bytes(blob)
    return out_path


def load_nn3u(path: Union[str, Path]) -> Tuple[NN3UHeader, QuantizedNN3U]:
    data = Path(path).read_bytes()
    hdr = NN3UHeader.unpack(data)
    payload = data[NN3U_HEADER_SIZE:]
    expected_prefix = hashlib.sha256(payload).hexdigest()[:16].encode("ascii")
    if hdr.payload_sha256_prefix != expected_prefix:
        raise ValueError("NN3U payload SHA-256 checksum mismatch")

    use_pairwise = bool(hdr.flags & FLAG_PAIRWISE_FT)
    ft_concat = hdr.ft_dim if use_pairwise else 2 * hdr.ft_dim

    off = NN3U_HEADER_SIZE
    ft_w, off = _read_aligned(data, off, (hdr.primary_dim, hdr.ft_dim), np.int16)
    ft_b, off = _read_aligned(data, off, (hdr.ft_dim,), np.int16)
    l1_w, off = _read_aligned(data, off, (hdr.num_heads, hdr.l1_dim, ft_concat), np.int8)
    l1_b, off = _read_aligned(data, off, (hdr.num_heads, hdr.l1_dim), np.int32)
    l2_w, off = _read_aligned(data, off, (hdr.num_heads, hdr.l2_dim, hdr.l1_dim), np.int8)
    l2_b, off = _read_aligned(data, off, (hdr.num_heads, hdr.l2_dim), np.int32)
    l3_w, off = _read_aligned(data, off, (hdr.num_heads, hdr.l3_dim, hdr.l2_dim), np.int8)
    l3_b, off = _read_aligned(data, off, (hdr.num_heads, hdr.l3_dim), np.int32)
    out_w, off = _read_aligned(data, off, (hdr.num_heads, 1, hdr.l3_dim), np.int8)
    out_b, off = _read_aligned(data, off, (hdr.num_heads, 1), np.int32)

    qnet = QuantizedNN3U(
        ft_weight=ft_w,
        ft_bias=ft_b,
        l1_weight=l1_w,
        l1_bias=l1_b,
        l2_weight=l2_w,
        l2_bias=l2_b,
        l3_weight=l3_w,
        l3_bias=l3_b,
        out_weight=out_w,
        out_bias=out_b,
        qa=hdr.qa,
        qb=hdr.qb,
        out_scale=hdr.out_scale,
        screlu=bool(hdr.flags & FLAG_SCRELU),
        use_pairwise_ft=use_pairwise,
        residual_l2_l3=bool(hdr.flags & FLAG_RESIDUAL_L2_L3),
    )
    return hdr, qnet
