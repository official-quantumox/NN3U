from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from model.config import NN3UConfig
from model.format import HEADER_STRUCT, NN3U_HEADER_SIZE, NN3UHeader


def test_header_128b_roundtrip() -> None:
    cfg = NN3UConfig()
    assert HEADER_STRUCT.size == NN3U_HEADER_SIZE == 128
    sha16 = hashlib.sha256(b"nn3u_payload").hexdigest()[:16].encode("ascii")
    hdr = NN3UHeader.from_config(cfg, sha16)
    packed = hdr.pack()
    assert len(packed) == 128
    assert NN3UHeader.unpack(packed) == hdr


def test_serialize_roundtrip_and_checksum(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from model.nn3u import NN3UNet
    from model.quantize import quantized_eval_cb
    from model.serialize import load_nn3u, save_nn3u

    torch.manual_seed(123)
    cfg = NN3UConfig()
    net = NN3UNet(cfg, qat_enabled=True)
    out_path = save_nn3u(net, tmp_path)
    assert out_path.suffix == ".nn3u"
    assert out_path.stat().st_size % 64 == 0

    hdr, qnet = load_nn3u(out_path)
    assert hdr.primary_dim == cfg.features.primary_dim
    assert hdr.ft_dim == cfg.arch.ft_dim
    assert hdr.num_heads == 3

    for gid in (0, 1, 2):
        val = quantized_eval_cb(qnet, [0, 10, 2024], [1, 11, 2025], gid)
        assert isinstance(val, float)

    corrupted = bytearray(out_path.read_bytes())
    corrupted[-1] ^= 0xFF
    bad_path = tmp_path / "corrupted.nn3u"
    bad_path.write_bytes(bytes(corrupted))
    with pytest.raises(ValueError):
        load_nn3u(bad_path)
