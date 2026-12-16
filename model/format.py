from __future__ import annotations

from dataclasses import dataclass
import struct

from model.config import NN3UConfig


NN3U_MAGIC = b"NN3U"
NN3U_HEADER_SIZE = 128

FLAG_SCRELU = 1 << 0
FLAG_PAIRWISE_FT = 1 << 1
FLAG_RESIDUAL_L2_L3 = 1 << 2

HEADER_STRUCT = struct.Struct("<4sIIIHHHHHHIII16s16s56s")


@dataclass(frozen=True)
class NN3UHeader:
    magic: bytes
    version: int
    feature_hash: int
    flags: int
    primary_dim: int
    ft_dim: int
    num_heads: int
    l1_dim: int
    l2_dim: int
    l3_dim: int
    qa: int
    qb: int
    out_scale: int
    arch_hash: bytes
    payload_sha256_prefix: bytes

    @classmethod
    def from_config(cls, cfg: NN3UConfig, payload_sha256_prefix: bytes) -> "NN3UHeader":
        flags = 0
        if cfg.arch.activation == "screlu":
            flags |= FLAG_SCRELU
        if cfg.arch.use_pairwise_ft:
            flags |= FLAG_PAIRWISE_FT
        if cfg.arch.residual_l2_l3:
            flags |= FLAG_RESIDUAL_L2_L3
        return cls(
            magic=NN3U_MAGIC,
            version=cfg.version,
            feature_hash=cfg.features.feature_hash(),
            flags=flags,
            primary_dim=cfg.features.primary_dim,
            ft_dim=cfg.arch.ft_dim,
            num_heads=cfg.arch.num_heads,
            l1_dim=cfg.arch.l1_dim,
            l2_dim=cfg.arch.l2_dim,
            l3_dim=cfg.arch.l3_dim,
            qa=cfg.quant.qa,
            qb=cfg.quant.qb,
            out_scale=cfg.quant.out_scale,
            arch_hash=cfg.architecture_hash().encode("ascii")[:16].ljust(16, b"\x00"),
            payload_sha256_prefix=payload_sha256_prefix[:16].ljust(16, b"\x00"),
        )

    def pack(self) -> bytes:
        packed = HEADER_STRUCT.pack(
            self.magic,
            self.version,
            self.feature_hash,
            self.flags,
            self.primary_dim,
            self.ft_dim,
            self.num_heads,
            self.l1_dim,
            self.l2_dim,
            self.l3_dim,
            self.qa,
            self.qb,
            self.out_scale,
            self.arch_hash,
            self.payload_sha256_prefix,
            b"\x00" * 56,
        )
        if len(packed) != NN3U_HEADER_SIZE:
            raise ValueError("packed header size mismatch")
        return packed

    @classmethod
    def unpack(cls, data: bytes) -> "NN3UHeader":
        if len(data) < NN3U_HEADER_SIZE:
            raise ValueError("header buffer too small")
        fields = HEADER_STRUCT.unpack(data[:NN3U_HEADER_SIZE])
        hdr = cls(
            magic=fields[0],
            version=fields[1],
            feature_hash=fields[2],
            flags=fields[3],
            primary_dim=fields[4],
            ft_dim=fields[5],
            num_heads=fields[6],
            l1_dim=fields[7],
            l2_dim=fields[8],
            l3_dim=fields[9],
            qa=fields[10],
            qb=fields[11],
            out_scale=fields[12],
            arch_hash=fields[13],
            payload_sha256_prefix=fields[14],
        )
        hdr.validate()
        return hdr

    def validate(self) -> None:
        if self.magic != NN3U_MAGIC:
            raise ValueError("invalid NN3U magic header")
        if self.num_heads != 3:
            raise ValueError("expected 3 grid heads in NN3U header")
        if self.ft_dim == 0 or (self.ft_dim % 32) != 0:
            raise ValueError("invalid ft_dim in NN3U header")
