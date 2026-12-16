from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from typing import Any, Dict, Tuple

GRID_3X3_ID = 0
GRID_4X4_ID = 1
GRID_5X5_ID = 2
NUM_GRIDS = 3

@dataclass(frozen=True)
class GridSpec:
    grid_id: int
    name: str
    n: int
    k_scale: float
    cell_offset: int
    miniboard_offset: int

    @property
    def num_miniboards(self) -> int:
        return self.n * self.n

    @property
    def num_cells(self) -> int:
        return self.n * self.n * self.n * self.n

    @property
    def num_lines(self) -> int:
        return 2 * self.n + 2

DEFAULT_GRID_SPECS: Tuple[GridSpec, ...] = (
    GridSpec(grid_id=0, name="3x3", n=3, k_scale=588.45, cell_offset=0, miniboard_offset=0),
    GridSpec(grid_id=1, name="4x4", n=4, k_scale=887.95, cell_offset=81, miniboard_offset=9),
    GridSpec(grid_id=2, name="5x5", n=5, k_scale=1450.0, cell_offset=337, miniboard_offset=25),
)

TOTAL_GRID_CELLS = 81 + 256 + 625
TOTAL_GRID_MINIBOARDS = 9 + 16 + 25

@dataclass(frozen=True)
class FeatureConfig:
    cell_perspective_dim: int = 2 * TOTAL_GRID_CELLS + 2 * TOTAL_GRID_MINIBOARDS
    macro_board_dim: int = 4 * TOTAL_GRID_MINIBOARDS + NUM_GRIDS + NUM_GRIDS + 2 * 9 * NUM_GRIDS
    line_threats_dim: int = 4 * TOTAL_GRID_MINIBOARDS + 2 * TOTAL_GRID_MINIBOARDS + 4 * NUM_GRIDS + 16 * NUM_GRIDS + 2 * NUM_GRIDS + 2 * NUM_GRIDS
    virtual_factorizer_dim: int = 32
    use_factorizer: bool = True
    max_active_features: int = 768
    max_delta_features: int = 64

    @property
    def cell_offset(self) -> int:
        return 0

    @property
    def macro_offset(self) -> int:
        return self.cell_perspective_dim

    @property
    def threat_offset(self) -> int:
        return self.cell_perspective_dim + self.macro_board_dim

    @property
    def virtual_offset(self) -> int:
        return self.cell_perspective_dim + self.macro_board_dim + self.line_threats_dim

    @property
    def primary_dim(self) -> int:
        return self.cell_perspective_dim + self.macro_board_dim + self.line_threats_dim

    @property
    def total_dim(self) -> int:
        return self.primary_dim + (self.virtual_factorizer_dim if self.use_factorizer else 0)

    def feature_hash(self) -> int:
        payload = (
            f"NN3U_FEAT_V1:{self.cell_perspective_dim}:{self.macro_board_dim}:"
            f"{self.line_threats_dim}:{self.virtual_factorizer_dim}:{int(self.use_factorizer)}"
        ).encode("ascii")
        return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")

@dataclass(frozen=True)
class ArchitectureConfig:
    ft_dim: int = 512
    num_heads: int = NUM_GRIDS
    l1_dim: int = 32
    l2_dim: int = 32
    l3_dim: int = 32
    out_dim: int = 1
    activation: str = "screlu"
    use_pairwise_ft: bool = False
    residual_l2_l3: bool = True

    @property
    def ft_concat_dim(self) -> int:
        return self.ft_dim if self.use_pairwise_ft else 2 * self.ft_dim

    def validate(self) -> None:
        if self.ft_dim <= 0 or (self.ft_dim % 32) != 0:
            raise ValueError("ft_dim must be a positive multiple of 32")
        if self.num_heads != NUM_GRIDS:
            raise ValueError("num_heads must equal 3 for 3x3, 4x4, and 5x5 grids")
        if self.l1_dim <= 0 or self.l2_dim <= 0 or self.l3_dim <= 0 or self.out_dim != 1:
            raise ValueError("invalid hidden or output layer dimensions")
        if self.activation not in ("screlu", "crelu"):
            raise ValueError("activation must be 'screlu' or 'crelu'")

    def head_param_count(self) -> int:
        l1 = self.ft_concat_dim * self.l1_dim + self.l1_dim
        l2 = self.l1_dim * self.l2_dim + self.l2_dim
        l3 = self.l2_dim * self.l3_dim + self.l3_dim
        out = self.l3_dim * self.out_dim + self.out_dim
        return l1 + l2 + l3 + out

    def total_param_count(self, input_dim: int) -> int:
        ft = input_dim * self.ft_dim + self.ft_dim
        return ft + self.num_heads * self.head_param_count()

@dataclass(frozen=True)
class QuantConfig:
    qa: int = 255
    qb: int = 64
    ft_weight_scale: int = 255
    hidden_weight_scale: int = 64
    out_scale: int = 400
    ft_weight_clip: float = 1.98
    hidden_weight_clip: float = 1.98
    ft_dtype: str = "int16"
    hidden_dtype: str = "int8"
    simd_alignment: int = 64

@dataclass(frozen=True)
class LossConfig:
    wdl_lambda: float = 0.5
    eval_power: float = 2.0
    use_huber: bool = False
    huber_delta: float = 0.25
    label_smoothing: float = 0.0
    grid_loss_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)

@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 1e-3
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    grad_clip_norm: float = 1.0
    warmup_steps: int = 1000
    scheduler: str = "cosine"

@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 16384
    epochs: int = 100
    steps_per_epoch: int = 5000
    val_interval: int = 1
    checkpoint_interval: int = 5
    ema_decay: float = 0.999
    amp_dtype: str = "bfloat16"
    seed: int = 20261210
    num_workers: int = 4
    grid_sampling_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)

@dataclass(frozen=True)
class NN3UConfig:
    version: int = 1
    grids: Tuple[GridSpec, ...] = DEFAULT_GRID_SPECS
    features: FeatureConfig = field(default_factory=FeatureConfig)
    arch: ArchitectureConfig = field(default_factory=ArchitectureConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> None:
        self.arch.validate()
        if len(self.grids) != self.arch.num_heads:
            raise ValueError("grids length must match arch.num_heads")
        if self.quant.simd_alignment <= 0 or (self.quant.simd_alignment & (self.quant.simd_alignment - 1)) != 0:
            raise ValueError("simd_alignment must be a power of two")

    def grid_spec(self, grid_id: int) -> GridSpec:
        if grid_id < 0 or grid_id >= len(self.grids):
            raise ValueError(f"invalid grid_id: {grid_id}")
        return self.grids[grid_id]

    def architecture_hash(self) -> str:
        payload = json.dumps(
            {
                "version": self.version,
                "feature_hash": self.features.feature_hash(),
                "input_dim": self.features.primary_dim,
                "ft_dim": self.arch.ft_dim,
                "num_heads": self.arch.num_heads,
                "l1_dim": self.arch.l1_dim,
                "l2_dim": self.arch.l2_dim,
                "l3_dim": self.arch.l3_dim,
                "out_dim": self.arch.out_dim,
                "activation": self.arch.activation,
                "use_pairwise_ft": self.arch.use_pairwise_ft,
                "residual_l2_l3": self.arch.residual_l2_l3,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NN3UConfig":
        grids = tuple(GridSpec(**g) for g in data.get("grids", [asdict(g) for g in DEFAULT_GRID_SPECS]))
        return cls(
            version=int(data.get("version", 1)),
            grids=grids,
            features=FeatureConfig(**data.get("features", {})),
            arch=ArchitectureConfig(**data.get("arch", {})),
            quant=QuantConfig(**data.get("quant", {})),
            loss=LossConfig(**data.get("loss", {})),
            optimizer=OptimizerConfig(**data.get("optimizer", {})),
            train=TrainConfig(**data.get("train", {})),
        )
