from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from model.config import NN3UConfig
from model.modules.features.base import FeatureSlice, PositionState, SparseDelta
from model.modules.features.cell_perspective import CellPerspectiveSlice
from model.modules.features.line_threats import LineThreatsSlice
from model.modules.features.macro_board import MacroBoardSlice


@dataclass(frozen=True)
class DualPerspectiveFeatures:
    stm_indices: Tuple[int, ...]
    nstm_indices: Tuple[int, ...]
    grid_id: int


class UTTTFeatureSet:
    def __init__(self, cfg: NN3UConfig) -> None:
        self.cfg = cfg
        self.feature_cfg = cfg.features
        self.slices: Tuple[FeatureSlice, ...] = (
            CellPerspectiveSlice(cfg.features),
            MacroBoardSlice(cfg.features),
            LineThreatsSlice(cfg.features),
        )

    @property
    def primary_dim(self) -> int:
        return self.feature_cfg.primary_dim

    @property
    def total_dim(self) -> int:
        return self.feature_cfg.total_dim

    @property
    def feature_hash(self) -> int:
        return self.feature_cfg.feature_hash()

    def extract_perspective(self, state: PositionState, perspective: int, include_virtual: bool = True) -> List[int]:
        spec = self.cfg.grid_spec(state.grid_id)
        out: List[int] = []
        for sl in self.slices:
            out.extend(sl.extract(state, spec, perspective))
        if include_virtual and self.feature_cfg.use_factorizer:
            for sl in self.slices:
                out.extend(sl.extract_virtual(state, spec, perspective))
        out.sort()
        return out

    def extract_dual(self, state: PositionState, include_virtual: bool = True) -> DualPerspectiveFeatures:
        stm = state.side_to_move
        nstm = 1 - stm
        stm_idx = tuple(self.extract_perspective(state, stm, include_virtual=include_virtual))
        nstm_idx = tuple(self.extract_perspective(state, nstm, include_virtual=include_virtual))
        return DualPerspectiveFeatures(
            stm_indices=stm_idx,
            nstm_indices=nstm_idx,
            grid_id=state.grid_id,
        )

    def compute_ply_deltas(
        self,
        prev_state: PositionState,
        next_state: PositionState,
        include_virtual: bool = True,
    ) -> Tuple[SparseDelta, SparseDelta]:
        p0_prev = set(self.extract_perspective(prev_state, 0, include_virtual=include_virtual))
        p0_next = set(self.extract_perspective(next_state, 0, include_virtual=include_virtual))
        p1_prev = set(self.extract_perspective(prev_state, 1, include_virtual=include_virtual))
        p1_next = set(self.extract_perspective(next_state, 1, include_virtual=include_virtual))
        d0 = SparseDelta(added=tuple(sorted(p0_next - p0_prev)), removed=tuple(sorted(p0_prev - p0_next)))
        d1 = SparseDelta(added=tuple(sorted(p1_next - p1_prev)), removed=tuple(sorted(p1_prev - p1_next)))
        return d0, d1

    def pack_batch(
        self,
        batch: Sequence[DualPerspectiveFeatures],
    ) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
        stm_flat: List[int] = []
        stm_offsets: List[int] = []
        nstm_flat: List[int] = []
        nstm_offsets: List[int] = []
        grid_ids: List[int] = []
        for item in batch:
            stm_offsets.append(len(stm_flat))
            stm_flat.extend(item.stm_indices)
            nstm_offsets.append(len(nstm_flat))
            nstm_flat.extend(item.nstm_indices)
            grid_ids.append(item.grid_id)
        return stm_flat, stm_offsets, nstm_flat, nstm_offsets, grid_ids
