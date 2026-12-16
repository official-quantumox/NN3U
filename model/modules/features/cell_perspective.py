from __future__ import annotations

from typing import List

from model.config import (
    FeatureConfig,
    GridSpec,
    TOTAL_GRID_CELLS,
    TOTAL_GRID_MINIBOARDS,
)
from model.modules.features.base import FeatureSlice, PositionState, cell_role


class CellPerspectiveSlice(FeatureSlice):
    def __init__(self, cfg: FeatureConfig) -> None:
        super().__init__(
            name="cell_perspective",
            offset=cfg.cell_offset,
            dim=cfg.cell_perspective_dim,
        )
        self.virtual_offset = cfg.virtual_offset
        self.use_factorizer = cfg.use_factorizer
        self.target_local_offset = self.offset + 2 * TOTAL_GRID_CELLS

    def extract(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        own_boards, opp_boards, _, _ = state.perspective_boards(perspective)
        n2 = spec.num_miniboards
        base_cell = self.offset + spec.cell_offset
        opp_base_cell = base_cell + TOTAL_GRID_CELLS
        indices: List[int] = []

        for mb in range(n2):
            mb_cell_base = mb * n2
            mask_own = own_boards[mb]
            while mask_own:
                lsb = mask_own & -mask_own
                local_idx = lsb.bit_length() - 1
                indices.append(base_cell + mb_cell_base + local_idx)
                mask_own ^= lsb

            mask_opp = opp_boards[mb]
            while mask_opp:
                lsb = mask_opp & -mask_opp
                local_idx = lsb.bit_length() - 1
                indices.append(opp_base_cell + mb_cell_base + local_idx)
                mask_opp ^= lsb

        t = state.target_miniboard
        if 0 <= t < n2:
            t_own_base = self.target_local_offset + spec.miniboard_offset
            t_opp_base = t_own_base + TOTAL_GRID_MINIBOARDS
            mask_own = own_boards[t]
            while mask_own:
                lsb = mask_own & -mask_own
                local_idx = lsb.bit_length() - 1
                indices.append(t_own_base + local_idx)
                mask_own ^= lsb

            mask_opp = opp_boards[t]
            while mask_opp:
                lsb = mask_opp & -mask_opp
                local_idx = lsb.bit_length() - 1
                indices.append(t_opp_base + local_idx)
                mask_opp ^= lsb

        return indices

    def extract_virtual(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        if not self.use_factorizer:
            return []
        own_boards, opp_boards, _, _ = state.perspective_boards(perspective)
        n = spec.n
        n2 = spec.num_miniboards
        seen_mask = 0
        for mb in range(n2):
            m_role = cell_role(mb, n)
            mask_own = own_boards[mb]
            while mask_own:
                lsb = mask_own & -mask_own
                local_idx = lsb.bit_length() - 1
                l_role = cell_role(local_idx, n)
                seen_mask |= 1 << (m_role * 4 + l_role)
                mask_own ^= lsb

            mask_opp = opp_boards[mb]
            while mask_opp:
                lsb = mask_opp & -mask_opp
                local_idx = lsb.bit_length() - 1
                l_role = cell_role(local_idx, n)
                seen_mask |= 1 << (16 + m_role * 4 + l_role)
                mask_opp ^= lsb

        out: List[int] = []
        while seen_mask:
            lsb = seen_mask & -seen_mask
            out.append(self.virtual_offset + lsb.bit_length() - 1)
            seen_mask ^= lsb
        return out
