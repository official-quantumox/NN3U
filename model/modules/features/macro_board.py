from __future__ import annotations

from typing import List

from model.config import (
    FeatureConfig,
    GridSpec,
    NUM_GRIDS,
    TOTAL_GRID_MINIBOARDS,
)
from model.modules.features.base import FeatureSlice, PositionState


class MacroBoardSlice(FeatureSlice):
    def __init__(self, cfg: FeatureConfig) -> None:
        super().__init__(
            name="macro_board",
            offset=cfg.macro_offset,
            dim=cfg.macro_board_dim,
        )
        self.own_won_base = self.offset
        self.opp_won_base = self.own_won_base + TOTAL_GRID_MINIBOARDS
        self.draw_base = self.opp_won_base + TOTAL_GRID_MINIBOARDS
        self.target_base = self.draw_base + TOTAL_GRID_MINIBOARDS
        self.free_move_base = self.target_base + TOTAL_GRID_MINIBOARDS
        self.grid_id_base = self.free_move_base + NUM_GRIDS
        self.own_count_base = self.grid_id_base + NUM_GRIDS
        self.opp_count_base = self.own_count_base + 9 * NUM_GRIDS

    def extract(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        _, _, own_macro, opp_macro = state.perspective_boards(perspective)
        draw_macro = state.macro_draw
        mb_off = spec.miniboard_offset
        n2 = spec.num_miniboards
        gid = spec.grid_id
        indices: List[int] = []

        mask = own_macro
        while mask:
            lsb = mask & -mask
            indices.append(self.own_won_base + mb_off + lsb.bit_length() - 1)
            mask ^= lsb

        mask = opp_macro
        while mask:
            lsb = mask & -mask
            indices.append(self.opp_won_base + mb_off + lsb.bit_length() - 1)
            mask ^= lsb

        mask = draw_macro
        while mask:
            lsb = mask & -mask
            indices.append(self.draw_base + mb_off + lsb.bit_length() - 1)
            mask ^= lsb

        if 0 <= state.target_miniboard < n2:
            indices.append(self.target_base + mb_off + state.target_miniboard)
        else:
            indices.append(self.free_move_base + gid)

        indices.append(self.grid_id_base + gid)

        own_cnt = min(own_macro.bit_count(), 8)
        opp_cnt = min(opp_macro.bit_count(), 8)
        indices.append(self.own_count_base + gid * 9 + own_cnt)
        indices.append(self.opp_count_base + gid * 9 + opp_cnt)

        return indices
