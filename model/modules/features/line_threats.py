from __future__ import annotations

from typing import List

from model.config import (
    FeatureConfig,
    GridSpec,
    NUM_GRIDS,
    TOTAL_GRID_MINIBOARDS,
)
from model.modules.features.base import FeatureSlice, LINE_MASKS_BY_N, PositionState


class LineThreatsSlice(FeatureSlice):
    def __init__(self, cfg: FeatureConfig) -> None:
        super().__init__(
            name="line_threats",
            offset=cfg.threat_offset,
            dim=cfg.line_threats_dim,
        )
        self.local_own_t1_base = self.offset
        self.local_own_fork_base = self.local_own_t1_base + TOTAL_GRID_MINIBOARDS
        self.local_opp_t1_base = self.local_own_fork_base + TOTAL_GRID_MINIBOARDS
        self.local_opp_fork_base = self.local_opp_t1_base + TOTAL_GRID_MINIBOARDS
        self.local_own_dom_base = self.local_opp_fork_base + TOTAL_GRID_MINIBOARDS
        self.local_opp_dom_base = self.local_own_dom_base + TOTAL_GRID_MINIBOARDS
        self.macro_threat_base = self.local_opp_dom_base + TOTAL_GRID_MINIBOARDS
        self.macro_live_base = self.macro_threat_base + 4 * NUM_GRIDS
        self.macro_imminent_base = self.macro_live_base + 16 * NUM_GRIDS
        self.uncontested_base = self.macro_imminent_base + 2 * NUM_GRIDS

    def extract(self, state: PositionState, spec: GridSpec, perspective: int) -> List[int]:
        own_boards, opp_boards, own_macro, opp_macro = state.perspective_boards(perspective)
        closed_macro = own_macro | opp_macro | state.macro_draw
        n = spec.n
        n2 = spec.num_miniboards
        mb_off = spec.miniboard_offset
        gid = spec.grid_id
        lines = LINE_MASKS_BY_N[n]
        need = n - 1
        indices: List[int] = []

        local_own_threat_mask = 0
        local_opp_threat_mask = 0

        for mb in range(n2):
            if (closed_macro >> mb) & 1:
                continue
            bx = own_boards[mb]
            bo = opp_boards[mb]
            own_t = 0
            opp_t = 0
            own_live = 0
            opp_live = 0
            for lm in lines:
                cx = (bx & lm).bit_count()
                co = (bo & lm).bit_count()
                if co == 0:
                    if cx > 0:
                        own_live += 1
                    if cx == need:
                        own_t += 1
                elif cx == 0:
                    opp_live += 1
                    if co == need:
                        opp_t += 1

            if own_t >= 1:
                indices.append(self.local_own_t1_base + mb_off + mb)
                local_own_threat_mask |= 1 << mb
                if own_t >= 2:
                    indices.append(self.local_own_fork_base + mb_off + mb)
            if opp_t >= 1:
                indices.append(self.local_opp_t1_base + mb_off + mb)
                local_opp_threat_mask |= 1 << mb
                if opp_t >= 2:
                    indices.append(self.local_opp_fork_base + mb_off + mb)

            if own_live > opp_live:
                indices.append(self.local_own_dom_base + mb_off + mb)
            elif opp_live > own_live:
                indices.append(self.local_opp_dom_base + mb_off + mb)

        macro_own_t = 0
        macro_opp_t = 0
        macro_own_live = 0
        macro_opp_live = 0
        own_imminent = False
        opp_imminent = False
        dead_for_own = opp_macro | state.macro_draw
        dead_for_opp = own_macro | state.macro_draw

        for lm in lines:
            if (dead_for_own & lm) == 0:
                cx = (own_macro & lm).bit_count()
                if cx > 0:
                    macro_own_live += 1
                if cx == need:
                    macro_own_t += 1
                    rem = lm & ~own_macro
                    if (rem & local_own_threat_mask) != 0:
                        own_imminent = True
            if (dead_for_opp & lm) == 0:
                co = (opp_macro & lm).bit_count()
                if co > 0:
                    macro_opp_live += 1
                if co == need:
                    macro_opp_t += 1
                    rem = lm & ~opp_macro
                    if (rem & local_opp_threat_mask) != 0:
                        opp_imminent = True

        if macro_own_t >= 1:
            indices.append(self.macro_threat_base + gid * 4 + 0)
            if macro_own_t >= 2:
                indices.append(self.macro_threat_base + gid * 4 + 1)
        if macro_opp_t >= 1:
            indices.append(self.macro_threat_base + gid * 4 + 2)
            if macro_opp_t >= 2:
                indices.append(self.macro_threat_base + gid * 4 + 3)

        indices.append(self.macro_live_base + gid * 16 + min(macro_own_live, 7))
        indices.append(self.macro_live_base + gid * 16 + 8 + min(macro_opp_live, 7))

        if own_imminent:
            indices.append(self.macro_imminent_base + gid * 2 + 0)
        if opp_imminent:
            indices.append(self.macro_imminent_base + gid * 2 + 1)

        own_won = own_macro.bit_count()
        opp_won = opp_macro.bit_count()
        if own_won >= 2 and opp_won == 0:
            indices.append(self.uncontested_base + gid * 2 + 0)
        elif opp_won >= 2 and own_won == 0:
            indices.append(self.uncontested_base + gid * 2 + 1)

        return indices
