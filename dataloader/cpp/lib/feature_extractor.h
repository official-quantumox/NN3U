#pragma once

#include "uttt_position.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <vector>

namespace nn3u::dl {

inline constexpr int CELL_OFFSET = 0;
inline constexpr int CELL_PERSPECTIVE_DIM = 2 * TOTAL_GRID_CELLS + 2 * TOTAL_GRID_MINIBOARDS;
inline constexpr int TARGET_LOCAL_OFFSET = CELL_OFFSET + 2 * TOTAL_GRID_CELLS;

inline constexpr int MACRO_OFFSET = CELL_PERSPECTIVE_DIM;
inline constexpr int MACRO_BOARD_DIM = 4 * TOTAL_GRID_MINIBOARDS + NUM_GRIDS + NUM_GRIDS + 2 * 9 * NUM_GRIDS;

inline constexpr int THREAT_OFFSET = MACRO_OFFSET + MACRO_BOARD_DIM;
inline constexpr int LINE_THREATS_DIM = 4 * TOTAL_GRID_MINIBOARDS + 2 * TOTAL_GRID_MINIBOARDS + 4 * NUM_GRIDS + 16 * NUM_GRIDS + 2 * NUM_GRIDS + 2 * NUM_GRIDS;

inline constexpr int VIRTUAL_OFFSET = THREAT_OFFSET + LINE_THREATS_DIM;
inline constexpr int VIRTUAL_DIM = 32;
inline constexpr int PRIMARY_DIM = VIRTUAL_OFFSET;
inline constexpr int TOTAL_FEATURE_DIM = VIRTUAL_OFFSET + VIRTUAL_DIM;

inline int cell_role(int idx, int n) {
    int r = idx / n;
    int c = idx % n;
    if ((n & 1) && r == (n / 2) && c == (n / 2)) return 0;
    if ((r == 0 || r == n - 1) && (c == 0 || c == n - 1)) return 1;
    if (r == 0 || r == n - 1 || c == 0 || c == n - 1) return 2;
    return 3;
}

inline void extract_perspective_features(const TrainingSample& s,
                                         int perspective,
                                         bool include_virtual,
                                         std::vector<int32_t>& out) {
    const GridLayout& gl = GRID_LAYOUTS[s.grid_id];
    const int n = gl.n;
    const int n2 = gl.n2;
    const int gid = gl.grid_id;
    const int mb_off = gl.miniboard_offset;

    const uint32_t* own_boards = (perspective == 0) ? s.x_boards : s.o_boards;
    const uint32_t* opp_boards = (perspective == 0) ? s.o_boards : s.x_boards;
    const uint32_t own_macro = (perspective == 0) ? s.macro_x : s.macro_o;
    const uint32_t opp_macro = (perspective == 0) ? s.macro_o : s.macro_x;
    const uint32_t draw_macro = s.macro_draw;
    const uint32_t closed_macro = own_macro | opp_macro | draw_macro;

    const size_t start_sz = out.size();

    const int base_cell = CELL_OFFSET + gl.cell_offset;
    const int opp_base_cell = base_cell + TOTAL_GRID_CELLS;
    uint32_t virtual_mask = 0;

    for (int mb = 0; mb < n2; ++mb) {
        const int mb_cell_base = mb * n2;
        const int m_role = include_virtual ? cell_role(mb, n) : 0;

        uint32_t mo = own_boards[mb];
        while (mo) {
            int lc = std::countr_zero(mo);
            out.push_back(base_cell + mb_cell_base + lc);
            if (include_virtual) {
                virtual_mask |= 1u << (m_role * 4 + cell_role(lc, n));
            }
            mo &= mo - 1u;
        }

        uint32_t mp = opp_boards[mb];
        while (mp) {
            int lc = std::countr_zero(mp);
            out.push_back(opp_base_cell + mb_cell_base + lc);
            if (include_virtual) {
                virtual_mask |= 1u << (16 + m_role * 4 + cell_role(lc, n));
            }
            mp &= mp - 1u;
        }
    }

    if (s.target < static_cast<uint8_t>(n2)) {
        const int t = static_cast<int>(s.target);
        const int t_own_base = TARGET_LOCAL_OFFSET + mb_off;
        const int t_opp_base = t_own_base + TOTAL_GRID_MINIBOARDS;
        uint32_t mo = own_boards[t];
        while (mo) {
            int lc = std::countr_zero(mo);
            out.push_back(t_own_base + lc);
            mo &= mo - 1u;
        }
        uint32_t mp = opp_boards[t];
        while (mp) {
            int lc = std::countr_zero(mp);
            out.push_back(t_opp_base + lc);
            mp &= mp - 1u;
        }
    }

    constexpr int own_won_base = MACRO_OFFSET;
    constexpr int opp_won_base = own_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int draw_base = opp_won_base + TOTAL_GRID_MINIBOARDS;
    constexpr int target_base = draw_base + TOTAL_GRID_MINIBOARDS;
    constexpr int free_move_base = target_base + TOTAL_GRID_MINIBOARDS;
    constexpr int grid_id_base = free_move_base + NUM_GRIDS;
    constexpr int own_count_base = grid_id_base + NUM_GRIDS;
    constexpr int opp_count_base = own_count_base + 9 * NUM_GRIDS;

    uint32_t m = own_macro;
    while (m) {
        out.push_back(own_won_base + mb_off + std::countr_zero(m));
        m &= m - 1u;
    }
    m = opp_macro;
    while (m) {
        out.push_back(opp_won_base + mb_off + std::countr_zero(m));
        m &= m - 1u;
    }
    m = draw_macro;
    while (m) {
        out.push_back(draw_base + mb_off + std::countr_zero(m));
        m &= m - 1u;
    }

    if (s.target < static_cast<uint8_t>(n2)) {
        out.push_back(target_base + mb_off + static_cast<int>(s.target));
    } else {
        out.push_back(free_move_base + gid);
    }
    out.push_back(grid_id_base + gid);

    int own_cnt = std::min(std::popcount(own_macro), 8);
    int opp_cnt = std::min(std::popcount(opp_macro), 8);
    out.push_back(own_count_base + gid * 9 + own_cnt);
    out.push_back(opp_count_base + gid * 9 + opp_cnt);

    constexpr int local_own_t1_base = THREAT_OFFSET;
    constexpr int local_own_fork_base = local_own_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_t1_base = local_own_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_fork_base = local_opp_t1_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_own_dom_base = local_opp_fork_base + TOTAL_GRID_MINIBOARDS;
    constexpr int local_opp_dom_base = local_own_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_threat_base = local_opp_dom_base + TOTAL_GRID_MINIBOARDS;
    constexpr int macro_live_base = macro_threat_base + 4 * NUM_GRIDS;
    constexpr int macro_imminent_base = macro_live_base + 16 * NUM_GRIDS;
    constexpr int uncontested_base = macro_imminent_base + 2 * NUM_GRIDS;

    const auto& lines = get_line_table().lines[gid];
    const int need = n - 1;
    uint32_t local_own_threat_mask = 0;
    uint32_t local_opp_threat_mask = 0;

    for (int mb = 0; mb < n2; ++mb) {
        if ((closed_macro >> mb) & 1u) continue;
        uint32_t bx = own_boards[mb];
        uint32_t bo = opp_boards[mb];
        int own_t = 0;
        int opp_t = 0;
        int own_live = 0;
        int opp_live = 0;
        for (uint32_t lm : lines) {
            int cx = std::popcount(bx & lm);
            int co = std::popcount(bo & lm);
            if (co == 0) {
                if (cx > 0) ++own_live;
                if (cx == need) ++own_t;
            } else if (cx == 0) {
                ++opp_live;
                if (co == need) ++opp_t;
            }
        }
        if (own_t >= 1) {
            out.push_back(local_own_t1_base + mb_off + mb);
            local_own_threat_mask |= 1u << mb;
            if (own_t >= 2) out.push_back(local_own_fork_base + mb_off + mb);
        }
        if (opp_t >= 1) {
            out.push_back(local_opp_t1_base + mb_off + mb);
            local_opp_threat_mask |= 1u << mb;
            if (opp_t >= 2) out.push_back(local_opp_fork_base + mb_off + mb);
        }
        if (own_live > opp_live) {
            out.push_back(local_own_dom_base + mb_off + mb);
        } else if (opp_live > own_live) {
            out.push_back(local_opp_dom_base + mb_off + mb);
        }
    }

    int macro_own_t = 0;
    int macro_opp_t = 0;
    int macro_own_live = 0;
    int macro_opp_live = 0;
    bool own_imminent = false;
    bool opp_imminent = false;
    const uint32_t dead_for_own = opp_macro | draw_macro;
    const uint32_t dead_for_opp = own_macro | draw_macro;

    for (uint32_t lm : lines) {
        if ((dead_for_own & lm) == 0u) {
            int cx = std::popcount(own_macro & lm);
            if (cx > 0) ++macro_own_live;
            if (cx == need) {
                ++macro_own_t;
                uint32_t rem = lm & ~own_macro;
                if ((rem & local_own_threat_mask) != 0u) own_imminent = true;
            }
        }
        if ((dead_for_opp & lm) == 0u) {
            int co = std::popcount(opp_macro & lm);
            if (co > 0) ++macro_opp_live;
            if (co == need) {
                ++macro_opp_t;
                uint32_t rem = lm & ~opp_macro;
                if ((rem & local_opp_threat_mask) != 0u) opp_imminent = true;
            }
        }
    }

    if (macro_own_t >= 1) {
        out.push_back(macro_threat_base + gid * 4 + 0);
        if (macro_own_t >= 2) out.push_back(macro_threat_base + gid * 4 + 1);
    }
    if (macro_opp_t >= 1) {
        out.push_back(macro_threat_base + gid * 4 + 2);
        if (macro_opp_t >= 2) out.push_back(macro_threat_base + gid * 4 + 3);
    }

    out.push_back(macro_live_base + gid * 16 + std::min(macro_own_live, 7));
    out.push_back(macro_live_base + gid * 16 + 8 + std::min(macro_opp_live, 7));

    if (own_imminent) out.push_back(macro_imminent_base + gid * 2 + 0);
    if (opp_imminent) out.push_back(macro_imminent_base + gid * 2 + 1);

    int own_won_total = std::popcount(own_macro);
    int opp_won_total = std::popcount(opp_macro);
    if (own_won_total >= 2 && opp_won_total == 0) {
        out.push_back(uncontested_base + gid * 2 + 0);
    } else if (opp_won_total >= 2 && own_won_total == 0) {
        out.push_back(uncontested_base + gid * 2 + 1);
    }

    if (include_virtual) {
        while (virtual_mask) {
            int bit = std::countr_zero(virtual_mask);
            out.push_back(VIRTUAL_OFFSET + bit);
            virtual_mask &= virtual_mask - 1u;
        }
    }

    std::sort(out.begin() + static_cast<std::ptrdiff_t>(start_sz), out.end());
}

}
