#pragma once

#include <array>
#include <bit>
#include <cctype>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace nn3u::dl {

inline constexpr int MAX_MINIBOARDS = 25;
inline constexpr int NUM_GRIDS = 3;
inline constexpr int TOTAL_GRID_CELLS = 81 + 256 + 625;
inline constexpr int TOTAL_GRID_MINIBOARDS = 9 + 16 + 25;
inline constexpr uint8_t TARGET_FREE = 255;

struct GridLayout {
    int grid_id;
    int n;
    int n2;
    int cell_offset;
    int miniboard_offset;
};

inline constexpr GridLayout GRID_LAYOUTS[NUM_GRIDS] = {
    {0, 3, 9, 0, 0},
    {1, 4, 16, 81, 9},
    {2, 5, 25, 337, 25},
};

#pragma pack(push, 1)
struct QoxdGameHeader {
    char magic[4];
    uint16_t version;
    uint8_t grid_n;
    uint8_t wdl;
    uint32_t num_plies;
    uint64_t seed;
};

struct QoxdPlyPrefix {
    uint16_t move;
    int16_t score_cb;
    uint8_t side;
    uint8_t target;
    uint32_t macro_x;
    uint32_t macro_o;
    uint32_t macro_draw;
};
#pragma pack(pop)

struct TrainingSample {
    uint8_t grid_id = 0;
    uint8_t side = 0;
    uint8_t target = TARGET_FREE;
    int16_t score_cb = 0;
    float wdl = 0.5f;
    uint32_t macro_x = 0;
    uint32_t macro_o = 0;
    uint32_t macro_draw = 0;
    uint32_t x_boards[MAX_MINIBOARDS]{};
    uint32_t o_boards[MAX_MINIBOARDS]{};
};

struct LineTable {
    std::vector<uint32_t> lines[NUM_GRIDS];

    LineTable() {
        for (int g = 0; g < NUM_GRIDS; ++g) {
            int n = GRID_LAYOUTS[g].n;
            for (int r = 0; r < n; ++r) {
                uint32_t m = 0;
                for (int c = 0; c < n; ++c) m |= 1u << (r * n + c);
                lines[g].push_back(m);
            }
            for (int c = 0; c < n; ++c) {
                uint32_t m = 0;
                for (int r = 0; r < n; ++r) m |= 1u << (r * n + c);
                lines[g].push_back(m);
            }
            uint32_t d1 = 0;
            uint32_t d2 = 0;
            for (int i = 0; i < n; ++i) {
                d1 |= 1u << (i * n + i);
                d2 |= 1u << (i * n + (n - 1 - i));
            }
            lines[g].push_back(d1);
            lines[g].push_back(d2);
        }
    }
};

inline const LineTable& get_line_table() {
    static const LineTable table;
    return table;
}

inline int grid_id_from_n(int n) {
    if (n == 3) return 0;
    if (n == 4) return 1;
    if (n == 5) return 2;
    return -1;
}

inline bool parse_utttn_sample(const std::string& line, TrainingSample& out) {
    std::string trimmed = line;
    if (!trimmed.empty() && trimmed.back() == '\r') trimmed.pop_back();
    if (trimmed.empty()) return false;

    std::string main_part = trimmed;
    std::string meta_part;
    size_t bar = trimmed.find('|');
    if (bar != std::string::npos) {
        main_part = trimmed.substr(0, bar);
        meta_part = trimmed.substr(bar + 1);
    }

    std::istringstream iss(main_part);
    std::string board_str, side_str, target_str, move_str;
    if (!(iss >> board_str >> side_str >> target_str >> move_str)) return false;

    std::vector<std::string> rows;
    std::string cur;
    for (char ch : board_str) {
        if (ch == '/') {
            rows.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(ch);
        }
    }
    rows.push_back(cur);

    int side_len = static_cast<int>(rows.size());
    int n = (side_len == 9) ? 3 : ((side_len == 16) ? 4 : ((side_len == 25) ? 5 : 0));
    if (n == 0) return false;
    int gid = grid_id_from_n(n);
    int n2 = n * n;

    out = TrainingSample{};
    out.grid_id = static_cast<uint8_t>(gid);

    for (int gr = 0; gr < side_len; ++gr) {
        int gc = 0;
        const std::string& rstr = rows[static_cast<size_t>(gr)];
        size_t i = 0;
        while (i < rstr.size()) {
            char ch = rstr[i];
            if (std::isdigit(static_cast<unsigned char>(ch))) {
                int run = 0;
                while (i < rstr.size() && std::isdigit(static_cast<unsigned char>(rstr[i]))) {
                    run = run * 10 + (rstr[i] - '0');
                    ++i;
                }
                gc += run;
            } else {
                if (gc >= side_len) return false;
                int mb = (gr / n) * n + (gc / n);
                int lc = (gr % n) * n + (gc % n);
                if (ch == 'X' || ch == 'x') {
                    out.x_boards[mb] |= 1u << lc;
                } else if (ch == 'O' || ch == 'o') {
                    out.o_boards[mb] |= 1u << lc;
                } else {
                    return false;
                }
                ++gc;
                ++i;
            }
        }
        if (gc != side_len) return false;
    }

    if (side_str == "x" || side_str == "X") {
        out.side = 0;
    } else if (side_str == "o" || side_str == "O") {
        out.side = 1;
    } else {
        return false;
    }

    if (target_str == "-") {
        out.target = TARGET_FREE;
    } else {
        std::string digits = target_str;
        if (!digits.empty() && digits.back() == '*') digits.pop_back();
        try {
            int t = std::stoi(digits);
            if (t < 1 || t > n2) return false;
            out.target = static_cast<uint8_t>(t - 1);
        } catch (...) {
            return false;
        }
    }

    const auto& lines = get_line_table().lines[gid];
    const uint32_t full_mask = (n2 == 32) ? 0xFFFFFFFFu : ((1u << n2) - 1u);
    for (int mb = 0; mb < n2; ++mb) {
        bool xw = false;
        bool ow = false;
        for (uint32_t lm : lines) {
            if ((out.x_boards[mb] & lm) == lm) xw = true;
            if ((out.o_boards[mb] & lm) == lm) ow = true;
        }
        if (xw) out.macro_x |= 1u << mb;
        else if (ow) out.macro_o |= 1u << mb;
        else if (((out.x_boards[mb] | out.o_boards[mb]) & full_mask) == full_mask) out.macro_draw |= 1u << mb;
    }

    out.score_cb = 0;
    out.wdl = 0.5f;
    if (!meta_part.empty()) {
        size_t bar2 = meta_part.find('|');
        std::string sc_str = (bar2 == std::string::npos) ? meta_part : meta_part.substr(0, bar2);
        std::string wdl_str = (bar2 == std::string::npos) ? "" : meta_part.substr(bar2 + 1);
        try {
            int sc = std::stoi(sc_str);
            if (sc < -32000) sc = -32000;
            if (sc > 32000) sc = 32000;
            out.score_cb = static_cast<int16_t>(sc);
        } catch (...) {}
        if (!wdl_str.empty()) {
            try {
                out.wdl = std::stof(wdl_str);
            } catch (...) {}
        }
    }

    return true;
}

}
