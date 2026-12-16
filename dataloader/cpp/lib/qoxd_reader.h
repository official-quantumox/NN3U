#pragma once

#include "uttt_position.h"

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace nn3u::dl {

class QoxdStreamReader {
public:
    QoxdStreamReader(std::vector<std::string> paths, bool cyclic)
        : file_paths(std::move(paths)), loop_forever(cyclic) {}

    bool next_sample(TrainingSample& out) {
        while (true) {
            if (buffered_idx < buffered_game.size()) {
                out = buffered_game[buffered_idx++];
                return true;
            }
            if (!stream.is_open()) {
                if (!open_next_file()) return false;
            }
            if (is_binary_file) {
                if (read_next_qoxd_game()) {
                    if (!buffered_game.empty()) {
                        out = buffered_game[0];
                        buffered_idx = 1;
                        return true;
                    }
                    continue;
                }
            } else {
                std::string line;
                while (std::getline(stream, line)) {
                    if (parse_utttn_sample(line, out)) return true;
                }
            }
            stream.close();
        }
    }

private:
    std::vector<std::string> file_paths;
    bool loop_forever = true;
    size_t next_file_idx = 0;
    std::ifstream stream;
    bool is_binary_file = true;
    std::vector<TrainingSample> buffered_game;
    size_t buffered_idx = 0;

    bool open_next_file() {
        buffered_game.clear();
        buffered_idx = 0;
        if (file_paths.empty()) return false;

        size_t attempts = 0;
        while (attempts < file_paths.size()) {
            if (next_file_idx >= file_paths.size()) {
                if (!loop_forever) return false;
                next_file_idx = 0;
            }
            const std::string& path = file_paths[next_file_idx++];
            ++attempts;

            std::ifstream probe(path, std::ios::binary);
            if (!probe.is_open()) continue;
            char magic[4]{};
            probe.read(magic, 4);
            bool has_qoxd = probe.gcount() == 4 && std::memcmp(magic, "QOXD", 4) == 0;
            probe.close();

            is_binary_file = has_qoxd;
            stream.open(path, has_qoxd ? (std::ios::binary | std::ios::in) : std::ios::in);
            if (stream.is_open()) return true;
        }
        return false;
    }

    bool read_next_qoxd_game() {
        buffered_game.clear();
        buffered_idx = 0;

        QoxdGameHeader hdr{};
        if (!stream.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) return false;
        if (std::memcmp(hdr.magic, "QOXD", 4) != 0) return false;
        int gid = grid_id_from_n(static_cast<int>(hdr.grid_n));
        if (gid < 0 || hdr.num_plies == 0 || hdr.num_plies > 2048) return false;

        const int n2 = GRID_LAYOUTS[gid].n2;
        const float wdl_x = (hdr.wdl == 2) ? 1.0f : ((hdr.wdl == 0) ? 0.0f : 0.5f);

        buffered_game.reserve(hdr.num_plies);
        for (uint32_t p = 0; p < hdr.num_plies; ++p) {
            QoxdPlyPrefix pref{};
            if (!stream.read(reinterpret_cast<char*>(&pref), sizeof(pref))) {
                buffered_game.clear();
                return false;
            }
            TrainingSample ts{};
            ts.grid_id = static_cast<uint8_t>(gid);
            ts.side = pref.side;
            ts.target = pref.target;
            ts.score_cb = pref.score_cb;
            ts.wdl = (pref.side == 0) ? wdl_x : (1.0f - wdl_x);
            ts.macro_x = pref.macro_x;
            ts.macro_o = pref.macro_o;
            ts.macro_draw = pref.macro_draw;

            if (!stream.read(reinterpret_cast<char*>(ts.x_boards), static_cast<std::streamsize>(n2 * sizeof(uint32_t)))) {
                buffered_game.clear();
                return false;
            }
            if (!stream.read(reinterpret_cast<char*>(ts.o_boards), static_cast<std::streamsize>(n2 * sizeof(uint32_t)))) {
                buffered_game.clear();
                return false;
            }
            buffered_game.push_back(ts);
        }
        return true;
    }
};

}
