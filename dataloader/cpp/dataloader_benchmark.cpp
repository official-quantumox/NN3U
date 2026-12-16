#include "dataloader_c_api.h"
#include "dataloader_structs.h"
#include "lib/batch_loader.h"
#include "lib/feature_extractor.h"
#include "lib/qoxd_reader.h"
#include "lib/uttt_position.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using nn3u::dl::AlignedBatchSlab;
using nn3u::dl::BatchLoaderOptions;
using nn3u::dl::BatchView;
using nn3u::dl::BenchMode;
using nn3u::dl::BenchmarkConfig;
using nn3u::dl::BenchmarkResult;
using nn3u::dl::GRID_LAYOUTS;
using nn3u::dl::NUM_GRIDS;
using nn3u::dl::ParallelBatchLoader;
using nn3u::dl::QoxdGameHeader;
using nn3u::dl::QoxdPlyPrefix;
using nn3u::dl::ScopedBatch;
using nn3u::dl::ScopedLoader;
using nn3u::dl::TARGET_FREE;
using nn3u::dl::TrainingSample;

struct FastSplitMix64 {
    uint64_t state;
    explicit FastSplitMix64(uint64_t seed) noexcept : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    NN3U_ALWAYS_INLINE uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    NN3U_ALWAYS_INLINE uint32_t bounded(uint32_t range) noexcept {
        return static_cast<uint32_t>(((next() >> 32) * static_cast<uint64_t>(range)) >> 32);
    }
};

struct TempFileGuard {
    std::vector<std::filesystem::path> paths;
    ~TempFileGuard() {
        for (const auto& p : paths) {
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    }
};

inline bool mask_has_win(uint32_t mask, int gid) noexcept {
    for (uint32_t lm : nn3u::dl::get_line_table().lines[gid]) {
        if ((mask & lm) == lm) return true;
    }
    return false;
}

std::vector<std::string> generate_synthetic_qoxd_shards(const BenchmarkConfig& cfg,
                                                        TempFileGuard& guard) {
    const int shards = std::max<int32_t>(1, std::min<int32_t>(cfg.num_workers, 8));
    const int games_per_shard = std::max(1, (cfg.synthetic_games + shards - 1) / shards);
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const uint64_t stamp = static_cast<uint64_t>(Clock::now().time_since_epoch().count());

    std::vector<std::string> out_paths;
    out_paths.reserve(static_cast<size_t>(shards));

    for (int s = 0; s < shards; ++s) {
        std::filesystem::path path =
            tmp_dir / ("nn3u_bench_synth_" + std::to_string(stamp) + "_" + std::to_string(s) + ".bin");
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) continue;

        std::vector<char> io_buf(1 << 20);
        ofs.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

        FastSplitMix64 rng(cfg.seed ^ (static_cast<uint64_t>(s + 1) * 0xD1B54A32D192ED03ULL));

        for (int g = 0; g < games_per_shard; ++g) {
            const int gid = (cfg.synthetic_grid >= 0 && cfg.synthetic_grid < NUM_GRIDS)
                                ? cfg.synthetic_grid
                                : static_cast<int>(rng.bounded(NUM_GRIDS));
            const int n = GRID_LAYOUTS[gid].n;
            const int n2 = GRID_LAYOUTS[gid].n2;
            const uint32_t full_mask = (n2 == 32) ? 0xFFFFFFFFu : ((1u << n2) - 1u);

            uint32_t x_boards[nn3u::dl::MAX_MINIBOARDS]{};
            uint32_t o_boards[nn3u::dl::MAX_MINIBOARDS]{};
            uint32_t macro_x = 0;
            uint32_t macro_o = 0;
            uint32_t macro_draw = 0;
            uint8_t side = 0;
            uint8_t target = TARGET_FREE;

            struct RecordedPly {
                QoxdPlyPrefix pref;
                uint32_t xb[nn3u::dl::MAX_MINIBOARDS];
                uint32_t ob[nn3u::dl::MAX_MINIBOARDS];
            };
            std::vector<RecordedPly> plies;
            plies.reserve(static_cast<size_t>(n2 * n2 / 2));

            uint8_t wdl_x = 1;
            const int max_plies = std::min(n2 * n2, 160);
            int open_mbs[nn3u::dl::MAX_MINIBOARDS];
            int empty_cells[nn3u::dl::MAX_MINIBOARDS];

            for (int ply = 0; ply < max_plies; ++ply) {
                const uint32_t closed = macro_x | macro_o | macro_draw;
                if (closed == full_mask) break;

                int mb = -1;
                if (target < static_cast<uint8_t>(n2) && (((closed >> target) & 1u) == 0u)) {
                    mb = static_cast<int>(target);
                } else {
                    int n_open = 0;
                    uint32_t avail = (~closed) & full_mask;
                    while (avail) {
                        open_mbs[n_open++] = std::countr_zero(avail);
                        avail &= avail - 1u;
                    }
                    if (n_open == 0) break;
                    mb = open_mbs[rng.bounded(static_cast<uint32_t>(n_open))];
                }

                uint32_t empty = (~(x_boards[mb] | o_boards[mb])) & full_mask;
                if (empty == 0u) break;
                int n_empty = 0;
                while (empty) {
                    empty_cells[n_empty++] = std::countr_zero(empty);
                    empty &= empty - 1u;
                }
                const int cell = empty_cells[rng.bounded(static_cast<uint32_t>(n_empty))];

                RecordedPly rec{};
                rec.pref.move = static_cast<uint16_t>(mb * n2 + cell);
                const int diff = std::popcount(macro_x) - std::popcount(macro_o);
                const int raw_sc = diff * 120 + static_cast<int>(rng.bounded(81)) - 40;
                rec.pref.score_cb = static_cast<int16_t>(side == 0 ? raw_sc : -raw_sc);
                rec.pref.side = side;
                rec.pref.target = target;
                rec.pref.macro_x = macro_x;
                rec.pref.macro_o = macro_o;
                rec.pref.macro_draw = macro_draw;
                std::memcpy(rec.xb, x_boards, static_cast<size_t>(n2) * sizeof(uint32_t));
                std::memcpy(rec.ob, o_boards, static_cast<size_t>(n2) * sizeof(uint32_t));
                plies.push_back(rec);

                if (side == 0) {
                    x_boards[mb] |= 1u << cell;
                    if (mask_has_win(x_boards[mb], gid)) macro_x |= 1u << mb;
                    else if (((x_boards[mb] | o_boards[mb]) & full_mask) == full_mask) macro_draw |= 1u << mb;
                } else {
                    o_boards[mb] |= 1u << cell;
                    if (mask_has_win(o_boards[mb], gid)) macro_o |= 1u << mb;
                    else if (((x_boards[mb] | o_boards[mb]) & full_mask) == full_mask) macro_draw |= 1u << mb;
                }

                if (mask_has_win(macro_x, gid)) {
                    wdl_x = 2;
                    break;
                }
                if (mask_has_win(macro_o, gid)) {
                    wdl_x = 0;
                    break;
                }

                const uint32_t next_closed = macro_x | macro_o | macro_draw;
                target = (((next_closed >> cell) & 1u) != 0u) ? TARGET_FREE : static_cast<uint8_t>(cell);
                side ^= 1u;
            }

            if (plies.empty()) continue;

            QoxdGameHeader hdr{};
            std::memcpy(hdr.magic, "QOXD", 4);
            hdr.version = 1;
            hdr.grid_n = static_cast<uint8_t>(n);
            hdr.wdl = wdl_x;
            hdr.num_plies = static_cast<uint32_t>(plies.size());
            hdr.seed = rng.next();
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

            const std::streamsize board_bytes = static_cast<std::streamsize>(n2 * sizeof(uint32_t));
            for (const auto& rec : plies) {
                ofs.write(reinterpret_cast<const char*>(&rec.pref), sizeof(rec.pref));
                ofs.write(reinterpret_cast<const char*>(rec.xb), board_bytes);
                ofs.write(reinterpret_cast<const char*>(rec.ob), board_bytes);
            }
        }

        ofs.flush();
        guard.paths.push_back(path);
        out_paths.push_back(path.string());
    }
    return out_paths;
}

BenchmarkResult run_c_api_benchmark(const BenchmarkConfig& cfg) {
    BenchmarkResult res{};
    res.mode_name = "c_api";
    res.batch_latencies_ms.reserve(static_cast<size_t>(cfg.batches));

    std::vector<const char*> c_paths;
    c_paths.reserve(cfg.data_paths.size());
    for (const auto& p : cfg.data_paths) c_paths.push_back(p.c_str());

    const NN3ULoaderConfig c_cfg = cfg.to_c_config();

    const auto t_init0 = Clock::now();
    ScopedLoader loader(nn3u_loader_create(c_paths.data(), static_cast<int32_t>(c_paths.size()), &c_cfg));
    const auto t_init1 = Clock::now();
    res.init_sec = std::chrono::duration<double>(t_init1 - t_init0).count();
    if (!loader) return res;

    ScopedBatch sb;
    for (int32_t w = 0; w < cfg.warmup_batches; ++w) {
        sb.reset();
        if (!nn3u_loader_next_batch(loader.get(), sb.raw())) return res;
        res.checksum ^= nn3u::dl::touch_batch_checksum(sb.view());
    }

    const auto t0 = Clock::now();
    for (int32_t b = 0; b < cfg.batches; ++b) {
        sb.reset();
        const auto tb0 = Clock::now();
        if (!nn3u_loader_next_batch(loader.get(), sb.raw())) break;
        const auto tb1 = Clock::now();

        const BatchView view = sb.view();
        res.batch_latencies_ms.push_back(std::chrono::duration<double, std::milli>(tb1 - tb0).count());
        res.batches_measured += 1;
        res.total_positions += static_cast<uint64_t>(view.batch_size);
        res.total_stm_nnz += static_cast<uint64_t>(view.stm_indices.size());
        res.total_nstm_nnz += static_cast<uint64_t>(view.nstm_indices.size());
        res.total_payload_bytes += static_cast<uint64_t>(view.payload_bytes());

        for (int32_t g : view.grid_ids) {
            if (NN3U_LIKELY(g >= 0 && g < NUM_GRIDS)) {
                res.grid_counts[static_cast<size_t>(g)] += 1;
            }
        }
        if (cfg.verify) {
            res.validation_errors += nn3u::dl::verify_batch_view(view);
        }
        res.checksum ^= nn3u::dl::touch_batch_checksum(view);
    }
    const auto t1 = Clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    nn3u::dl::do_not_optimize(res.checksum);
    return res;
}

BenchmarkResult run_direct_benchmark(const BenchmarkConfig& cfg) {
    BenchmarkResult res{};
    res.mode_name = "direct";
    res.batch_latencies_ms.reserve(static_cast<size_t>(cfg.batches));

    BatchLoaderOptions opts{};
    opts.file_paths = cfg.data_paths;
    opts.batch_size = cfg.batch_size;
    opts.num_workers = cfg.num_workers;
    opts.queue_depth = cfg.queue_depth;
    opts.shuffle_buffer = cfg.shuffle_buffer;
    opts.seed = cfg.seed;
    opts.cyclic = cfg.cyclic;
    opts.include_virtual = cfg.include_virtual;

    const auto t_init0 = Clock::now();
    ParallelBatchLoader loader(opts);
    const auto t_init1 = Clock::now();
    res.init_sec = std::chrono::duration<double>(t_init1 - t_init0).count();

    for (int32_t w = 0; w < cfg.warmup_batches; ++w) {
        auto batch = loader.next_batch();
        if (!batch || batch->batch_size <= 0) return res;
        nn3u::dl::do_not_optimize(batch->stm_indices.size());
    }

    const auto t0 = Clock::now();
    for (int32_t b = 0; b < cfg.batches; ++b) {
        const auto tb0 = Clock::now();
        auto batch = loader.next_batch();
        const auto tb1 = Clock::now();
        if (!batch || batch->batch_size <= 0) break;

        NN3UBatch raw{};
        raw.batch_size = batch->batch_size;
        raw.stm_nnz = static_cast<int32_t>(batch->stm_indices.size());
        raw.nstm_nnz = static_cast<int32_t>(batch->nstm_indices.size());
        raw.stm_indices = batch->stm_indices.data();
        raw.stm_offsets = batch->stm_offsets.data();
        raw.nstm_indices = batch->nstm_indices.data();
        raw.nstm_offsets = batch->nstm_offsets.data();
        raw.grid_ids = batch->grid_ids.data();
        raw.score_cb = batch->score_cb.data();
        raw.wdl = batch->wdl.data();

        const BatchView view = BatchView::from_c_batch(raw);
        res.batch_latencies_ms.push_back(std::chrono::duration<double, std::milli>(tb1 - tb0).count());
        res.batches_measured += 1;
        res.total_positions += static_cast<uint64_t>(view.batch_size);
        res.total_stm_nnz += static_cast<uint64_t>(view.stm_indices.size());
        res.total_nstm_nnz += static_cast<uint64_t>(view.nstm_indices.size());
        res.total_payload_bytes += static_cast<uint64_t>(view.payload_bytes());

        for (int32_t g : view.grid_ids) {
            if (NN3U_LIKELY(g >= 0 && g < NUM_GRIDS)) {
                res.grid_counts[static_cast<size_t>(g)] += 1;
            }
        }
        if (cfg.verify) {
            res.validation_errors += nn3u::dl::verify_batch_view(view);
        }
        res.checksum ^= nn3u::dl::touch_batch_checksum(view);
    }
    const auto t1 = Clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    loader.stop();
    nn3u::dl::do_not_optimize(res.checksum);
    return res;
}

BenchmarkResult run_extract_microbenchmark(const BenchmarkConfig& cfg) {
    BenchmarkResult res{};
    res.mode_name = "extract";

    const auto t_init0 = Clock::now();
    nn3u::dl::QoxdStreamReader reader(cfg.data_paths, true);
    const size_t pool_size = static_cast<size_t>(std::max<int32_t>(cfg.batch_size, 4096));
    std::vector<TrainingSample> pool;
    pool.reserve(pool_size);
    TrainingSample tmp{};
    while (pool.size() < pool_size && reader.next_sample(tmp)) {
        pool.push_back(tmp);
    }
    const auto t_init1 = Clock::now();
    res.init_sec = std::chrono::duration<double>(t_init1 - t_init0).count();
    if (pool.empty()) return res;

    const int workers = std::max<int32_t>(1, cfg.num_workers);
    const int total_batches = std::max<int32_t>(1, cfg.batches);
    std::atomic<int32_t> next_batch_idx{0};

    struct alignas(nn3u::dl::CACHE_LINE_SIZE) WorkerAccum {
        uint64_t batches = 0;
        uint64_t positions = 0;
        uint64_t stm_nnz = 0;
        uint64_t nstm_nnz = 0;
        uint64_t payload_bytes = 0;
        uint64_t errors = 0;
        uint64_t checksum = 0;
        std::array<uint64_t, NUM_GRIDS> grids{};
        std::vector<double> lat_ms;
    };

    std::vector<WorkerAccum> accums(static_cast<size_t>(workers));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers));

    const auto t0 = Clock::now();
    for (int w = 0; w < workers; ++w) {
        threads.emplace_back([&, w]() {
            auto& acc = accums[static_cast<size_t>(w)];
            std::vector<int32_t> stm_idx;
            std::vector<int32_t> nstm_idx;
            AlignedBatchSlab slab;
            slab.reserve(cfg.batch_size, 64);
            stm_idx.reserve(static_cast<size_t>(cfg.batch_size) * 64);
            nstm_idx.reserve(static_cast<size_t>(cfg.batch_size) * 64);

            while (true) {
                const int32_t b_id = next_batch_idx.fetch_add(1, std::memory_order_relaxed);
                if (b_id >= total_batches) break;

                const auto tb0 = Clock::now();
                stm_idx.clear();
                nstm_idx.clear();
                slab.reset();

                const size_t n_pool = pool.size();
                size_t cursor = (static_cast<size_t>(b_id) * 9973u + static_cast<size_t>(w) * 131u) % n_pool;

                for (int32_t i = 0; i < cfg.batch_size; ++i) {
                    const size_t next_cursor = (cursor + 4 < n_pool) ? (cursor + 4) : (cursor + 4 - n_pool);
                    NN3U_PREFETCH_R(&pool[next_cursor]);

                    const TrainingSample& s = pool[cursor];
                    if (++cursor == n_pool) cursor = 0;

                    const int stm = static_cast<int>(s.side);
                    slab.stm_offsets.push_back_unchecked(static_cast<int32_t>(stm_idx.size()));
                    nn3u::dl::extract_perspective_features(s, stm, cfg.include_virtual, stm_idx);

                    slab.nstm_offsets.push_back_unchecked(static_cast<int32_t>(nstm_idx.size()));
                    nn3u::dl::extract_perspective_features(s, 1 - stm, cfg.include_virtual, nstm_idx);

                    slab.grid_ids.push_back_unchecked(static_cast<int32_t>(s.grid_id));
                    slab.score_cb.push_back_unchecked(static_cast<float>(s.score_cb));
                    slab.wdl.push_back_unchecked(s.wdl);
                    acc.grids[s.grid_id] += 1;
                }
                const auto tb1 = Clock::now();

                NN3UBatch raw{};
                raw.batch_size = cfg.batch_size;
                raw.stm_nnz = static_cast<int32_t>(stm_idx.size());
                raw.nstm_nnz = static_cast<int32_t>(nstm_idx.size());
                raw.stm_indices = stm_idx.data();
                raw.stm_offsets = slab.stm_offsets.data();
                raw.nstm_indices = nstm_idx.data();
                raw.nstm_offsets = slab.nstm_offsets.data();
                raw.grid_ids = slab.grid_ids.data();
                raw.score_cb = slab.score_cb.data();
                raw.wdl = slab.wdl.data();

                const BatchView view = BatchView::from_c_batch(raw);
                acc.lat_ms.push_back(std::chrono::duration<double, std::milli>(tb1 - tb0).count());
                acc.batches += 1;
                acc.positions += static_cast<uint64_t>(cfg.batch_size);
                acc.stm_nnz += static_cast<uint64_t>(stm_idx.size());
                acc.nstm_nnz += static_cast<uint64_t>(nstm_idx.size());
                acc.payload_bytes += static_cast<uint64_t>(view.payload_bytes());
                if (cfg.verify) acc.errors += nn3u::dl::verify_batch_view(view);
                acc.checksum ^= nn3u::dl::touch_batch_checksum(view);
            }
        });
    }
    for (auto& th : threads) th.join();
    const auto t1 = Clock::now();
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    for (const auto& acc : accums) {
        res.batches_measured += acc.batches;
        res.total_positions += acc.positions;
        res.total_stm_nnz += acc.stm_nnz;
        res.total_nstm_nnz += acc.nstm_nnz;
        res.total_payload_bytes += acc.payload_bytes;
        res.validation_errors += acc.errors;
        res.checksum ^= acc.checksum;
        for (size_t g = 0; g < NUM_GRIDS; ++g) res.grid_counts[g] += acc.grids[g];
        res.batch_latencies_ms.insert(res.batch_latencies_ms.end(), acc.lat_ms.begin(), acc.lat_ms.end());
    }
    nn3u::dl::do_not_optimize(res.checksum);
    return res;
}

void print_result_text(const BenchmarkResult& r, const BenchmarkConfig& cfg) {
    std::cout << std::fixed;
    std::cout << "Backend: " << r.mode_name
              << " | init=" << std::setprecision(3) << r.init_sec << "s"
              << " | batch_size=" << cfg.batch_size
              << " | workers=" << cfg.num_workers
              << " | virtual=" << (cfg.include_virtual ? "on" : "off") << "\n";
    std::cout << "Measured " << r.batches_measured << " batches ("
              << r.total_positions << " positions) in "
              << std::setprecision(3) << r.elapsed_sec << "s | "
              << std::setprecision(0) << r.positions_per_sec() << " pos/s | "
              << std::setprecision(1) << r.batches_per_sec() << " batches/s | "
              << "avg_nnz_per_persp=" << std::setprecision(1) << r.avg_nnz_per_persp()
              << " | bw=" << std::setprecision(2) << r.bandwidth_gb_s() << " GB/s\n";
    std::cout << "Latency (ms): min=" << std::setprecision(2) << r.percentile_ms(0.0)
              << " p50=" << r.percentile_ms(0.50)
              << " p95=" << r.percentile_ms(0.95)
              << " p99=" << r.percentile_ms(0.99)
              << " max=" << r.percentile_ms(1.0)
              << " | grids=[3x3:" << r.grid_counts[0]
              << ", 4x4:" << r.grid_counts[1]
              << ", 5x5:" << r.grid_counts[2] << "]";
    if (cfg.verify) {
        std::cout << " | verify=" << (r.validation_errors == 0 ? "OK" : ("FAIL(" + std::to_string(r.validation_errors) + ")"));
    }
    std::cout << " | hash=0x" << std::hex << r.checksum << std::dec << "\n";
}

void print_results_json(const std::vector<BenchmarkResult>& results, const BenchmarkConfig& cfg) {
    std::cout << std::fixed << "{\n"
              << "  \"batch_size\": " << cfg.batch_size << ",\n"
              << "  \"num_workers\": " << cfg.num_workers << ",\n"
              << "  \"queue_depth\": " << cfg.queue_depth << ",\n"
              << "  \"shuffle_buffer\": " << cfg.shuffle_buffer << ",\n"
              << "  \"include_virtual\": " << (cfg.include_virtual ? "true" : "false") << ",\n"
              << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        std::cout << "    {\n"
                  << "      \"mode\": \"" << r.mode_name << "\",\n"
                  << "      \"init_sec\": " << std::setprecision(6) << r.init_sec << ",\n"
                  << "      \"elapsed_sec\": " << std::setprecision(6) << r.elapsed_sec << ",\n"
                  << "      \"batches\": " << r.batches_measured << ",\n"
                  << "      \"positions\": " << r.total_positions << ",\n"
                  << "      \"pos_per_sec\": " << std::setprecision(1) << r.positions_per_sec() << ",\n"
                  << "      \"batches_per_sec\": " << std::setprecision(2) << r.batches_per_sec() << ",\n"
                  << "      \"avg_nnz_per_persp\": " << std::setprecision(2) << r.avg_nnz_per_persp() << ",\n"
                  << "      \"bandwidth_gb_s\": " << std::setprecision(3) << r.bandwidth_gb_s() << ",\n"
                  << "      \"latency_ms\": {"
                  << "\"min\": " << std::setprecision(3) << r.percentile_ms(0.0)
                  << ", \"p50\": " << r.percentile_ms(0.50)
                  << ", \"p95\": " << r.percentile_ms(0.95)
                  << ", \"p99\": " << r.percentile_ms(0.99)
                  << ", \"max\": " << r.percentile_ms(1.0) << "},\n"
                  << "      \"grid_counts\": [" << r.grid_counts[0] << ", " << r.grid_counts[1] << ", " << r.grid_counts[2] << "],\n"
                  << "      \"validation_errors\": " << r.validation_errors << "\n"
                  << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    std::cout << "  ]\n}\n";
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --data <file1> [file2 ...]   QOXD .bin or .utttn dataset path(s)\n"
              << "  --synthetic                  Generate temporary synthetic QOXD shards\n"
              << "  --grid <3x3|4x4|5x5|mixed>   Grid for synthetic data (default: 3x3)\n"
              << "  --synthetic-games <N>        Synthetic games to generate (default: 512)\n"
              << "  --batch-size <N>             Positions per batch (default: 16384)\n"
              << "  --batches <N>                Measured batches (default: 50)\n"
              << "  --warmup <N>                 Warmup batches (default: 3)\n"
              << "  --num-workers <N>            Worker threads (default: 4)\n"
              << "  --queue-depth <N>            Prefetch queue depth (default: 8)\n"
              << "  --shuffle-buffer <N>         Reservoir shuffle size (default: 65536)\n"
              << "  --seed <U64>                 RNG seed (default: 20261210)\n"
              << "  --mode <c_api|direct|extract|all>  Benchmark mode (default: c_api)\n"
              << "  --no-virtual                 Disable virtual factorizer features\n"
              << "  --no-cyclic                  Disable cyclic file wrapping\n"
              << "  --verify                     Validate CSR offsets, feature bounds, and targets\n"
              << "  --json                       Print JSON output\n"
              << "  -h, --help                   Show this help\n";
}

bool parse_args(int argc, char** argv, BenchmarkConfig& cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--data") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.data_paths.emplace_back(argv[++i]);
            }
        } else if (arg == "--synthetic") {
            cfg.synthetic = true;
        } else if (arg == "--grid" && i + 1 < argc) {
            std::string g = argv[++i];
            if (g == "3x3" || g == "3") cfg.synthetic_grid = 0;
            else if (g == "4x4" || g == "4") cfg.synthetic_grid = 1;
            else if (g == "5x5" || g == "5") cfg.synthetic_grid = 2;
            else if (g == "mixed") cfg.synthetic_grid = -1;
            else {
                std::cerr << "Invalid --grid value: " << g << "\n";
                return false;
            }
        } else if (arg == "--synthetic-games" && i + 1 < argc) {
            cfg.synthetic_games = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--batch-size" && i + 1 < argc) {
            cfg.batch_size = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--batches" && i + 1 < argc) {
            cfg.batches = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--warmup" && i + 1 < argc) {
            cfg.warmup_batches = std::max(0, std::atoi(argv[++i]));
        } else if (arg == "--num-workers" && i + 1 < argc) {
            cfg.num_workers = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--queue-depth" && i + 1 < argc) {
            cfg.queue_depth = std::max(2, std::atoi(argv[++i]));
        } else if (arg == "--shuffle-buffer" && i + 1 < argc) {
            cfg.shuffle_buffer = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--seed" && i + 1 < argc) {
            cfg.seed = std::strtoull(argv[++i], nullptr, 10);
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string m = argv[++i];
            if (m == "c_api") cfg.mode = BenchMode::CApi;
            else if (m == "direct") cfg.mode = BenchMode::Direct;
            else if (m == "extract") cfg.mode = BenchMode::Extract;
            else if (m == "all") cfg.mode = BenchMode::All;
            else {
                std::cerr << "Invalid --mode value: " << m << "\n";
                return false;
            }
        } else if (arg == "--no-virtual") {
            cfg.include_virtual = false;
        } else if (arg == "--no-cyclic") {
            cfg.cyclic = false;
        } else if (arg == "--verify") {
            cfg.verify = true;
        } else if (arg == "--json") {
            cfg.json_output = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    if (cfg.data_paths.empty()) {
        cfg.synthetic = true;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    BenchmarkConfig cfg{};
    if (!parse_args(argc, argv, cfg)) {
        print_usage(argv[0]);
        return 1;
    }

    TempFileGuard temp_guard;
    if (cfg.synthetic) {
        cfg.data_paths = generate_synthetic_qoxd_shards(cfg, temp_guard);
        if (cfg.data_paths.empty()) {
            std::cerr << "Failed to generate synthetic QOXD dataset\n";
            return 1;
        }
    }

    std::vector<BenchmarkResult> results;
    if (cfg.mode == BenchMode::CApi || cfg.mode == BenchMode::All) {
        results.push_back(run_c_api_benchmark(cfg));
    }
    if (cfg.mode == BenchMode::Direct || cfg.mode == BenchMode::All) {
        results.push_back(run_direct_benchmark(cfg));
    }
    if (cfg.mode == BenchMode::Extract || cfg.mode == BenchMode::All) {
        results.push_back(run_extract_microbenchmark(cfg));
    }

    if (cfg.json_output) {
        print_results_json(results, cfg);
    } else {
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) std::cout << "\n";
            print_result_text(results[i], cfg);
        }
    }

    for (const auto& r : results) {
        if (r.batches_measured == 0 || r.validation_errors > 0) return 2;
    }
    return 0;
}
