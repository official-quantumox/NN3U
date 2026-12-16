#pragma once

#include "feature_extractor.h"
#include "qoxd_reader.h"
#include "rng.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nn3u::dl {

struct PackedBatch {
    int32_t batch_size = 0;
    std::vector<int32_t> stm_indices;
    std::vector<int32_t> stm_offsets;
    std::vector<int32_t> nstm_indices;
    std::vector<int32_t> nstm_offsets;
    std::vector<int32_t> grid_ids;
    std::vector<float> score_cb;
    std::vector<float> wdl;
};

struct BatchLoaderOptions {
    std::vector<std::string> file_paths;
    int32_t batch_size = 4096;
    int32_t num_workers = 2;
    int32_t queue_depth = 8;
    int32_t shuffle_buffer = 65536;
    uint64_t seed = 20261210ULL;
    bool cyclic = true;
    bool include_virtual = true;
};

class ParallelBatchLoader {
public:
    explicit ParallelBatchLoader(const BatchLoaderOptions& opts)
        : cfg(opts) {
        if (cfg.num_workers < 1) cfg.num_workers = 1;
        if (cfg.queue_depth < 2) cfg.queue_depth = 2;
        if (cfg.batch_size < 1) cfg.batch_size = 1;
        start_workers();
    }

    ~ParallelBatchLoader() {
        stop();
    }

    ParallelBatchLoader(const ParallelBatchLoader&) = delete;
    ParallelBatchLoader& operator=(const ParallelBatchLoader&) = delete;

    std::unique_ptr<PackedBatch> next_batch() {
        std::unique_lock<std::mutex> lk(mtx);
        cv_consumer.wait(lk, [&]() {
            return !queue.empty() || active_workers == 0 || stopping.load(std::memory_order_relaxed);
        });
        if (queue.empty()) return nullptr;
        auto batch = std::move(queue.front());
        queue.pop_front();
        lk.unlock();
        cv_producer.notify_one();
        return batch;
    }

    void stop() {
        stopping.store(true, std::memory_order_release);
        cv_producer.notify_all();
        cv_consumer.notify_all();
        for (auto& th : workers) {
            if (th.joinable()) th.join();
        }
        workers.clear();
    }

private:
    BatchLoaderOptions cfg;
    std::atomic<bool> stopping{false};
    std::mutex mtx;
    std::condition_variable cv_producer;
    std::condition_variable cv_consumer;
    std::deque<std::unique_ptr<PackedBatch>> queue;
    std::vector<std::thread> workers;
    int active_workers = 0;

    void start_workers() {
        int nw = cfg.num_workers;
        if (!cfg.file_paths.empty() && nw > static_cast<int>(cfg.file_paths.size())) {
            nw = static_cast<int>(cfg.file_paths.size());
        }
        active_workers = nw;
        workers.reserve(static_cast<size_t>(nw));
        for (int w = 0; w < nw; ++w) {
            std::vector<std::string> shard;
            for (size_t i = static_cast<size_t>(w); i < cfg.file_paths.size(); i += static_cast<size_t>(nw)) {
                shard.push_back(cfg.file_paths[i]);
            }
            workers.emplace_back([this, w, shard = std::move(shard)]() mutable {
                worker_loop(w, std::move(shard));
            });
        }
    }

    void push_batch(std::unique_ptr<PackedBatch> batch) {
        std::unique_lock<std::mutex> lk(mtx);
        cv_producer.wait(lk, [&]() {
            return static_cast<int32_t>(queue.size()) < cfg.queue_depth || stopping.load(std::memory_order_relaxed);
        });
        if (stopping.load(std::memory_order_relaxed)) return;
        queue.push_back(std::move(batch));
        lk.unlock();
        cv_consumer.notify_one();
    }

    void worker_loop(int wid, std::vector<std::string> shard) {
        QoxdStreamReader reader(std::move(shard), cfg.cyclic);
        Rng rng(cfg.seed ^ (static_cast<uint64_t>(wid + 1) * 0x9E3779B97F4A7C15ULL));

        const size_t buf_cap = static_cast<size_t>(std::max<int32_t>(cfg.shuffle_buffer, 1));
        std::vector<TrainingSample> reservoir;
        reservoir.reserve(buf_cap);

        TrainingSample tmp{};
        while (reservoir.size() < buf_cap && !stopping.load(std::memory_order_relaxed)) {
            if (!reader.next_sample(tmp)) break;
            reservoir.push_back(tmp);
        }

        while (!stopping.load(std::memory_order_relaxed) && !reservoir.empty()) {
            auto batch = std::make_unique<PackedBatch>();
            batch->stm_offsets.reserve(static_cast<size_t>(cfg.batch_size));
            batch->nstm_offsets.reserve(static_cast<size_t>(cfg.batch_size));
            batch->stm_indices.reserve(static_cast<size_t>(cfg.batch_size) * 64);
            batch->nstm_indices.reserve(static_cast<size_t>(cfg.batch_size) * 64);
            batch->grid_ids.reserve(static_cast<size_t>(cfg.batch_size));
            batch->score_cb.reserve(static_cast<size_t>(cfg.batch_size));
            batch->wdl.reserve(static_cast<size_t>(cfg.batch_size));

            for (int32_t b = 0; b < cfg.batch_size && !reservoir.empty(); ++b) {
                size_t pick = static_cast<size_t>(rng.bounded(reservoir.size()));
                TrainingSample sample = reservoir[pick];
                if (reader.next_sample(tmp)) {
                    reservoir[pick] = tmp;
                } else {
                    reservoir[pick] = reservoir.back();
                    reservoir.pop_back();
                }

                int stm = static_cast<int>(sample.side);
                int nstm = 1 - stm;

                batch->stm_offsets.push_back(static_cast<int32_t>(batch->stm_indices.size()));
                extract_perspective_features(sample, stm, cfg.include_virtual, batch->stm_indices);

                batch->nstm_offsets.push_back(static_cast<int32_t>(batch->nstm_indices.size()));
                extract_perspective_features(sample, nstm, cfg.include_virtual, batch->nstm_indices);

                batch->grid_ids.push_back(static_cast<int32_t>(sample.grid_id));
                batch->score_cb.push_back(static_cast<float>(sample.score_cb));
                batch->wdl.push_back(sample.wdl);
                ++batch->batch_size;
            }

            if (batch->batch_size > 0) {
                push_batch(std::move(batch));
            }
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            --active_workers;
        }
        cv_consumer.notify_all();
    }
};

}
