#include "dataloader_c_api.h"
#include "lib/batch_loader.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct NN3ULoaderHandle {
    std::unique_ptr<nn3u::dl::ParallelBatchLoader> loader;
};

extern "C" {

NN3ULoaderHandle* nn3u_loader_create(const char* const* file_paths,
                                     int32_t num_files,
                                     const NN3ULoaderConfig* config) {
    if (!file_paths || num_files <= 0 || !config) return nullptr;

    nn3u::dl::BatchLoaderOptions opts;
    opts.file_paths.reserve(static_cast<size_t>(num_files));
    for (int32_t i = 0; i < num_files; ++i) {
        if (file_paths[i] && file_paths[i][0] != '\0') {
            opts.file_paths.emplace_back(file_paths[i]);
        }
    }
    if (opts.file_paths.empty()) return nullptr;

    opts.batch_size = config->batch_size > 0 ? config->batch_size : 4096;
    opts.num_workers = config->num_workers > 0 ? config->num_workers : 2;
    opts.queue_depth = config->queue_depth > 1 ? config->queue_depth : 8;
    opts.shuffle_buffer = config->shuffle_buffer > 0 ? config->shuffle_buffer : 65536;
    opts.seed = config->seed != 0 ? config->seed : 20261210ULL;
    opts.cyclic = config->cyclic != 0;
    opts.include_virtual = config->include_virtual != 0;

    auto* handle = new NN3ULoaderHandle();
    handle->loader = std::make_unique<nn3u::dl::ParallelBatchLoader>(opts);
    return handle;
}

int32_t nn3u_loader_next_batch(NN3ULoaderHandle* handle, NN3UBatch* out_batch) {
    if (!handle || !handle->loader || !out_batch) return 0;
    std::memset(out_batch, 0, sizeof(NN3UBatch));

    auto batch = handle->loader->next_batch();
    if (!batch || batch->batch_size <= 0) return 0;

    out_batch->batch_size = batch->batch_size;
    out_batch->stm_nnz = static_cast<int32_t>(batch->stm_indices.size());
    out_batch->nstm_nnz = static_cast<int32_t>(batch->nstm_indices.size());
    out_batch->stm_indices = batch->stm_indices.data();
    out_batch->stm_offsets = batch->stm_offsets.data();
    out_batch->nstm_indices = batch->nstm_indices.data();
    out_batch->nstm_offsets = batch->nstm_offsets.data();
    out_batch->grid_ids = batch->grid_ids.data();
    out_batch->score_cb = batch->score_cb.data();
    out_batch->wdl = batch->wdl.data();
    out_batch->_opaque = batch.release();
    return 1;
}

void nn3u_batch_free(NN3UBatch* batch) {
    if (!batch || !batch->_opaque) return;
    auto* ptr = static_cast<nn3u::dl::PackedBatch*>(batch->_opaque);
    delete ptr;
    std::memset(batch, 0, sizeof(NN3UBatch));
}

void nn3u_loader_destroy(NN3ULoaderHandle* handle) {
    if (!handle) return;
    if (handle->loader) handle->loader->stop();
    delete handle;
}

}
