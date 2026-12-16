#pragma once

#include <stdint.h>

#if defined(_WIN32)
#define NN3U_DL_API __declspec(dllexport)
#else
#define NN3U_DL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NN3ULoaderHandle NN3ULoaderHandle;

typedef struct NN3ULoaderConfig {
    int32_t batch_size;
    int32_t num_workers;
    int32_t queue_depth;
    int32_t shuffle_buffer;
    uint64_t seed;
    int32_t cyclic;
    int32_t include_virtual;
} NN3ULoaderConfig;

typedef struct NN3UBatch {
    int32_t batch_size;
    int32_t stm_nnz;
    int32_t nstm_nnz;
    const int32_t* stm_indices;
    const int32_t* stm_offsets;
    const int32_t* nstm_indices;
    const int32_t* nstm_offsets;
    const int32_t* grid_ids;
    const float* score_cb;
    const float* wdl;
    void* _opaque;
} NN3UBatch;

NN3U_DL_API NN3ULoaderHandle* nn3u_loader_create(const char* const* file_paths,
                                                 int32_t num_files,
                                                 const NN3ULoaderConfig* config);

NN3U_DL_API int32_t nn3u_loader_next_batch(NN3ULoaderHandle* handle, NN3UBatch* out_batch);

NN3U_DL_API void nn3u_batch_free(NN3UBatch* batch);

NN3U_DL_API void nn3u_loader_destroy(NN3ULoaderHandle* handle);

#ifdef __cplusplus
}
#endif
