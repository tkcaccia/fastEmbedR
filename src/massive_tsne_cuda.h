#ifndef FASTEMBEDR_MASSIVE_TSNE_CUDA_H
#define FASTEMBEDR_MASSIVE_TSNE_CUDA_H

#include <cstdint>
#include "tsne_cuda_input.h"

extern "C" void* fastembedr_massive_tsne_cuda_create(
    int vertices, int dimensions, int edge_capacity);
extern "C" int fastembedr_massive_tsne_cuda_upload(
    void* context, int field, int first, int rows, const float* values);
extern "C" int fastembedr_massive_tsne_cuda_ids_prepare(
    void* context, std::uint64_t cached_rows);
extern "C" int fastembedr_massive_tsne_cuda_ids_upload(
    void* context, int first, int rows, const void* ids);
extern "C" int fastembedr_massive_tsne_cuda_ids_reverse(
    void* raw, double budget, int iterations, int* rows, double* bytes);
extern "C" int fastembedr_massive_tsne_cuda_ids_host_slot(
    void* context, int ahead, void** output);
extern "C" int fastembedr_massive_tsne_cuda_ids_attract(
    void* context, int first, int rows, const void* ids, float exaggeration);
extern "C" int fastembedr_massive_tsne_cuda_begin(void* context);
extern "C" int fastembedr_massive_tsne_cuda_repulsion_ms(
    void* context, float* elapsed_ms);
extern "C" int fastembedr_massive_tsne_cuda_attract(
    void* context, const int* heads, const int* tails,
    const float* weights, int edges, float exaggeration);
extern "C" int fastembedr_massive_tsne_cuda_attract_rows(
    void* context, int first_row, int rows, const int* row_ends,
    const void* indices, const void* weights, int edges,
    float exaggeration, std::uint64_t graph_offset = 0,
    bool symmetric = false, bool pipelined = false);
extern "C" int fastembedr_massive_tsne_cuda_pipeline_begin(void* context);
extern "C" int fastembedr_massive_tsne_cuda_cache_begin(
    void* context, std::uint64_t edges, double cache_budget = -1,
    std::uint64_t* csr_edges = nullptr);
extern "C" int fastembedr_massive_tsne_cuda_cache_replay(
    void* context, float exaggeration);
extern "C" int fastembedr_massive_tsne_cuda_finish(
    void* context, float learning_rate, float momentum,
    float min_gain, float max_step_norm);
extern "C" int fastembedr_massive_tsne_cuda_download(
    void* context, int field, int first, int rows, float* values);
extern "C" void fastembedr_massive_tsne_cuda_destroy(void* context);
extern "C" int fastembedr_cuda_opentsne_fft_grid_size(int vertices);

#ifdef FASTEMBEDR_HAS_NCCL
extern "C" void* fastembedr_massive_tsne_multigpu_create(
    int vertices, int dimensions, int edge_capacity,
    const int* devices,
    int device_count, struct TsneTeamSetup* setup,
    int compact_cache_rows, std::uint64_t* direct_grid_bytes = nullptr,
    bool file_backed = false);
extern "C" void* fastembedr_massive_tsne_multigpu_ids_owner(
    void* context, int rank);
extern "C" void fastembedr_massive_tsne_multigpu_destroy(
    void* context);
extern "C" int fastembedr_massive_tsne_multigpu_upload(
    void* context, int field, int first, int rows,
    const float* values);
extern "C" int fastembedr_massive_tsne_multigpu_knn_upload(
    void* context, int rank, int k, int offset,
    const int* indices, const void* distances,
    int distance_bytes, float perplexity, bool uniform,
    TsneCudaCorrections corrections);
// Five columns per rank: delegated rows, edges, allocation, then reused
// scratch bytes for owner and helper graph ordering (zero if unchanged).
extern "C" int fastembedr_massive_tsne_multigpu_knn_ready(
    void* context, bool gather, bool* enabled, double* incoming,
    std::uint64_t* grid_bytes, double* assists, std::uint64_t* deposit_bytes);
extern "C" int fastembedr_massive_tsne_multigpu_knn_attract(
    void* context, int rank, float exaggeration);
extern "C" int fastembedr_massive_tsne_multigpu_begin(
    void* context);
extern "C" int fastembedr_massive_tsne_multigpu_repulsion_ms(
    void* context, float* elapsed_ms);
// grid_times has 11 + 5 * count entries. Pack and broadcast precede
// interpolation with update, gather, join, advance bounds and bin vectors,
// then slice returns, FFT wait, deposition, lookahead count and the
// count of normalizations that read the packed tail directly. The last
// four entries count asynchronous sums, delta steps, raw steps and
// layout bytes sent per rank.
extern "C" int fastembedr_massive_tsne_multigpu_attraction_seconds(
    void* context, int count, double* seconds, double* grid_times);
extern "C" int fastembedr_massive_tsne_multigpu_cache_begin(
    void* context, const unsigned long long* rank_edges);
extern "C" int fastembedr_massive_tsne_multigpu_cache_replay(
    void* context, int rank, float exaggeration);
extern "C" int fastembedr_massive_tsne_multigpu_attract(
    void* context, int rank, const int* heads, const int* tails,
    const float* weights, int edges, float exaggeration);
extern "C" int fastembedr_massive_tsne_multigpu_finish(
    void* context, float learning_rate, float momentum,
    float min_gain, float max_step_norm, bool another_step = false);
extern "C" int fastembedr_massive_tsne_multigpu_download(
    void* context, int field, int first, int rows, float* values);
#endif

#endif
