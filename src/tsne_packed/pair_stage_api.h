#ifndef FASTEMBEDR_EXPERIMENT_PAIR_STAGE_API_H
#define FASTEMBEDR_EXPERIMENT_PAIR_STAGE_API_H

#include <cuda_runtime_api.h>
#include <cstdint>

extern "C" const char* fastembedr_pair_tsne_last_error();
extern "C" void* fastembedr_pair_tsne_stage_create(const char* path, int dims,
    std::uint64_t rows_per_batch, std::uint64_t host_cap, std::uint64_t device_cap,
    const char* source_sha, const char* payload_sha, cudaStream_t stream);
extern "C" void* fastembedr_pair_tsne_stage_create_direct(const char* path, int dims,
    std::uint64_t rows_per_batch, std::uint64_t host_cap, std::uint64_t device_cap,
    const char* source_sha, const char* payload_sha, cudaStream_t stream);
extern "C" void* fastembedr_pair_tsne_stage_create_unary(const char* path, int dims,
    std::uint64_t rows_per_batch, std::uint64_t host_cap, std::uint64_t device_cap,
    const char* source_sha, const char* payload_sha, cudaStream_t stream);
extern "C" void* fastembedr_pair_tsne_stage_create_mode(const char* path,
    int dims, std::uint64_t rows_per_batch, std::uint64_t host_cap,
    std::uint64_t device_cap, const char* source_sha, const char* payload_sha,
    cudaStream_t stream, bool direct, bool unary, bool pinned_downloads,
    std::uint64_t owner_tiles = 1, bool verify_receipt = false);
extern "C" std::uint64_t fastembedr_pair_tsne_stage_unary_chunks(void* raw);
extern "C" void fastembedr_pair_tsne_stage_direct_traffic(void* raw, std::uint64_t* out);
extern "C" int fastembedr_pair_tsne_stage_attract(void* raw, const float* y,
    float* host_gradient, float exaggeration, std::uint64_t* counters);
extern "C" int fastembedr_pair_tsne_stage_device_update(
    void* raw, std::uint64_t rows);
extern "C" const float* fastembedr_pair_tsne_stage_device_gradient(
    void* raw, std::uint64_t first, std::uint64_t rows);
extern "C" std::uint64_t fastembedr_pair_tsne_stage_cache_bytes(void* raw);
extern "C" void fastembedr_pair_tsne_stage_destroy(void* raw);
#endif
