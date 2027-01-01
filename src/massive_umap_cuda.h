#ifndef FASTEMBEDR_MASSIVE_UMAP_CUDA_H
#define FASTEMBEDR_MASSIVE_UMAP_CUDA_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <functional>
#include <chrono>
#include <vector>

// A UMAP optimizer edge contains two IDs and the exact sampling period.
// Fuzzy weights are needed to derive this schedule and to initialize the
// layout, but objective zero never multiplies a gradient by the weight.
constexpr std::size_t kUmapCudaScheduleBytes =
  2u * sizeof(int) + sizeof(float);
constexpr int kUmapOwnerTeam = 4;

constexpr std::size_t kSpectralTransferValues = 1024 * 1024;
constexpr std::size_t kSpectralWorkspace = 4 * 1024 * 1024;

// Capacity is in undirected records. The stored graph has two directed
// edges per record, but only one copy of each weight crosses the bus.
struct SpectralPairPlan {
  int batch = 0, bits = 0, tiles = 0, cells = 0;
  std::size_t scratch = 0, bytes = 0;
  std::uint64_t cached = 0, total = 0;
  const std::uint64_t* starts = nullptr;
  const std::uint64_t* words = nullptr;
  // A bounded reader fills an idle pinned slot directly from the file
  // or from a non-overlapping host interval after the device prefix.
  std::function<void(std::uint64_t, std::uint64_t, void*)> refill;
};

extern "C" int fastembedr_spectral_pair_plan(
    SpectralPairPlan* plan, int vertices, std::uint64_t total,
    double device_room, double host_room);
extern "C" int fastembedr_spectral_pair_step(void* context,
    std::uint64_t position);
extern "C" void fastembedr_massive_spectral_cuda_destroy(void* context);
extern "C" void* fastembedr_massive_spectral_cuda_create(
    int vertices, int block, int cached_rows, std::uint64_t cached_edges,
    std::uint64_t tile_edges, unsigned int seed, const SpectralPairPlan* pairs);
extern "C" int fastembedr_spectral_cuda_degrees(
    void* raw, const double* inv_degree, double inv_sqrt_volume);
extern "C" int fastembedr_massive_spectral_cuda_upload(
    void* context, int field, std::size_t offset, std::size_t bytes,
    const void* values);
extern "C" int fastembedr_massive_spectral_cuda_basis(
    void* context, std::size_t first, std::size_t count, double* values,
    bool upload);
extern "C" int fastembedr_massive_spectral_cuda_basis_f32(
    void* context, std::size_t first, std::size_t count, void* bytes,
    bool upload);
extern "C" unsigned int fastembedr_massive_spectral_cuda_repairs(
    void* context, const unsigned int* restore = nullptr);
extern "C" int fastembedr_massive_spectral_cuda_begin(void* context);
extern "C" int fastembedr_massive_spectral_cuda_tile_buffers(
    void* context, void** neighbors, void** weights);
extern "C" int fastembedr_massive_spectral_cuda_tile(
    void* context, int first, int rows, std::uint64_t edge_origin,
    std::uint64_t edges);
#ifdef FASTEMBEDR_HAS_ORDERED_SPECTRAL
namespace fer_a2_cuda {
struct Plan;
using Bytes = std::vector<std::uint8_t>;
}
extern "C" int fastembedr_massive_spectral_cuda_packed_enable(void* context);
extern "C" int fastembedr_massive_spectral_cuda_packed_upload(
    void* context, const fer_a2_cuda::Plan& plan,
    const fer_a2_cuda::Bytes& payload);
extern "C" int fastembedr_massive_spectral_cuda_packed_tile_begin(
    void* context);
extern "C" int fastembedr_massive_spectral_cuda_packed_slice(
    void* context, std::uint32_t first_local_row, std::uint32_t row_count,
    std::uint32_t first_local_edge, std::uint32_t edge_count,
    std::uint32_t tile_destination);
extern "C" int fastembedr_massive_spectral_cuda_packed_tile_end(
    void* context, int first, int rows, std::uint64_t origin,
    std::uint64_t edges);
#endif
extern "C" int fastembedr_massive_spectral_cuda_end(void* context);
extern "C" int fastembedr_massive_spectral_cuda_orthogonalize(
    void* context, bool advance);
extern "C" int fastembedr_massive_spectral_cuda_ritz(
    void* context, double* matrix);

extern "C" void* fastembedr_massive_umap_cuda_create(
    int vertices, int dimensions, int edge_capacity,
    int epochs, int negatives,
    float learning_rate, float a, float b, float repulsion,
    float max_weight, unsigned int seed, int managed_layout);
extern "C" int fastembedr_massive_umap_cuda_upload(
    void* context, int first, int rows, const float* layout);
extern "C" int fastembedr_massive_umap_cuda_step(
    void* context, const int* heads, const int* tails,
    const float* weights, const float* periods, int edges, int epoch);
extern "C" int fastembedr_massive_umap_cuda_step_csr(
    void* context, int first, int rows, const int* row_ends,
    const void* tails, const void* weights, int edges, int epoch,
    float min_weight, std::uint64_t first_edge = 0, bool prepared = false);
extern "C" int fastembedr_umap_pairs_begin(
    void* raw, int capacity, std::uint64_t edges, double memory_limit,
    double host_room, std::size_t* bytes);
constexpr int kUmapPairRowPages = 16;
constexpr int kUmapPairPageRows = 8192;
extern "C" int fastembedr_umap_pairs_pipeline(
    void* raw, double host_room, double device_room,
    std::size_t* host_bytes, std::size_t* device_bytes);
extern "C" int fastembedr_umap_pairs_acquire(
    void* raw, int slot, int** ends, std::uint64_t** words);
constexpr int kUmapDueTileRows = 65536;
extern "C" int fastembedr_umap_hot_store(
    void* raw, int first, int rows, const std::uint64_t* offsets,
    float threshold, std::uint64_t* stored);
extern "C" int fastembedr_umap_due_buffer(
    void* raw, int slot, int** ends, std::uint64_t** words);
extern "C" int fastembedr_umap_due_upload(
    void* raw, int slot, int tile, int count);
extern "C" int fastembedr_umap_due_step(
    void* raw, int slot, int first, int rows, int epoch, float cutoff);
extern "C" int fastembedr_umap_pairs_reserve(void* raw, int first,
    const std::uint64_t* offsets, std::uint64_t length);
extern "C" int fastembedr_umap_pairs_fill(void* raw, std::uint64_t start,
    std::uint64_t count, const void* data);
extern "C" int fastembedr_umap_pairs_decode(
    void* raw, int tile, int size, int records, int sent, const int* ends,
    const std::uint64_t* words);
extern "C" int fastembedr_umap_pairs_slice(
    void* raw, int from, int count, int destination);
extern "C" int fastembedr_massive_umap_cuda_cache_begin(
    void* context, std::uint64_t edges, double memory_limit,
    std::uint64_t* csr_edges = nullptr);
extern "C" int fastembedr_massive_umap_cuda_cache_replay(
    void* context, int epoch);
extern "C" int fastembedr_massive_umap_cuda_finish_epoch(void* context);
extern "C" int fastembedr_massive_umap_cuda_download(
    void* context, int first, int rows, float* layout);
extern "C" void fastembedr_massive_umap_cuda_destroy(void* context);

extern "C" void* fastembedr_massive_umap_cuda_wide_create(
    std::uint64_t vertices, int dimensions, int edge_capacity,
    int epochs, int negatives, float learning_rate, float a, float b,
    float repulsion, float max_weight, unsigned int seed,
    std::uint32_t index_bytes);
extern "C" int fastembedr_massive_umap_cuda_wide_upload(
    void* context, std::uint64_t first, int rows, const float* layout);
// CSR endpoints are one-based file IDs; first is a zero-based layout row.
extern "C" int fastembedr_massive_umap_cuda_wide_step(
    void* context, std::uint64_t first, int rows, const int* row_ends,
    const void* tails, const float* weights, int edges, int epoch,
    float min_weight);
extern "C" int fastembedr_massive_umap_cuda_wide_finish_epoch(void* context);
extern "C" int fastembedr_massive_umap_cuda_wide_download(
    void* context, std::uint64_t first, int rows, float* layout);
extern "C" void fastembedr_massive_umap_cuda_wide_destroy(void* context);

extern "C" void* fastembedr_massive_umap_multigpu_create(
    int vertices, int dimensions, int edge_capacity, int epochs,
    int negatives,
    float learning_rate, float a, float b, float repulsion,
    float max_weight, unsigned int seed, const int* devices,
    int device_count, double delta_scale, void* retained_graph = nullptr,
    double device_limit = 0.0);
extern "C" int fastembedr_massive_umap_multigpu_upload(
    void* context, int first, int rows, const float* layout);
extern "C" int fastembedr_massive_umap_multigpu_start_epoch(
    void* context);
// Layout of a bounded batch: cell descriptors, then packed pair words.
struct UmapPairBlock {
  std::uint32_t first, count, a, b;
};
static_assert(sizeof(UmapPairBlock) == 16, "Unexpected UMAP cell size");

extern "C" int fastembedr_massive_umap_multigpu_pairs(
    void* context, int rank, const UmapPairBlock* cells,
    unsigned blocks, const std::uint64_t* words, unsigned pairs,
    int epoch, std::size_t offset, bool cache);
// Scheduled batches use zero-based x | (y << 32) words. Each cell's a,b
// specify an absolute scatter offset (low,high), or (1 + negatives,0).
// Null words replay cached spans relative to base, in words. In all modes
// pairs counts the entries visited, excluding gaps between cached spans.
extern "C" int fastembedr_massive_umap_multigpu_due(
    void* context, int rank, const UmapPairBlock* cells, unsigned blocks,
    const std::uint64_t* words, unsigned pairs, int epoch,
    std::uint64_t base, bool scatter);
extern "C" int fastembedr_massive_umap_multigpu_cache_begin(
    void* context, const unsigned long long* rank_edges,
    const std::size_t* batch_bounds);
extern "C" int fastembedr_massive_umap_multigpu_pair_cache(
    void* context, const unsigned long long* rank_edges,
    unsigned long long* pair_bytes);
extern "C" int fastembedr_massive_umap_multigpu_cache_replay(
    void* context, int rank, int epoch);
extern "C" int fastembedr_massive_umap_multigpu_step(
    void* context, int rank, const int* heads, const int* tails,
    const float* weights, const float* periods, int edges, int epoch);
extern "C" int fastembedr_massive_umap_multigpu_finish_epoch(
    void* context);
extern "C" void fastembedr_massive_umap_multigpu_timings(
    void* context, double* seconds);
extern "C" double fastembedr_massive_umap_multigpu_collective_seconds(
    void* context);
extern "C" int fastembedr_massive_umap_multigpu_download(
    void* context, int first, int rows, float* layout);
extern "C" void fastembedr_massive_umap_multigpu_destroy(void* context);
// Own a communication team for one fit. Never expose it to R.
struct UmapEarlyTeam {
  std::chrono::steady_clock::time_point origin;
  double join_offset = 0;
  std::vector<double> trace;
  std::unique_ptr<void, void (*)(void*)> owner{nullptr, nullptr};
  double seconds = 0;
  std::size_t reserved = 0;
  std::size_t basis_bytes = 0;
  double basis_seconds = 0;
};

UmapEarlyTeam umap_start_team(const int* devices, int cards,
    int n, int k, unsigned seed);

struct UmapSetupTimes {
  double device_checks = 0;
  double nccl_startup = 0;
  double allocation_and_upload = 0;
};

// Returns 2 when a shard exceeds its available workspace budget.
extern "C" int fastembedr_cuda_umap_wide_init(
    int n, const double* offsets, const int* neighbors,
    const int* weight_bits, int iterations, unsigned int seed,
    const int* devices, int cards, double device_limit, float* output,
    int* shard_rows, double* shard_edges, double* clocks,
    UmapSetupTimes* setup, void** retained = nullptr,
    double layout_scale = 0.0, void* early_team = nullptr);
// Borrowed, one-based, one-slot repairs. Only the native graph build
// reads the validated arrays, before the originating R call returns.
struct UmapNeighborCorrections {
  int count = 0;
  const double* rows = nullptr;
  const double* ids = nullptr;
  const double* distances = nullptr;
};
extern "C" int fastembedr_cuda_umap_wide_graph_build(
    const int* indices, const int* bits, int n, int k, int index_base,
    const int* devices, int cards, double limit,
    void** graph, double* edges, double* routed, double* times,
    float* max_weight, bool* exchanged, double* optimizer_limit,
    double host_limit, UmapNeighborCorrections corrections,
    double* repair_staging_bytes);
extern "C" int fastembedr_cuda_umap_wide_graph_counts(
    void* graph, float minimum, double limit, double* scheduled);
extern "C" double fastembedr_cuda_umap_wide_graph_allocated_bytes(
    const void* graph);
extern "C" void fastembedr_cuda_umap_wide_graph_destroy(void* graph);
extern "C" int fastembedr_cuda_umap_wide_graph_step(
    void* context, void* graph, int epoch);
extern "C" const char* fastembedr_cuda_embedding_last_error();

#endif
