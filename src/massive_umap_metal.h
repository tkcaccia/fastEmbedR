#ifndef FASTEMBEDR_MASSIVE_UMAP_METAL_H
#define FASTEMBEDR_MASSIVE_UMAP_METAL_H

#include <cstdint>
#include <cstddef>
#include <functional>
#include <string>

using FastembedrMetalReadPairs = std::function<void(
  std::uint64_t, std::uint64_t, void*, void*)>;

void* fastembedr_umap_spectral_metal_create(const std::string& offsets,
    const std::string& indices, const std::string& weights,
    int rows, int block, std::uint64_t edges, const double* inv_degree,
    double device_budget, const FastembedrMetalReadPairs& read,
    std::uint64_t max_degree, std::uint64_t& window);
void fastembedr_umap_spectral_metal_multiply(void* context,
    const double* input, double* result);
std::uint64_t fastembedr_umap_spectral_metal_buffers(const void* context);
void fastembedr_umap_spectral_metal_destroy(void* context);

struct FastembedrUmapCompactEdge {
  std::uint32_t head;
  std::uint32_t tail;
  float period;
};

constexpr std::uint32_t kMetalUmapCompactTileEdges = 1u << 29;

struct FastembedrUmapCompactResult {
  std::uint64_t bytes = 0;
  double prepare_seconds = 0;
  double device_seconds = 0;
  std::uint64_t active_edges = 0;
  std::uint64_t coordinates_changed = 0;
  std::uint32_t epochs_dispatched = 0;
  std::uint64_t cached_edges = 0;
  std::uint64_t spill_bytes = 0;
  std::uint64_t csr_tail_edges = 0;
  std::uint64_t live_process_bytes = 0;
  std::uint64_t buffer_budget_bytes = 0;
  bool packed_heads = false;
};

using FastembedrUmapCompactAppend = std::function<void(
  const FastembedrUmapCompactEdge*, std::size_t)>;
using FastembedrUmapCompactFill = std::function<void(
  std::uint64_t, const FastembedrUmapCompactAppend&)>;
using FastembedrUmapCompactTail = std::function<void(
  const FastembedrUmapCompactAppend&)>;

FastembedrUmapCompactResult fastembedr_massive_umap_metal_compact(
    int n, int epochs, int negatives, double learning_rate,
    double a, double b, double repulsion, int seed, std::uint64_t edge_bound,
    bool contiguous, double memory_limit, double process_limit,
    double host_workspace,
    const std::string& output,
    const FastembedrUmapCompactFill& fill,
    const FastembedrUmapCompactTail& replay_tail,
    const std::function<void(std::int32_t*)>& initialize,
    const std::function<std::uint64_t(const std::int32_t*)>& finish);

using MetalUmapLayoutReader = std::function<void(
  std::uint64_t, std::uint64_t, float*)>;

void fastembedr_massive_umap_metal_validate_device_layout(
    std::uint64_t bytes);
void* fastembedr_massive_umap_metal_create_streamed(
    const MetalUmapLayoutReader& read, std::uint64_t vertices,
    int dimensions, int block_rows, int epochs, int negatives,
    double learning_rate, double a, double b, double repulsion,
    int seed, std::uint32_t endpoint_bytes);
void fastembedr_massive_umap_metal_download_rows(void* context,
    std::uint64_t start, std::uint64_t count, float* output);

extern "C" {
void* fastembedr_massive_umap_metal_create(const float* init,
    std::uint64_t vertices, int dimensions, int epochs, int negatives,
    double learning_rate, double a, double b, double repulsion,
    int seed, std::uint32_t endpoint_bytes = 0);
// The budget covers the shared GPU layout and all edge-batch buffers.
void fastembedr_massive_umap_metal_set_budget(void* context,
                                             std::uint64_t bytes);
std::uint64_t fastembedr_massive_umap_metal_step(void* context,
    const void* heads, const void* tails, const int* negative_counts,
    const std::uint64_t* edge_ordinals, int count, int epoch);
void fastembedr_massive_umap_metal_download(void* context,
    float* output);
std::uint64_t fastembedr_massive_umap_metal_peak_buffers(const void* context);
void fastembedr_massive_umap_metal_destroy(void* context);
}

#endif
