#ifndef FASTEMBEDR_UMAP_CSR_CACHE_H
#define FASTEMBEDR_UMAP_CSR_CACHE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

inline bool umap_csr_cache_contains(std::uint64_t capacity,
                                    std::uint64_t first, int edges) {
  return edges > 0 && first <= capacity &&
    static_cast<std::uint64_t>(edges) <= capacity - first;
}

inline std::uint64_t umap_csr_cache_edges(std::uint64_t edges,
    int batch, double occupied_bytes, double cap, double free_bytes) {
  constexpr double reserve = 256.0 * 1024 * 1024;
  constexpr std::uint64_t max_edges =
    std::numeric_limits<std::size_t>::max() / 8;
  if (batch < 1 || edges == 0 || edges > max_edges ||
      !std::isfinite(occupied_bytes) || occupied_bytes < 0 ||
      !std::isfinite(free_bytes) || std::isnan(cap)) return 0;
  const double remaining = std::min(cap - occupied_bytes, free_bytes) -
    reserve;
  if (remaining < 8.0 * std::min<std::uint64_t>(batch, edges)) return 0;
  const double count = remaining / 8.0;
  return count >= edges ? edges : static_cast<std::uint64_t>(count);
}

#endif
