/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

inline bool fastembedr_umap_prefetch_negatives(std::uint64_t rows,
                                               int dimensions) {
  if (dimensions <= 0) return false;
  constexpr std::uint64_t min_bytes = UINT64_C(64) << 20;
  const auto bytes_per_row = static_cast<std::uint64_t>(dimensions) *
    sizeof(float);
  return rows >= (min_bytes + bytes_per_row - 1) / bytes_per_row;
}

// The next coordinates are only prefetched. Each repulsion still reads
// its coordinates and applies its gradient in the original sample order.
template<class Choose, class Update>
void fastembedr_umap_ordered_negatives(const float* layout, int dimensions,
    int samples, bool prefetch, const Choose& choose, const Update& update) {
#if defined(__GNUC__) || defined(__clang__)
  if (prefetch) {
    constexpr int lookahead = 8;
    std::array<std::uint64_t, lookahead> next;
    for (int first = 0; first < samples; first += lookahead) {
      const int n = std::min(lookahead, samples - first);
      for (int i = 0; i < n; ++i) {
        const auto dst = choose(first + i);
        next[i] = dst;
        __builtin_prefetch(layout + dst * dimensions, 0, 3);
      }
      for (int i = 0; i < n; ++i) update(next[i]);
    }
    return;
  }
#else
  (void)layout;
  (void)dimensions;
  (void)prefetch;
#endif
  for (int sample = 0; sample < samples; ++sample) update(choose(sample));
}
