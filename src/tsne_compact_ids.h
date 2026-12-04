// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_COMPACT_IDS_H
#define FASTEMBEDR_TSNE_COMPACT_IDS_H

#include <cstddef>
#include <cstdint>

constexpr int kTsneCompactDegree = 30;

inline bool tsne_compact_ids_valid(const std::uint32_t* ids, int first,
                                   int rows, int vertices) {
  for (int row = 0; row < rows; ++row) {
    std::uint32_t seen[64]{};
    const auto* neighbors = ids + std::size_t(row) * kTsneCompactDegree;
    for (int i = 0; i < kTsneCompactDegree; ++i) {
      const auto id = neighbors[i];
      if (!id || id > static_cast<std::uint32_t>(vertices) ||
          id == static_cast<std::uint32_t>(first + row + 1)) return false;
      auto slot = (id * 2654435761u) >> 26;
      while (seen[slot] && seen[slot] != id) slot = (slot + 1) & 63u;
      if (seen[slot] == id) return false;
      seen[slot] = id;
    }
  }
  return true;
}

#endif
