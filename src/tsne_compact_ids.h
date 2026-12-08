// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_COMPACT_IDS_H
#define FASTEMBEDR_TSNE_COMPACT_IDS_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

constexpr int kTsneCompactDegree = 30;

inline std::uint64_t tsne_compact_id_bytes(std::uint64_t vertices) {
  return vertices <= std::numeric_limits<std::uint32_t>::max() ? 4 : 8;
}

inline std::uint64_t tsne_compact_file_id_bytes(std::uint64_t vertices,
    std::uint64_t bytes) {
  if (!vertices ||
      vertices > std::numeric_limits<std::uint64_t>::max() / kTsneCompactDegree)
    throw std::invalid_argument("Invalid compact t-SNE graph extent.");
  const auto edges = vertices * kTsneCompactDegree;
  const auto width = bytes / edges;
  if ((width != 4 && width != 8) || width < tsne_compact_id_bytes(vertices) ||
      bytes % edges)
    throw std::invalid_argument("Invalid compact t-SNE ID file size.");
  return width;
}

struct TsneCompactTile {
  std::uint64_t offset;
  std::uint64_t bytes;
};

inline TsneCompactTile tsne_compact_tile(std::uint64_t vertices,
    std::uint64_t first, std::uint64_t rows, std::uint64_t width) {
  if ((width != 4 && width != 8) || width < tsne_compact_id_bytes(vertices))
    throw std::invalid_argument("Invalid compact t-SNE ID width.");
  const auto stride = width * kTsneCompactDegree;
  if (!rows || first >= vertices || rows > vertices - first ||
      vertices > std::numeric_limits<std::uint64_t>::max() / stride)
    throw std::out_of_range("Compact t-SNE tile exceeds its graph extent.");
  return {first * stride, rows * stride};
}

template <typename Index>
inline bool tsne_compact_ids_valid(const Index* ids, std::uint64_t first,
    std::uint64_t rows, std::uint64_t vertices) {
  if (!ids || first > vertices || rows > vertices - first) return false;
  for (std::uint64_t row = 0; row < rows; ++row) {
    Index seen[64]{};
    const auto* neighbors = ids + std::size_t(row) * kTsneCompactDegree;
    for (int i = 0; i < kTsneCompactDegree; ++i) {
      const auto id = neighbors[i];
      if (!id || id > vertices || id == first + row + 1) return false;
      auto hash = static_cast<std::uint32_t>(id);
      if constexpr (sizeof(Index) > 4)
        hash ^= static_cast<std::uint32_t>(id >> 32);
      auto slot = (hash * 2654435761u) >> 26;
      while (seen[slot] && seen[slot] != id) slot = (slot + 1) & 63u;
      if (seen[slot] == id) return false;
      seen[slot] = id;
    }
  }
  return true;
}

#endif
