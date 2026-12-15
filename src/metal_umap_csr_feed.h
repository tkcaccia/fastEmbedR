#ifndef FASTEMBEDR_METAL_UMAP_CSR_FEED_H
#define FASTEMBEDR_METAL_UMAP_CSR_FEED_H

#include <algorithm>
#include <stdexcept>
#include <vector>

#include "massive_umap_metal.h"

namespace fastembedr {

struct MetalUmapCsrCursor {
  std::uint64_t row = 1;
  std::uint64_t edge = 0;
};

template <typename Scan>
void metal_umap_csr_fill(Scan scan, MetalUmapCsrCursor start, float max_weight,
    int epochs, std::uint64_t before_tail, MetalUmapCsrCursor* tail,
    const FastembedrUmapCompactAppend& append) {
  constexpr std::size_t batch = 65536;
  std::vector<FastembedrUmapCompactEdge> edges;
  edges.reserve(batch);
  const float min_weight = max_weight / epochs;
  scan(start.row, [&](std::uint64_t head, std::uint64_t neighbor,
                       float weight, std::uint64_t position) {
    if (position < start.edge || weight < min_weight || head == neighbor)
      return;
    if (tail && before_tail == 0) {
      *tail = {head + 1, position};
      tail = nullptr;
    } else if (tail) {
      --before_tail;
    }
    edges.push_back({static_cast<std::uint32_t>(head),
      static_cast<std::uint32_t>(neighbor),
      std::max(1.0f, max_weight / std::max(weight, 1e-6f))});
    if (edges.size() == batch) {
      append(edges.data(), edges.size());
      edges.clear();
    }
  });
  if (!edges.empty()) append(edges.data(), edges.size());
}

template <typename Emit>
void metal_umap_csr_tiles(const FastembedrUmapCompactTail& replay,
    FastembedrUmapCompactEdge* tile, std::size_t capacity,
    std::size_t expected, Emit emit) {
  if (!capacity)
    throw std::invalid_argument("Metal UMAP CSR tile needs positive capacity.");
  std::size_t in_tile = 0, seen = 0;
  replay([&](const FastembedrUmapCompactEdge* edges, std::size_t count) {
    if (count > expected - seen)
      throw std::runtime_error("Metal UMAP CSR tail gained active edges.");
    seen += count;
    for (std::size_t first = 0; first < count;) {
      const auto copy = std::min(count - first, capacity - in_tile);
      std::copy_n(edges + first, copy, tile + in_tile);
      in_tile += copy;
      first += copy;
      if (in_tile == capacity) {
        emit(in_tile);
        in_tile = 0;
      }
    }
  });
  if (seen != expected)
    throw std::runtime_error("Metal UMAP CSR tail lost active edges.");
  if (in_tile) emit(in_tile);
}

}  // namespace fastembedr

#endif
