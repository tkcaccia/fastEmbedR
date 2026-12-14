#ifndef FASTEMBEDR_SPECTRAL_ORDERED_UPLOAD_H
#define FASTEMBEDR_SPECTRAL_ORDERED_UPLOAD_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace spectral_ordered {
constexpr std::uint64_t upload_bytes = 4 * 1024 * 1024;

template <class Graph, class Upload, class Interrupt>
void upload_prefix(Graph& graph, std::uint64_t prefix,
                   Upload upload, Interrupt interrupt) {
  const auto n = graph.vertices();
  constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
  if (n >= limit / 8 || prefix > graph.edges() || prefix > limit / 4)
    throw std::out_of_range("Ordered spectral prefix exceeds its extent.");

  {
    constexpr auto capacity = upload_bytes / sizeof(std::uint64_t);
    std::vector<std::uint64_t> offsets(std::min(n + 1, capacity));
    for (std::uint64_t first = 0; first <= n;) {
      const auto count = std::min(n + 1 - first, capacity);
      graph.read_offsets(first, count, offsets.data());
      upload(0, first * 8, count * 8, offsets.data());
      first += count;
      interrupt();
    }
  }
  constexpr auto capacity = upload_bytes / sizeof(std::uint32_t);
  std::vector<std::uint32_t> neighbors(std::min(prefix, capacity));
  std::vector<float> weights(neighbors.size());
  for (std::uint64_t first = 0; first < prefix;) {
    const auto count = std::min(prefix - first, capacity);
    graph.read_edges(first, count, neighbors.data(), weights.data());
    upload(1, first * 4, count * 4, neighbors.data());
    upload(2, first * 4, count * 4, weights.data());
    first += count;
    interrupt();
  }
}
}  // namespace spectral_ordered

#endif
