#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fastembedr {

struct TsneBucketCounts {
  std::uint64_t pairs = 0;
  std::uint64_t incoming = 0;
  std::uint64_t outgoing = 0;
};

inline double tsne_bucket_disk_budget(
    const std::vector<TsneBucketCounts>& buckets,
    std::uint64_t edges, std::uint64_t vertices, std::uint64_t capacity) {
  // Every byte count below is exact in a double within this envelope.
  constexpr auto exact_limit = (std::uint64_t{1} << 53) - 1;
  if (vertices >= exact_limit / 8 || capacity == 0)
    throw std::runtime_error("Invalid t-SNE graph disk budget dimensions.");
  const auto offset_bytes = 8 * (vertices + 1);
  if (edges > (exact_limit - offset_bytes) / 64)
    throw std::overflow_error("t-SNE graph disk budget exceeds exact range.");

  const auto staged = 12 * edges;
  auto peak = staged;
  std::uint64_t consumed = 0;
  std::uint64_t pending = 0;
  for (const auto& bucket : buckets) {
    if (bucket.pairs > edges - consumed || bucket.incoming > pending ||
        bucket.outgoing > bucket.pairs) {
      throw std::runtime_error("t-SNE graph bucket counts are inconsistent.");
    }
    // Earlier pairs have up to two endpoints. A waiting reverse endpoint
    // occupies 12 bytes and a published endpoint occupies eight.
    const auto live = staged + 4 * (consumed + pending);
    const auto pair_bytes = 12 * bucket.pairs;
    const auto rows = 2 * bucket.pairs - bucket.outgoing + bucket.incoming;
    const auto row_bytes = 12 * rows;
    // A merge copies the smallest group, at most 32/63 of the runs' bytes.
    const auto merge = rows > 32 * capacity ?
      32 * (row_bytes / 63) + (32 * (row_bytes % 63) + 62) / 63 : 0;
    const auto extra = std::max({2 * pair_bytes,
      pair_bytes + 12 * bucket.incoming, pair_bytes + merge,
      pair_bytes + 8 * rows});
    peak = std::max(peak, live + extra);
    consumed += bucket.pairs;
    pending += bucket.outgoing;
    pending -= bucket.incoming;
  }
  if (consumed != edges || pending != 0)
    throw std::runtime_error("t-SNE graph bucket counts are incomplete.");
  return static_cast<double>(peak + offset_bytes);
}

}  // namespace fastembedr
