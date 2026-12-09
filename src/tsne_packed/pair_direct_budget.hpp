#ifndef FASTEMBEDR_PAIR_DIRECT_BUDGET_H
#define FASTEMBEDR_PAIR_DIRECT_BUDGET_H

#include "pair_tiles.hpp"

namespace pairtiles {
constexpr U direct_read_alignment = 4096;
constexpr U direct_read_block_bytes = 4 * 1024 * 1024;
constexpr U direct_read_depth = 4;
constexpr U direct_read_workers = 2;
constexpr U direct_read_ring_bytes = direct_read_block_bytes * direct_read_depth;

inline U direct_host_bytes(U cells) {
  // Both the persistent sequence and its per-pass range copy are live.
  return add(add(direct_read_ring_bytes, 1024 * 1024), mul(cells, 64));
}
}
#endif
