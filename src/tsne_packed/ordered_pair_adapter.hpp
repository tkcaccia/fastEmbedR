#ifndef FASTEMBEDR_EXPERIMENT_ORDERED_PAIR_ADAPTER_H
#define FASTEMBEDR_EXPERIMENT_ORDERED_PAIR_ADAPTER_H

#include "ordered_direct_reader.hpp"
#include "pair_tiles.hpp"

namespace ordered_pairs {
using namespace pairtiles;

class Sequence {
 public:
  explicit Sequence(const pairtiles::Reader& reader, U owners = 1) {
    const auto& g = reader.geometry();
    if (!owners || owners > g.tiles)
      throw std::invalid_argument("invalid group width for pair reads");
    cells.reserve(reader.cells().size());
    ranges.reserve(reader.cells().size());
    const auto add_cell = [&](const Cell* cell) {
      if (!cell) return;
      cells.push_back(cell);
      ranges.push_back({cell->offset, pairtiles::add(cell->degree_bytes,
        g.target_bytes(cell->edges, cell->target))});
    };
    const auto add_pair = [&](U a, U b) {
      add_cell(reader.find(a, b));
      if (a != b) add_cell(reader.find(b, a));
    };
    // Stage uses the same pair order. Retain every directed cell once.
    for (U first = 0; first < g.tiles;) {
      const auto end = first + std::min(owners, g.tiles - first);
      for (U a = first; a < end; ++a)
        for (U b = a; b < end; ++b) add_pair(a, b);
      for (U b = end; b < g.tiles; ++b)
        for (U a = first; a < end; ++a) add_pair(a, b);
      first = end;
    }
    if (cells.size() != reader.cells().size())
      throw std::runtime_error("pair read sequence omitted graph cells");
  }
  std::vector<const Cell*> cells;
  std::vector<ordered_reads::Range> ranges;
};

template <typename Degrees, typename Chunks>
U ordered_wire(pairtiles::Reader& normal, ordered_reads::Reader& io,
    const Cell& cell, ordered_reads::Range range, Degrees degrees,
    Chunks chunks) {
  io.begin_range(range);
  return normal.wire_chunks_input(cell, [&](void* into, U bytes) {
    io.read_exact(into, bytes);
  }, degrees, chunks);
}
}  // namespace ordered_pairs
#endif
