#ifndef FASTEMBEDR_EXPERIMENT_UNARY_PAIR_CARRIER_H
#define FASTEMBEDR_EXPERIMENT_UNARY_PAIR_CARRIER_H

#include "unary_chunk_index.hpp"
#include "unary_prefix_config.hpp"

namespace ordered_pairs {
struct ByteSpan { U offset, bytes; };

struct UnaryFrame {
  PairUnaryPrefixConfig config;
  ByteSpan degrees, targets;
  U first_row, first_edge, first_target_byte;
  unsigned target_bits, target_shift;
};

inline UnaryFrame unary_frame(const pairtiles::Geometry& g,
    const Cell& c, const std::vector<U>& anchors, U chunk_rows, U index) {
  if (c.source >= g.tiles || c.target >= g.tiles)
    throw std::invalid_argument("unary cell outside tile directory");
  const auto rows = g.rows(c.source);
  if (c.bitmap != 2 || !g.packed || !chunk_rows ||
      chunk_rows > pair_unary_row_cap || !g.k || g.k > pair_unary_rank_cap ||
      index >= ceil_div(rows, chunk_rows) ||
      anchors.size() != add(ceil_div(rows, chunk_rows), 1) ||
      anchors.front() != 0 || anchors.back() != add(rows, c.edges))
    throw std::invalid_argument("invalid unary pair schedule");
  const U first = pairtiles::mul(index, chunk_rows);
  const U count = std::min(chunk_rows, rows - first);
  const U begin = anchors[index], end = anchors[index + 1];
  if (end <= begin || begin < first || end < first + count ||
      end > add(rows, c.edges) || ceil_div(end, 8) > c.degree_bytes)
    throw std::runtime_error("invalid unary pair anchor");
  const U edge0 = begin - first;
  const U edge1 = end - first - count;
  if (edge1 < edge0 || edge1 > c.edges ||
      edge1 - edge0 > pairtiles::mul(count, g.k))
    throw std::runtime_error("invalid unary pair frame edge count");
  const auto bits = g.local_bits(c.target);
  const auto data_start = pairtiles::mul(edge0, bits);
  const auto data_end = pairtiles::mul(edge1, bits);
  const U byte_start = data_start / 8;
  const U degree_bytes = ceil_div(end, 8) - begin / 8;
  return {
    {std::uint32_t(count), std::uint32_t(edge1 - edge0),
     std::uint32_t(end - begin), std::uint32_t(degree_bytes),
     std::uint32_t(begin % 8), std::uint32_t(g.k)},
    {add(c.offset, begin / 8), degree_bytes},
    {add(add(c.offset, c.degree_bytes), byte_start),
     ceil_div(data_end, 8) - byte_start},
    first, edge0, byte_start, bits, static_cast<unsigned>(data_start % 8)
  };
}

template <typename Input, typename Consume>
U unary_wire_frames(const pairtiles::Geometry& g, const Cell& cell,
    const std::vector<U>& anchors, U chunk_rows, std::vector<Byte>& degree,
    std::vector<Byte>& targets, Input read, Consume consume) {
  if (!chunk_rows || cell.source >= g.tiles || cell.degree_bytes > degree.size())
    throw std::runtime_error("unary degrees exceed their admitted buffer");
  read(degree.data(), cell.degree_bytes);
  U read_targets = 0;
  Byte reused = 0;
  for (U i = 0; i < ceil_div(g.rows(cell.source), chunk_rows); ++i) {
    const auto f = unary_frame(g, cell, anchors, chunk_rows, i);
    if (!f.config.edges) continue;
    const auto padded = ceil_div(f.targets.bytes, 4) * 4;
    if (padded > targets.size() || read_targets < f.first_target_byte ||
        read_targets - f.first_target_byte > 1 ||
        read_targets - f.first_target_byte > f.targets.bytes)
      throw std::runtime_error("unary target stream or buffer mismatch");
    const U overlap = read_targets - f.first_target_byte;
    if (overlap) targets[0] = reused;
    if (f.targets.bytes > overlap)
      read(targets.data() + overlap, f.targets.bytes - overlap);
    if (f.targets.bytes) reused = targets[f.targets.bytes - 1];
    read_targets = add(f.first_target_byte, f.targets.bytes);
    if (padded > f.targets.bytes)
      std::fill_n(targets.begin() + f.targets.bytes, padded - f.targets.bytes, 0);
    consume(f, degree.data() + (f.degrees.offset - cell.offset), targets.data());
  }
  if (read_targets != g.target_bytes(cell.edges, cell.target))
    throw std::runtime_error("unary frames did not consume every target byte");
  return add(cell.degree_bytes, read_targets);
}
}  // namespace ordered_pairs
#endif
