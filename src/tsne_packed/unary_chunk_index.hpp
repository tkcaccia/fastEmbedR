#ifndef FASTEMBEDR_EXPERIMENT_UNARY_CHUNK_INDEX_H
#define FASTEMBEDR_EXPERIMENT_UNARY_CHUNK_INDEX_H

#include "pair_tiles.hpp"

namespace ordered_pairs {
using pairtiles::Byte;
using pairtiles::Cell;
using pairtiles::DegreeCursor;
using pairtiles::U;
using pairtiles::add;
using pairtiles::ceil_div;
using pairtiles::size;

// One cumulative delimiter position per row chunk, plus a final sentinel.
inline std::vector<U> unary_chunk_anchors(const Cell& cell, const Byte* data,
                                         U rows, U chunk, U rank) {
  if (cell.bitmap != 2 || !rows || !chunk || !data)
    throw std::invalid_argument("expected bounded unary pair degrees");
  std::vector<U> anchors;
  anchors.reserve(size(add(ceil_div(rows, chunk), 1)));
  DegreeCursor cursor(cell, data, rows, rank);
  U bits = 0;
  for (U row = 0; row < rows; ++row) {
    if (row % chunk == 0) anchors.push_back(bits);
    bits = add(bits, add(cursor.next(row), 1));
  }
  cursor.finish();
  if (bits != add(rows, cell.edges))
    throw std::runtime_error("unary anchors miss rows or edges");
  anchors.push_back(bits);
  return anchors;
}

// The packed receipt authenticates the complete payload. Scan its marker
// counts by machine word, selecting only the markers that end chunks.
inline std::vector<U> unary_receipt_anchors(const Cell& cell,
    const Byte* data, U available_bytes, U rows, U chunk, U rank) {
  if (cell.bitmap != 2 || !rows || !chunk || !rank || !data)
    throw std::invalid_argument("expected authenticated unary pair degrees");
  const auto extent = add(rows, cell.edges);
  const auto bytes = ceil_div(extent, 8);
  if (available_bytes != bytes || cell.degree_bytes != bytes ||
      cell.edges > pairtiles::mul(rows, rank) ||
      (extent % 8 && data[bytes - 1] >> (extent % 8)))
    throw std::runtime_error("invalid unary receipt extent or padding");
  const U terminal = extent - 1;
  if (!(data[terminal / 8] & (1u << (terminal % 8))))
    throw std::runtime_error("unary receipt is missing its terminal marker");

  std::vector<U> anchors{0};
  anchors.reserve(size(add(ceil_div(rows, chunk), 1)));
  U observed = 0, next_row = std::min(chunk, rows), last_row = 0;
  const auto append = [&](U bits, U consumed_rows) {
    const auto interval = bits - anchors.back();
    const auto count = consumed_rows - last_row;
    if (interval < count || interval - count > pairtiles::mul(count, rank))
      throw std::runtime_error("unary receipt chunk exceeds rank");
    anchors.push_back(bits);
    last_row = consumed_rows;
  };
  const auto scan = [&](U word, U first) {
    const auto through = observed + __builtin_popcountll(word);
    for (; next_row < rows && next_row <= through;) {
      auto selected = word;
      for (U skip = next_row - observed - 1; skip; --skip)
        selected &= selected - 1;
      append(first + __builtin_ctzll(selected) + 1, next_row);
      next_row += std::min(chunk, rows - next_row);
    }
    observed = through;
  };
  U offset = 0;
  for (; bytes - offset >= sizeof(U); offset += sizeof(U)) {
    U word;
    std::memcpy(&word, data + offset, sizeof(word));
    scan(word, offset * 8);
  }
  if (offset < bytes) {
    U tail = 0;
    std::memcpy(&tail, data + offset, size(bytes - offset));
    scan(tail, offset * 8);
  }
  if (observed != rows || next_row != rows)
    throw std::runtime_error("unary receipt marker count does not match rows");
  append(extent, rows);
  return anchors;
}

inline void unary_row_ends_wordscan(const Byte* data, U capacity_bits,
    U begin, U end, U rows, U expected_edges, std::uint32_t* ends) {
  if (!data || !ends || begin >= end || end > capacity_bits ||
      end - begin != add(rows, expected_edges) || expected_edges > UINT32_MAX)
    throw std::invalid_argument("invalid unary degree chunk");
  const U first_word = begin / 64;
  const U last_word = (end - 1) / 64;
  const auto load = [&](U index) {
    const U absolute = index * 64;
    const U upto = std::min(end - absolute, U(64));
    U word = 0;
    std::memcpy(&word, data + absolute / 8, size(ceil_div(upto, 8)));
    if (upto < 64) word &= (U(1) << upto) - 1;
    if (index == first_word && begin % 64)
      word &= UINT64_MAX << (begin % 64);
    return word;
  };
  std::vector<U> offsets(size(last_word - first_word + 1));
  U delimiters = 0;
  for (U w = first_word; w <= last_word; ++w) {
    offsets[w - first_word] = delimiters;
    delimiters = add(delimiters, __builtin_popcountll(load(w)));
  }
  if (delimiters != rows)
    throw std::runtime_error("unary chunk marker count changed");
  // Each word can be handled independently after the exclusive marker scan.
  for (U w = first_word; w <= last_word; ++w) {
    U row = offsets[w - first_word];
    for (U word = load(w); word; word &= word - 1) {
      const U marker = (w * 64) + __builtin_ctzll(word);
      if (marker < add(begin, row) || marker - begin - row > expected_edges)
        throw std::runtime_error("unary marker lies outside edge span");
      ends[row] = std::uint32_t(marker - begin - row);
      ++row;
    }
  }
  if (ends[rows - 1] != expected_edges)
    throw std::runtime_error("unary chunk ends before the last edge");
}
}  // namespace ordered_pairs
#endif
