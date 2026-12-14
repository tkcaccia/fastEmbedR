#ifndef FASTEMBEDR_SPECTRAL_PACKED_CUDA_WIRE_H
#define FASTEMBEDR_SPECTRAL_PACKED_CUDA_WIRE_H

#include "../tsne_packed/pair_id_bits.hpp"
#include "ordered_block.h"

#include <cstddef>
#include <cstdint>

namespace fer_a2_cuda {

using Word = std::uint32_t;
using Byte = unsigned char;
constexpr unsigned group_words = fer_spectral::group_size;
constexpr Word literal_row = 0xffffffffu;
constexpr Word exact_one = fer_spectral::exact_one;

#if defined(__CUDACC__)
#define FER_WIRE_HD __host__ __device__
#else
#define FER_WIRE_HD
#endif

struct Row {
  Word first;
  Word end;
  Word prior_anchors;
  Word anchor;
};

struct View {
  const Byte* payload;
  const Row* rows;
  const Word* anchor_groups;
  const Word* gap_groups;
  const Word* weight_groups;
  const Word* literal_prefix;
  Word edge_count;
  Word row_count;
  Word ones_offset;
  Word bases_offset;
  Word raw_ids_offset;
  Word raw_weights_offset;
  bool raw;
};

FER_WIRE_HD inline Word word(const Byte* bytes, Word at) {
  return Word(bytes[at]) | (Word(bytes[at + 1]) << 8) |
    (Word(bytes[at + 2]) << 16) | (Word(bytes[at + 3]) << 24);
}

FER_WIRE_HD inline Word group_value(const Byte* bytes, const Word* groups,
                                    Word index) {
  const auto packed = groups[index / group_words];
  const auto width = packed >> 24;
  const auto start = packed & 0x00ffffffu;
  return static_cast<Word>(pairtiles::read_id_bytes(
      bytes + start, Word(index % group_words) * width, width));
}

FER_WIRE_HD inline Word bitmap_word(const Byte* bytes, Word bytes_count,
                                    Word start) {
  Word result = 0;
  for (Word byte = 0; byte < 4 && start + byte < bytes_count; ++byte)
    result |= Word(bytes[start + byte]) << (byte * 8);
  return result;
}

FER_WIRE_HD inline unsigned popcount(Word value) {
#if defined(__CUDA_ARCH__)
  return __popc(value);
#else
  return static_cast<unsigned>(__builtin_popcount(value));
#endif
}

FER_WIRE_HD inline bool decode_row(View view, Word row, Word* ids,
                                   Word first_edge) {
  const auto extent = view.rows[row];
  if (view.raw) {
    for (auto edge = extent.first; edge < extent.end; ++edge)
      ids[edge - first_edge] = word(view.payload,
                                    view.raw_ids_offset + 4 * edge);
    return true;
  }
  auto edge = extent.first;
  auto gap = edge - extent.prior_anchors;
  std::uint64_t target = 0;
  if (extent.anchor != literal_row) {
    target = group_value(view.payload, view.anchor_groups, extent.anchor);
    ids[edge++ - first_edge] = static_cast<Word>(target);
    for (; edge < extent.end; ++edge) {
      target += group_value(view.payload, view.gap_groups, gap++);
      if (target > UINT32_MAX) return false;
      ids[edge - first_edge] = static_cast<Word>(target);
    }
  } else {
    for (; edge < extent.end; ++edge)
      ids[edge - first_edge] = group_value(view.payload, view.gap_groups,
                                           gap++);
  }
  return true;
}

FER_WIRE_HD inline bool decode_weight(View view, Word edge, Word& output) {
  if (view.raw) {
    output = word(view.payload, view.raw_weights_offset + 4 * edge);
    return true;
  }
  const Word block = edge / 32;
  const auto flags = bitmap_word(view.payload + view.ones_offset,
      (view.edge_count + 7) / 8, block * 4);
  const Word bit = Word{1} << (edge % 32);
  if ((flags & bit) != 0) {
    output = exact_one;
    return true;
  }
  const Word literal = view.literal_prefix[block] + edge % 32 -
    popcount(flags & (bit - 1));
  const std::uint64_t restored =
    word(view.payload, view.bases_offset + 4 * (literal / group_words)) +
    std::uint64_t{group_value(view.payload, view.weight_groups, literal)};
  if (restored > UINT32_MAX) return false;
  output = static_cast<Word>(restored);
  return true;
}

using Bytes = fer_spectral::Bytes;
using Words = fer_spectral::Words;

constexpr auto max_rows = fer_spectral::max_rows;
constexpr auto max_edges = fer_spectral::max_edges;
constexpr std::size_t max_payload = 9 + 4 * (max_rows + 2 * max_edges);
constexpr std::size_t kDescriptorBytes = max_rows * sizeof(Row) +
  sizeof(Word) * (max_rows / group_words + 2 * max_edges / group_words +
    max_edges / 32);
constexpr std::size_t kPackedFrameBytes =
  ((max_payload + 3) & ~std::size_t{3}) +
  kDescriptorBytes;
constexpr std::size_t kPinnedExtraBytes = kPackedFrameBytes + sizeof(int);
constexpr std::size_t kDeviceExtraBytes = kPackedFrameBytes + sizeof(int);

struct Shape {
  Word rows;
  Word edges;
  Word plain;
  Word crc;
  std::uint64_t first_row;
  std::uint64_t first_edge;
};

struct Plan {
  Shape shape{};
  std::vector<Row> rows;
  Words anchors, gaps, weights, literal_prefix;
  Word ones_offset = 0;
  Word bases_offset = 0;
  Word ids_offset = 0;
  Word weights_offset = 0;
  bool raw = false;
  const Byte* checked_payload = nullptr;
  std::size_t checked_bytes = 0;

  bool binds(const Bytes& payload) const {
    return checked_payload == payload.data() && checked_bytes == payload.size();
  }

  std::size_t descriptor_bytes() const {
    return rows.size() * sizeof(Row) + sizeof(Word) *
      (anchors.size() + gaps.size() + weights.size() + literal_prefix.size());
  }

  std::size_t upload_bytes(const Bytes& payload) const {
    return shape.edges ? ((payload.size() + 3) & ~std::size_t{3}) +
      descriptor_bytes() : 0;
  }

  View view(const Bytes& payload) const {
    return {payload.data(), rows.data(), anchors.data(), gaps.data(),
      weights.data(), literal_prefix.data(), shape.edges, shape.rows,
      ones_offset, bases_offset, ids_offset, weights_offset, raw};
  }
};

#undef FER_WIRE_HD
}  // namespace fer_a2_cuda
#endif
