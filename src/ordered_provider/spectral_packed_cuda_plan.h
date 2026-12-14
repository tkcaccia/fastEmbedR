#ifndef FASTEMBEDR_SPECTRAL_PACKED_CUDA_PLAN_H
#define FASTEMBEDR_SPECTRAL_PACKED_CUDA_PLAN_H

#include "spectral_packed_cuda_wire.h"

#include <zlib.h>

namespace fer_a2_cuda {

using fer_spectral::check;

inline Word advance(fer_spectral::View& view, std::size_t length) {
  check(length <= view.bytes.size() - view.pos, "truncated planned section");
  const auto first = static_cast<Word>(view.pos);
  view.pos += length;
  return first;
}

inline Word bitmap(fer_spectral::View& view, Word count) {
  const auto bytes = (count + 7) / 8;
  const auto first = advance(view, bytes);
  check(count % 8 == 0 || (view.bytes[first + bytes - 1] >> (count % 8)) == 0,
        "set bitmap padding");
  return first;
}

inline Words groups(fer_spectral::View& view, Word words) {
  Words result;
  result.reserve((words + group_words - 1) / group_words);
  for (Word first = 0; first < words; first += group_words) {
    auto width = view.take(1);
    check(width <= 32, "illegal group width");
    const Word bits = width * std::min(words - first, group_words);
    const auto bytes = (bits + 7) / 8;
    const auto start = advance(view, bytes);
    check(start < 0x01000000u, "packed group origin exceeds descriptor");
    check(bits % 8 == 0 || (view.bytes[start + bytes - 1] >> (bits % 8)) == 0,
          "set packed group padding");
    result.push_back(start | (width << 24));
  }
  return result;
}

inline Plan parse(const Bytes& payload, const Shape& declared) {
  check(declared.rows && declared.rows <= fer_spectral::max_rows &&
        declared.edges <= fer_spectral::max_edges, "invalid frame dimensions");
  check(declared.first_row <= UINT64_MAX - declared.rows &&
        declared.first_edge <= UINT64_MAX - declared.edges,
        "global frame ordinal overflow");
  check(declared.plain == 9 + 4 * (declared.rows + 2 * declared.edges) &&
        payload.size() >= 9 && payload.size() <= declared.plain &&
        crc32_z(0, payload.data(), payload.size()) == declared.crc,
        "frame wire extent or CRC differs");
  fer_spectral::View view{payload};
  check(view.take(4) == declared.rows && view.take(4) == declared.edges,
        "encoded frame shape differs");
  const auto mode = view.take(1);
  check(mode == 0 || mode == 2, "unsupported A2 frame mode");
  Plan result;
  result.raw = mode == 0;
  result.shape = declared;
  result.checked_payload = payload.data();
  result.checked_bytes = payload.size();
  Words lengths;
  Word restarts = 0;
  Word row_bits = 0;
  if (result.raw) {
    lengths.resize(declared.rows);
    for (auto& length : lengths) length = view.take(4);
  } else {
    lengths = fer_spectral::unpack(view, declared.rows);
    row_bits = bitmap(view, declared.rows);
  }
  result.rows.reserve(lengths.size());
  Word next = 0;
  for (Word row = 0; row < lengths.size(); ++row) {
    const auto length = lengths[row];
    check(length <= declared.edges - next, "row exceeds declared edge extent");
    const bool anchored = !result.raw &&
        ((payload[row_bits + row / 8] >> (row % 8)) & 1u) != 0;
    check(!anchored || length > 0, "anchor flag on empty row");
    result.rows.push_back({next, next + length, restarts,
                          anchored ? restarts : literal_row});
    restarts += anchored;
    next += length;
  }
  check(next == declared.edges && restarts <= next, "incomplete row coverage");
  if (result.raw) {
    result.ids_offset = advance(view, sizeof(Word) * declared.edges);
    result.weights_offset = advance(view, sizeof(Word) * declared.edges);
  } else {
    result.anchors = groups(view, restarts);
    result.gaps = groups(view, declared.edges - restarts);
    result.ones_offset = bitmap(view, declared.edges);
    Word literals = 0;
    for (Word edge = 0; edge < declared.edges; edge += 32) {
      const Word valid = std::min<Word>(32, declared.edges - edge);
      const auto flag = bitmap_word(payload.data() + result.ones_offset,
          (declared.edges + 7) / 8, edge / 8);
      result.literal_prefix.push_back(literals);
      literals += valid - popcount(flag);
    }
    const auto bases = (literals + group_words - 1) / group_words;
    result.bases_offset = advance(view, sizeof(Word) * bases);
    result.weights = groups(view, literals);
  }
  check(view.pos == payload.size(), "trailing A2 payload bytes");
  return result;
}

}  // namespace fer_a2_cuda
#endif
