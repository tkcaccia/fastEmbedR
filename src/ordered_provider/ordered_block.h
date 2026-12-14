#ifndef FER_SPECTRAL_ORDERED_BLOCK_H
#define FER_SPECTRAL_ORDERED_BLOCK_H

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace fer_spectral {
using Word = std::uint32_t;
using Bytes = std::vector<std::uint8_t>;
using Words = std::vector<Word>;
constexpr Word group_size = 128;
constexpr Word max_rows = 32768;
constexpr Word max_edges = 1u << 20;
constexpr Word exact_one = 0x3f800000u;

struct Rows {
  Words lengths, ids, weights;
  bool operator==(const Rows& other) const {
    return lengths == other.lengths && ids == other.ids &&
      weights == other.weights;
  }
};

inline void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

inline void append(Bytes& bytes, Word value, unsigned count) {
  for (unsigned index = 0; index < count; ++index)
    bytes.push_back(static_cast<std::uint8_t>(value >> (8 * index)));
}

struct View {
  const Bytes& bytes;
  std::size_t pos = 0;
  Word take(unsigned count) {
    check(count <= 4 && count <= bytes.size() - pos, "truncated word");
    Word value = 0;
    for (unsigned index = 0; index < count; ++index)
      value |= static_cast<Word>(bytes[pos++]) << (8 * index);
    return value;
  }
};

inline Word validate(const Rows& rows) {
  check(!rows.lengths.empty() && rows.lengths.size() <= max_rows &&
          rows.ids.size() <= max_edges &&
          rows.ids.size() == rows.weights.size(), "block extent differs");
  Word count = 0;
  for (const auto n : rows.lengths) {
    check(n <= max_edges - count, "block exceeds decoded bound");
    count += n;
  }
  check(count == rows.ids.size(), "row lengths do not cover block");
  return count;
}

inline void pack(Bytes& bytes, const Words& values) {
  for (std::size_t first = 0; first < values.size(); first += group_size) {
    const auto last = std::min(values.size(), first + group_size);
    Word mask = 0;
    for (auto i = first; i != last; ++i) mask |= values[i];
    const auto bits = mask ? 32 - __builtin_clz(mask) : 0;
    bytes.push_back(static_cast<std::uint8_t>(bits));
    std::uint64_t accumulator = 0;
    unsigned pending = 0;
    for (auto i = first; i != last; ++i) {
      accumulator |= static_cast<std::uint64_t>(values[i]) << pending;
      pending += bits;
      while (pending >= 8) {
        bytes.push_back(static_cast<std::uint8_t>(accumulator));
        accumulator >>= 8;
        pending -= 8;
      }
    }
    if (pending) bytes.push_back(static_cast<std::uint8_t>(accumulator));
  }
}

inline Words unpack(View& view, Word n) {
  Words values(n);
  for (Word first = 0; first < n; first += group_size) {
    const auto count = std::min(n - first, group_size);
    const auto width = view.take(1);
    check(width <= 32, "bit width out of range");
    if (width == 0) continue;
    const auto total_bits = count * width;
    const auto packed_bytes = (total_bits + 7) / 8;
    check(packed_bytes <= view.bytes.size() - view.pos, "truncated group");
    const auto* packed = view.bytes.data() + view.pos;
    const auto residual_bits = total_bits % 8;
    check(!residual_bits || (packed[packed_bytes - 1] >> residual_bits) == 0,
          "nonzero group padding");
    const auto mask = (std::uint64_t{1} << width) - 1;
    for (Word i = 0, bit = 0; i < count; ++i, bit += width) {
      const auto at = bit / 8;
      std::uint64_t word = 0;
      const auto available = packed_bytes - at;
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      if (available >= sizeof(word)) {
        std::memcpy(&word, packed + at, sizeof(word));
      } else
#endif
      {
        const auto bytes = std::min<unsigned>(available, sizeof(word));
        for (unsigned j = 0; j < bytes; ++j)
          word |= static_cast<std::uint64_t>(packed[at + j]) << (8 * j);
      }
      values[first + i] = static_cast<Word>((word >> (bit % 8)) & mask);
    }
    view.pos += packed_bytes;
  }
  return values;
}

inline Bytes encode(const Rows& rows, bool compact) {
  const auto edges = validate(rows);
  Bytes result;
  append(result, static_cast<Word>(rows.lengths.size()), 4);
  append(result, edges, 4);
  append(result, compact ? 1u : 0u, 1);
  if (!compact) {
    for (const auto* span : {&rows.lengths, &rows.ids, &rows.weights})
      for (const auto value : *span) append(result, value, 4);
    return result;
  }
  pack(result, rows.lengths);
  const auto row_flags = result.size();
  result.resize(row_flags + (rows.lengths.size() + 7) / 8, 0);
  Words targets = rows.ids;
  Word first = 0;
  for (std::size_t row = 0; row < rows.lengths.size(); ++row) {
    const auto last = first + rows.lengths[row];
    const auto sorted = std::is_sorted(rows.ids.begin() + first,
                                       rows.ids.begin() + last);
    if (sorted && first != last) {
      result[row_flags + row / 8] |= 1u << (row % 8);
      for (auto i = first + 1; i < last; ++i)
        targets[i] = rows.ids[i] - rows.ids[i - 1];
    }
    first = last;
  }
  pack(result, targets);
  const auto ones = std::count(rows.weights.begin(), rows.weights.end(),
                               exact_one);
  const auto mask_size = (edges + 7) / 8;
  const bool mapped_ones = 4 * ones > mask_size;
  result.push_back(mapped_ones ? 1 : 0);
  const auto weight_flags = result.size();
  if (mapped_ones) result.resize(weight_flags + mask_size, 0);
  for (Word i = 0; i != edges; ++i) {
    if (mapped_ones && rows.weights[i] == exact_one)
      result[weight_flags + i / 8] |= 1u << (i % 8);
    else append(result, rows.weights[i], 4);
  }
  const auto raw_size = 9 + 4 * (rows.lengths.size() + 2 * edges);
  return result.size() < raw_size ? result : encode(rows, false);
}

inline Rows decode(const Bytes& bytes) {
  View view{bytes};
  const auto vertices = view.take(4);
  const auto edges = view.take(4);
  const auto codec = view.take(1);
  check(vertices && vertices <= max_rows && edges <= max_edges && codec <= 1,
        "invalid frame controls");
  Rows rows;
  if (!codec) {
    rows.lengths.resize(vertices);
    rows.ids.resize(edges);
    rows.weights.resize(edges);
    for (auto* span : {&rows.lengths, &rows.ids, &rows.weights})
      for (auto& value : *span) value = view.take(4);
  } else {
    rows.lengths = unpack(view, vertices);
    const auto flags = view.pos;
    for (Word i = 0; i != (vertices + 7) / 8; ++i) view.take(1);
    rows.ids = unpack(view, edges);
    rows.weights.resize(edges);
    validate(rows);
    Word first = 0;
    for (Word row = 0; row != vertices; ++row) {
      const auto last = first + rows.lengths[row];
      if ((bytes[flags + row / 8] >> (row % 8)) & 1u) {
        for (auto i = first + 1; i < last; ++i) {
          const auto sum = std::uint64_t{rows.ids[i]} + rows.ids[i - 1];
          check(sum <= UINT32_MAX, "target delta overflow");
          rows.ids[i] = static_cast<Word>(sum);
        }
      }
      first = last;
    }
    const auto mapped_ones = view.take(1);
    check(mapped_ones <= 1, "invalid exact-one mask");
    const auto weights = view.pos;
    if (mapped_ones)
      for (Word i = 0; i != (edges + 7) / 8; ++i) view.take(1);
    for (Word i = 0; i != edges; ++i)
      rows.weights[i] = mapped_ones && ((bytes[weights + i / 8] >> (i % 8)) & 1u)
        ? exact_one : view.take(4);
  }
  check(view.pos == bytes.size(), "extra frame data");
  validate(rows);
  return rows;
}
}  // namespace fer_spectral
#endif
