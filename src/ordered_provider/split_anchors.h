#ifndef FER_SPECTRAL_SPLIT_ANCHORS_H
#define FER_SPECTRAL_SPLIT_ANCHORS_H

#include "ordered_block.h"

namespace fer_spectral {

inline bool flag(const Bytes& bytes, std::size_t start, Word item) {
  return ((bytes[start + item / 8] >> (item % 8)) & 1u) != 0;
}

inline void set_flag(Bytes& bytes, std::size_t start, Word item) {
  bytes[start + item / 8] |= 1u << (item % 8);
}

inline Bytes split_encode(const Rows& rows, bool compact) {
  if (!compact) return encode(rows, false);
  const Word edges = validate(rows);
  const auto n = static_cast<Word>(rows.lengths.size());
  Bytes result;
  append(result, n, 4);
  append(result, edges, 4);
  append(result, 2, 1);
  pack(result, rows.lengths);
  const auto row_flags = result.size();
  result.resize(row_flags + (n + 7) / 8, 0);
  Words anchors, gaps;
  anchors.reserve(n);
  gaps.reserve(edges);
  Word first = 0;
  for (Word row = 0; row != n; ++row) {
    const auto last = first + rows.lengths[row];
    if (first < last && std::is_sorted(rows.ids.begin() + first,
                                      rows.ids.begin() + last)) {
      set_flag(result,row_flags,row);
      anchors.push_back(rows.ids[first]);
      for (auto i = first + 1; i < last; ++i)
        gaps.push_back(rows.ids[i] - rows.ids[i - 1]);
    } else {
      gaps.insert(gaps.end(), rows.ids.begin() + first, rows.ids.begin() + last);
    }
    first = last;
  }
  pack(result, anchors);
  pack(result, gaps);
  Words literal;
  literal.reserve(edges);
  const auto ones = result.size();
  result.resize(ones + (edges + 7) / 8, 0);
  for (Word i = 0; i != edges; ++i) {
    if (rows.weights[i] == exact_one) set_flag(result, ones, i);
    else literal.push_back(rows.weights[i]);
  }
  for (std::size_t slot = 0; slot < literal.size(); slot += group_size) {
    const auto end = std::min(literal.size(), slot + group_size);
    const auto base = *std::min_element(literal.begin()+slot,literal.begin()+end);
    append(result,base,4);
    for (auto i = slot; i != end; ++i) literal[i] -= base;
  }
  pack(result, literal);
  const auto size = 9 + 4 * (n + 2 * edges);
  return result.size() < size ? result : encode(rows, false);
}

inline Rows split_decode(const Bytes& bytes) {
  if (bytes.size() < 9 || bytes[8] != 2) return decode(bytes);
  View view{bytes};
  const auto n = view.take(4);
  const auto edges = view.take(4);
  view.take(1);
  check(n && n <= max_rows && edges <= max_edges, "invalid split frame controls");
  Rows rows;
  rows.lengths = unpack(view,n);
  rows.ids.resize(edges);
  rows.weights.resize(edges);
  validate(rows);
  const auto rows_at = view.pos;
  for (Word i = 0; i != (n+7)/8; ++i) view.take(1);
  Word restarts = 0;
  for (Word row = 0; row != n; ++row) {
    if (!flag(bytes,rows_at,row)) continue;
    check(rows.lengths[row] > 0,"successful restart for empty row");
    ++restarts;
  }
  check(restarts <= edges, "too many restart anchors");
  const auto anchors = unpack(view,restarts);
  const auto gaps = unpack(view,edges-restarts);
  Word first = 0, anchor = 0, word = 0;
  for (Word row = 0; row != n; ++row) {
    const auto last = first + rows.lengths[row];
    if (flag(bytes,rows_at,row)) {
      rows.ids[first++] = anchors[anchor++];
      for (; first < last; ++first) {
        const auto next = std::uint64_t{rows.ids[first-1]} + gaps[word++];
        check(next <= UINT32_MAX,"target delta overflow");
        rows.ids[first] = static_cast<Word>(next);
      }
    } else {
      for (; first < last; ++first) rows.ids[first] = gaps[word++];
    }
  }
  const auto ones = view.pos;
  for (Word i = 0; i != (edges+7)/8; ++i) view.take(1);
  Word raw = 0;
  for (Word i = 0; i != edges; ++i) raw += !flag(bytes,ones,i);
  Words base((raw+group_size-1)/group_size);
  for (auto& value : base) value = view.take(4);
  const auto literal = unpack(view,raw);
  word = 0;
  for (Word i = 0; i != edges; ++i) {
    if (flag(bytes,ones,i)) {
      rows.weights[i] = exact_one;
    } else {
      const auto next = std::uint64_t{base[word/group_size]} + literal[word];
      check(next <= UINT32_MAX,"weight delta overflow");
      rows.weights[i] = static_cast<Word>(next);
      ++word;
    }
  }
  check(view.pos == bytes.size(),"extra split frame data");
  return rows;
}
}  // namespace fer_spectral
#endif
