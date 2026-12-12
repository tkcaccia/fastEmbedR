/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace metal_umap_delta {

inline std::size_t table_size(std::size_t edges) {
  if (edges == 0 || edges > std::numeric_limits<std::size_t>::max() / 8 ||
      edges > std::numeric_limits<std::uint32_t>::max() / 2) {
    throw std::invalid_argument("Invalid Metal UMAP edge batch capacity.");
  }
  std::size_t size = 1;
  while (size < 4 * edges) size *= 2;
  return size;
}

using SlotPair = std::array<std::uint32_t, 2>;
static_assert(sizeof(SlotPair) == 8, "Metal slot-pair storage must be uint2.");

inline std::uint64_t label_bytes(std::uint64_t edges) {
  return edges * sizeof(SlotPair);
}

inline std::uint64_t delta_bytes(std::uint64_t vertices,
                                 std::uint64_t edges, int dimensions) {
  return std::min(vertices, 2 * edges) * dimensions * sizeof(std::uint32_t);
}

inline std::uint64_t workspace_bytes(std::size_t edges, std::size_t width) {
  return static_cast<std::uint64_t>(table_size(edges)) *
    (width + sizeof(std::uint32_t));
}

// The shader accumulates both edge ends in these slots. Negative vertices
// are read only, so they do not need slots.
template <class Id>
class Slots {
 public:
  std::size_t assign(const Id* heads, const Id* tails, std::size_t count,
                     SlotPair* output) {
    const auto size = table_size(count);
    if (keys_.size() < size) {
      std::vector<Id>().swap(keys_);
      std::vector<std::uint32_t>().swap(labels_);
      keys_.resize(size);
      labels_.resize(size);
    }
    std::fill_n(labels_.begin(), size, unused);
    const auto mask = size - 1;
    distinct_ = 0;
    for (std::size_t i = 0; i < count; ++i) {
      output[i] = {slot(heads[i], mask), slot(tails[i], mask)};
    }
    return distinct_;
  }

 private:
  static constexpr auto unused = std::numeric_limits<std::uint32_t>::max();

  std::uint32_t slot(Id id, std::size_t mask) {
    auto key = static_cast<std::uint64_t>(id);
    key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
    key ^= key >> 31;
    for (auto i = static_cast<std::size_t>(key) & mask;; i = (i + 1) & mask) {
      auto& label = labels_[i];
      if (label == unused) {
        keys_[i] = id;
        label = distinct_++;
        return label;
      }
      if (keys_[i] == id) return label;
    }
  }

  std::vector<Id> keys_;
  std::vector<std::uint32_t> labels_;
  std::uint32_t distinct_ = 0;
};

}  // namespace metal_umap_delta
