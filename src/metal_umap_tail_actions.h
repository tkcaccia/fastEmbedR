/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "massive_umap_sampling.h"

namespace exact_tail {

using Word = std::uint32_t;
using Count = std::uint64_t;

inline Word bits(float x) {
  Word result;
  std::memcpy(&result, &x, sizeof(result));
  return result;
}

inline float weight(Word x) {
  float result;
  std::memcpy(&result, &x, sizeof(result));
  return result;
}

class Actions {
  static constexpr unsigned shift = 8, page = 1u << shift;
  static constexpr Word mixed = Word{1} << 31;
  Word first_, last_;
  std::size_t groups_ = 0;
  std::vector<Word> directory_;
  std::vector<std::uint16_t> dense_;
  std::vector<std::int16_t> actions_;

  template<class Predicate>
  void boundary(const Predicate& pred, std::vector<Word>& cuts) const {
    Word lo = first_, hi = last_ + 1;
    while (lo < hi) {
      const Word mid = lo + (hi - lo) / 2;
      if (pred(weight(mid))) hi = mid;
      else lo = mid + 1;
    }
    if (lo != last_ + 1) cuts.push_back(lo);
  }

  std::vector<Word> boundaries(float max, int epochs, int rate) const {
    std::vector<Word> cuts;
    cuts.reserve(1 + (rate + 2) * epochs * epochs / 2);
    cuts.push_back(first_);
    const auto period = [&](float value) {
      return massive_umap_period(max, value);
    };
    for (int e = 1; e < epochs; ++e) {
      for (int sample = 1; sample <= e; ++sample)
        boundary([&](float value) {
          return std::floor(e / period(value)) >= sample;
        }, cuts);
      for (int neg = 1; neg <= e * rate; ++neg)
        boundary([&](float value) {
          return std::floor(e / (period(value) / rate) - 1.0) >= neg;
        }, cuts);
    }
    // A positive at ordinal k+1 makes ceil(k * period) the previous epoch.
    for (int k = 1; k < epochs - 1; ++k)
      for (int previous = k; previous <= epochs; ++previous)
        boundary([&](float value) {
          return std::ceil(k * period(value)) <= previous;
        }, cuts);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    return cuts;
  }

public:
  static bool supported(float maximum, int epochs, int rate) {
    return std::isfinite(maximum) && double(maximum) >= 1e-6 &&
      maximum <= 1.0f && epochs >= 2 && epochs <= 50 && rate >= 0 && rate <= 16;
  }

  Actions(float maximum, int epochs, int rate, Count budget) {
    if (!supported(maximum, epochs, rate))
      throw std::invalid_argument("Unsupported exact UMAP tail lookup shape");
    first_ = bits(maximum / epochs);
    last_ = bits(maximum);
    const auto cuts = boundaries(maximum, epochs, rate);
    groups_ = cuts.size();
    if (groups_ > std::numeric_limits<std::uint16_t>::max())
      throw std::runtime_error("Too many UMAP tail weight groups");
    const Word sites = last_ - first_ + 1;
    const Word pages = 1 + (sites - 1) / page;
    const auto group_at = [&](Word word) -> std::size_t {
      return std::upper_bound(cuts.begin(), cuts.end(), word) -
        cuts.begin() - 1;
    };
    Word n_mixed = 0;
    for (Word p = 0; p < pages; ++p) {
      const Word from = first_ + p * page;
      const Word to = std::min(last_, from + page - 1);
      if (group_at(from) != group_at(to)) ++n_mixed;
    }
    const Count admitted = Count(pages) * sizeof(Word) +
      Count(n_mixed) * page * sizeof(std::uint16_t) +
      Count(groups_) * epochs * sizeof(std::int16_t) +
      Count(cuts.capacity()) * sizeof(Word);
    if (admitted > budget)
      throw std::runtime_error("Exact UMAP tail lookup exceeds memory cap");
    directory_.resize(pages);
    dense_.reserve(Count(n_mixed) * page);
    for (Word p = 0; p < pages; ++p) {
      const Word from = first_ + p * page;
      const Word to = std::min(last_, from + page - 1);
      const auto begin = group_at(from), end = group_at(to);
      if (begin == end) directory_[p] = static_cast<Word>(begin);
      else {
        directory_[p] = mixed | static_cast<Word>(dense_.size());
        auto group = begin;
        for (Word i = 0; i < page; ++i) {
          if (group < end && from + i == cuts[group + 1]) ++group;
          dense_.push_back(static_cast<std::uint16_t>(group));
        }
      }
    }
    actions_.resize(Count(groups_) * epochs, -1);
    for (int e = 1; e < epochs; ++e) {
      for (std::size_t group = 0; group < groups_; ++group) {
        const auto p = massive_umap_period(maximum, weight(cuts[group]));
        if (massive_umap_due(e, p))
          actions_[e * groups_ + group] =
            static_cast<std::int16_t>(massive_umap_negative_count(e, p, rate));
      }
    }
  }

  std::size_t groups() const { return groups_; }
  Count bytes() const {
    return Count(directory_.capacity()) * sizeof(Word) +
      Count(dense_.capacity()) * sizeof(std::uint16_t) +
      Count(actions_.capacity()) * sizeof(std::int16_t);
  }
  const std::int16_t* epoch_row(int epoch) const {
    return actions_.data() + epoch * groups_;
  }
  int lookup(const std::int16_t* row, float value) const {
    // The same float threshold is tested by the caller before this lookup.
    const Word offset = bits(value) - first_;
    const Word entry = directory_[offset >> shift];
    const Word g = entry & mixed ?
      dense_[(entry & ~mixed) + (offset & (page - 1))] : entry;
    return row[g];
  }
};

class NarrowRandom {
  Word rows_;
  Count reciprocal_;
public:
  explicit NarrowRandom(Count rows)
      : rows_(static_cast<Word>(rows)),
        reciprocal_(rows > 1 && rows <= INT32_MAX ?
          (Count{1} << 32) / rows : 0) {}
  bool admitted() const { return reciprocal_ != 0; }
  Word epoch_seed(int seed, int epoch) const {
    return static_cast<Word>(seed) ^ (static_cast<Word>(epoch) * 0x9e3779b9u);
  }
  Word edge_seed(Word epoch, Count ordinal) const {
    return epoch ^ static_cast<Word>((ordinal + 1u) * 0x85ebca6bu) ^
      (static_cast<Word>(ordinal >> 32) * 0x7feb352du);
  }
  Word sample(Word edge, int draw) const {
    Word x = edge ^ ((static_cast<Word>(draw) + 1) * 0xc2b2ae35u);
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    const auto q = (Count(x) * reciprocal_) >> 32;
    const Word remainder = x - q * rows_;
    return remainder >= rows_ ? remainder - rows_ : remainder;
  }
};

} // namespace exact_tail
