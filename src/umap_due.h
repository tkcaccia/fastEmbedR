// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace umap_due {
using Word = std::uint64_t;
using Bits = std::uint32_t;
using Code = std::uint16_t;

inline void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

// The caller checks objective zero, 200 epochs, five negatives and a
// global maximum weight of one. No algebraic rearrangement of the divisions.
class Table {
  friend class Plan;
  static constexpr Bits low = 0x3ba3d70au;  // float(1) / 200
  static constexpr Bits one = 0x3f800000u;
  static constexpr unsigned epochs = 200, bins = 43749;
  static constexpr unsigned cuts = 3 + 199 * (7 * 100 + 1);
  static constexpr unsigned groups = ((one - low) >> 8) + 2;
  using Row = std::array<std::uint8_t, epochs>;
  std::unique_ptr<Bits[]> first{new Bits[bins]};
  std::unique_ptr<Code[]> jump{new Code[groups]};
  std::unique_ptr<std::uint8_t[]> actions{new std::uint8_t[bins * epochs]};
  std::unique_ptr<Code[]> dates{new Code[bins]()};
  std::unique_ptr<Code[]> negatives{new Code[bins]()};

  static float period(Bits bits) {
    float weight;
    std::memcpy(&weight, &bits, sizeof(weight));
    return 1.f / weight;
  }
  static int draws(float p, int e) {
    const float gap = p / 5.f;
    return int(std::floor((float(e) - gap) / gap));
  }
  static Row schedule(Bits bits) {
    Row a{};
    if (bits < low) return a;
    const float p = period(bits);
    int previous = 0;
    for (int e = 1; e < int(epochs); ++e) {
      const int now = int(std::floor(float(e) / p));
      if (now > previous) {
        const int prior = now > 1 ?
          draws(p, int(std::ceil(float(now - 1) * p))) : 0;
        const int n = draws(p, e) - prior;
        require(now == previous + 1 && n <= 10, "Invalid UMAP schedule.");
        a[e] = std::uint8_t(1 + (n > 0 ? n : 0));
      }
      previous = now;
    }
    return a;
  }
  // Find every threshold in the exact binary32 cumulative counts and
  // the previous positive date. Each predicate is monotone in weight.
  template<class Test>
  static void cut(Bits*& end, Test test) {
    if (!test(1.f)) return;
    Bits a = low, b = one;
    while (a < b) {
      const Bits m = a + (b - a) / 2;
      if (test(period(m))) b = m;
      else a = m + 1;
    }
    *end++ = a;
  }
  void build() {
    std::unique_ptr<Bits[]> buffer(new Bits[cuts]);
    auto end = buffer.get();
    *end++ = 0;
    *end++ = low;
    *end++ = one;
    for (int e = 1; e < int(epochs); ++e) {
      for (int k = 1; k <= e; ++k) {
        cut(end, [=](float p) { return std::floor(float(e) / p) >= k; });
        cut(end, [=](float p) { return std::ceil(float(k) * p) <= e; });
      }
      for (int k = 0; k <= 5 * e; ++k)
        cut(end, [=](float p) { return draws(p, e) >= k; });
    }
    std::sort(buffer.get(), end);
    end = std::unique(buffer.get(), end);
    Row previous{};
    unsigned i = 0;
    for (auto it = buffer.get(); it != end; ++it) {
      const Row a = schedule(*it);
      if (i && *it != one && a == previous) continue;
      require(i < bins, "Too many UMAP schedule intervals.");
      first[i] = *it;
      for (unsigned e = 0; e < epochs; ++e) {
        actions[e * bins + i] = a[e];
        if (a[e]) {
          ++dates[i];
          negatives[i] += Code(a[e] - 1);
        }
      }
      previous = a;
      ++i;
    }
    require(i == bins, "Unexpected UMAP schedule precision.");
    Code at = 0;
    for (Bits j = 0; j < groups; ++j) {
      while (at < bins && first[at] < low + (j << 8)) ++at;
      jump[j] = at;
    }
  }
  Code code(Bits w) const {
    require(w && w <= one, "Invalid reciprocal UMAP weight.");
    if (w < low) return 0;
    const auto j = (w - low) >> 8;
    const Code a = jump[j], b = jump[j + 1];
    if (a == b) return Code(a - 1);
    auto p = first.get();
    return Code(std::upper_bound(p + a, p + b, w) - p - 1);
  }

 public:
  Table() {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    require(std::fegetround() == FE_TONEAREST, "UMAP needs nearest rounding.");
    build();
  }
  Table(const Table&) = delete;
  Table& operator=(const Table&) = delete;

  static constexpr Word retained_bytes() {
    return sizeof(Table) + bins * (sizeof(Bits) + epochs + 2 * sizeof(Code))
      + groups * sizeof(Code) + 65536;
  }
  static constexpr Word workspace_bytes() {
    return retained_bytes() + cuts * sizeof(Bits);
  }
};

// One plan per contiguous rank slice. The table must outlive every plan.
// A callback must consume a fragment before returning. Failure invalidates
// the whole destination, including any pages emitted in previous calls.
class Plan {
  static constexpr unsigned page = 512;
  struct Bin {
    Word begin, count;
    Code code, visits;
  };
  struct Cursor {
    Word count = 0, packed = 0, begin = 0;
    Bits start = 0;
  };
  struct Sequence {
    Word n = 0, digest = 0;
    void add(Bits w) {
      require(n < UINT64_MAX, "UMAP pair count overflow.");
      ++n;
      digest = (digest ^ w) * 0x100000001b3ULL;
    }
  };
  enum class Phase { count, pack, ready, failed };
  Phase phase = Phase::count;
  const Table& table;
  Sequence counted, packed;
  Word eligible = 0, pairs = 0, events = 0, attempts = 0;
  unsigned bins = 0;
  std::unique_ptr<Cursor[]> place{new Cursor[Table::bins]};
  std::unique_ptr<Bin[]> order;
  std::unique_ptr<Word[]> pages;

  static void charge(Word& total, Word n, Word factor) {
    require(!factor || n <= (UINT64_MAX - total) / factor,
            "UMAP event count overflow.");
    total += n * factor;
  }

 public:
  explicit Plan(const Table& t) : table(t) {}
  Plan(Table&&) = delete;
  // Peak includes at most one page per nonempty interval, independent
  // of the graph size. Both estimates include 64 KiB of headroom.
  static constexpr Word retained_bytes() {
    return sizeof(Plan) + Table::bins * sizeof(Bin) + 65536;
  }
  static constexpr Word workspace_bytes() {
    return retained_bytes() +
      Table::bins * (sizeof(Cursor) + page * sizeof(Word));
  }
  Word active() const { return eligible; }
  Word size() const { return pairs; }
  Word visits() const { return events; }
  Word draws() const { return attempts; }

  void add(Bits w) {
    require(phase == Phase::count, "UMAP counts already closed.");
    const auto i = table.code(w);
    counted.add(w);
    ++place[i].count;
    if (w >= Table::low) ++eligible;
  }

  void finish() {
    require(phase == Phase::count, "UMAP counts already closed.");
    phase = Phase::failed;
    order.reset(new Bin[Table::bins]);
    for (Code k = 0; k < Table::bins; ++k) {
      const Word n = place[k].count;
      if (!n || !table.dates[k]) continue;
      order[bins++] = {0, n, k, table.dates[k]};
      charge(events, n, table.dates[k]);
      charge(attempts, n, table.negatives[k]);
    }
    std::sort(order.get(), order.get() + bins, [](Bin a, Bin b) {
      return a.visits == b.visits ? a.code > b.code : a.visits > b.visits;
    });
    Bits words = 0;
    for (unsigned i = 0; i < bins; ++i) {
      Bin& b = order[i];
      b.begin = pairs;
      pairs += b.count;
      place[b.code].start = words;
      place[b.code].begin = b.begin;
      words += Bits(b.count < page ? b.count : page);
    }
    if (words) pages.reset(new Word[words]);
    phase = Phase::pack;
  }

  template<class Emit>
  void pack(Bits w, Word xy, Emit&& emit) {
    require(phase == Phase::pack && packed.n < counted.n,
            "Unexpected UMAP packing input.");
    require(Bits(xy) < (xy >> 32) && (xy >> 32) <= INT32_MAX,
            "Invalid global UMAP pair.");
    const auto k = table.code(w);
    auto& c = place[k];
    require(c.packed < c.count, "UMAP interval overrun.");
    packed.add(w);
    const auto slot = c.packed++ % page;
    if (!table.dates[k]) return;
    pages[c.start + slot] = xy;
    if (slot + 1 == page) {
      phase = Phase::failed;
      emit(c.begin + c.packed - page, pages.get() + c.start, page);
      phase = Phase::pack;
    }
  }

  template<class Emit>
  void seal(Emit&& emit) {
    require(phase == Phase::pack, "Unexpected UMAP finalization.");
    phase = Phase::failed;
    require(counted.n == packed.n && counted.digest == packed.digest,
            "Changed UMAP weight sequence.");
    for (unsigned i = 0; i < Table::bins; ++i)
      require(place[i].packed == place[i].count, "UMAP interval mismatch.");
    for (unsigned i = 0; i < bins; ++i) {
      const auto& b = order[i];
      const auto rest = Bits(b.count % page);
      if (rest) emit(b.begin + b.count - rest,
                     pages.get() + place[b.code].start, rest);
    }
    pages.reset();
    place.reset();
    phase = Phase::ready;
  }

  template<class Callback>
  void spans(unsigned epoch, Callback&& callback) const {
    require(phase == Phase::ready && epoch < Table::epochs,
            "Invalid UMAP schedule replay.");
    for (unsigned i = 0; i < bins; ++i) {
      const auto& b = order[i];
      callback(b.begin, b.count, unsigned(table.actions[
        epoch * Table::bins + b.code]));
    }
  }
};
} // namespace umap_due
