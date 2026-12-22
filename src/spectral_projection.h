// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <vector>
#include <stdexcept>
#include "parallel_executor.h"

// Reuse the same workers across all power iterations. Partition the
// row-major basis by row count alone so changing workers never changes
// the reduction tree. Rank repair and the random generator stay serial.
class SpectralProjection {
  using Row = std::uint64_t;
  using Sums = std::array<double, 9>;
  const Row rows, span;
  std::vector<Sums> partial;
  ParallelExecutor pool;

  template <class F>
  void each(F fn) {
    auto run = [&](Row begin, Row end, int) {
      for (auto i = begin; i < end; ++i) {
        const Row first = i * span;
        fn(first, std::min(rows, first + span), partial[i]);
      }
    };
    pool.run(partial.size(), workers(), run);
  }

  double sum(int col) const {
    double total = 0, error = 0;
    for (const auto& terms : partial) {
      const double v = terms[col] - error;
      const double next = total + v;
      error = (next - total) - v;
      total = next;
    }
    return total;
  }

 public:
  struct Pass {
    Sums dots{};
    int next = 0;
  };

  static int worker_limit(Row n, int requested) {
    return std::min<Row>({Row(requested), 16, 1 + (n - 1) / 32768});
  }

  SpectralProjection(Row n, int requested)
      : rows(n), span(std::max<Row>(8192, 1 + (n - 1) / 2048)),
        partial(1 + (n - 1) / span),
        pool(worker_limit(n, requested)) {}

  int workers() const { return pool.max_threads(); }
  Row scratch() const { return partial.size() * sizeof(Sums); }

  // Metal consumes row-major floats. Reuse these workers for both copies,
  // keeping the float-to-double conversion and validation off the R thread.
  template <typename Input, typename Output>
  void transfer(const Input* from, Output* to, int block) {
    each([&](Row begin, Row end, Sums&) {
      for (auto i = begin * block; i < end * block; ++i) {
        to[i] = static_cast<Output>(from[i]);
        if (!std::isfinite(to[i]))
          throw std::runtime_error("Invalid Metal spectral basis.");
      }
    });
  }

  // A private Metal buffer can be populated by disjoint readers. Reuse
  // the projection team and keep the row-sorted source order intact.
  template <class Graph>
  void decode(const std::vector<Graph*>& readers, Row edges,
              void* ids, void* bits) {
    auto fill = [&](Row begin, Row end, int lane) {
      readers[lane]->read_edges(begin, end - begin,
        static_cast<unsigned char*>(ids) + 4 * begin,
        static_cast<unsigned char*>(bits) + 4 * begin);
    };
    const int count = std::min<int>(workers(), readers.size());
    pool.run(edges, count, fill);
  }

  template <class Normalize, class Reference>
  double project(Pass& pass, std::vector<double>& basis, int block,
                 int first, int last,
                 Normalize normalized, Reference reference) {
    // The preceding projection also accumulated the dot products with
    // its updated, unscaled pivot. A rank-repair pass breaks this chain.
    auto& dots = pass.dots;
    auto& next = pass.next;
    const bool reuse = first && first == next && last == block;
    if (!reuse) {
      each([&](Row begin, Row end, Sums& out) {
        Sums terms{};
        for (Row row = begin; row < end; ++row) {
          const double d = normalized(row);
          const auto* p = basis.data() + row * block;
          for (int j = first; j < last; ++j) terms[j] += p[j] * d;
        }
        out = terms;
      });
      for (int j = first; j < last; ++j) dots[j] = sum(j);
    }
    each([&](Row begin, Row end, Sums& out) {
      Sums terms{};
      for (Row row = begin; row < end; ++row) {
        const double d = reuse ? normalized(row) : reference(row);
        auto* p = basis.data() + row * block;
        for (int j = first; j < last; ++j) p[j] -= dots[j] * d;
        for (int j = first; j < last; ++j) terms[j] += p[first] * p[j];
      }
      out = terms;
    });
    const double norm = sum(first);
    next = last == block && first + 1 < block ? first + 1 : 0;
    if (next && norm > 0) {
      const double scale = 1. / std::sqrt(norm);
      for (int j = next; j < last; ++j) dots[j] = sum(j) * scale;
    }
    return norm;
  }

  template <class Entry>
  void scale(Entry entry, double factor) {
    each([&](Row begin, Row end, Sums&) {
      for (Row row = begin; row < end; ++row) entry(row) *= factor;
    });
  }
};
