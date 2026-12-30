// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_CUDA_INPUT_H
#define FASTEMBEDR_TSNE_CUDA_INPUT_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

// A later, coarser grouping keeps the earlier order within ties.
constexpr int tsne_vote_rounds = 15;
constexpr bool tsne_vote_sort(int completed) {
  return completed == 3 || completed == 7 || completed == tsne_vote_rounds;
}

// Validate on the host before omitting the distance allocation. R float
// matrices store IEEE values in integer slots. Read them without aliasing.
struct TsneUniformScan {
  bool zero = false, upper = false, invalid = false;
  bool self_zero = false, self_one = false;

  template <typename Distance>
  void scan(const int* indices, const void* distances, int n, int k,
      int first, int last) {
    const auto* source = static_cast<const char*>(distances);
    // Reduce independent facts, including both possible index bases.
    // Keep the accumulators local so the loop can be vectorized.
    unsigned bad = 0, low = 0, high = 0, self0 = 0, self1 = 0;
    for (int col = 0; col < k; ++col) {
      const auto base = static_cast<std::size_t>(col) * n;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(|:bad,low,high,self0,self1)
#endif
      for (int row = first; row < last; ++row) {
        const int id = indices[base + row];
        Distance d;
        std::memcpy(&d, source + (base + row) * sizeof(d), sizeof(d));
        bad |= static_cast<unsigned>(id) > static_cast<unsigned>(n);
        bad |= !std::isfinite(d);
        bad |= d < 0;
        low |= id == 0;
        high |= id == n;
        self0 |= id == row;
        self1 |= id == row + 1;
      }
    }
    invalid |= bad != 0;
    zero |= low != 0;
    upper |= high != 0;
    self_zero |= self0 != 0;
    self_one |= self1 != 0;
  }

  void merge(const TsneUniformScan& other) {
    zero |= other.zero;
    upper |= other.upper;
    invalid |= other.invalid;
    self_zero |= other.self_zero;
    self_one |= other.self_one;
  }

  bool valid() const { return !invalid && !(zero && upper); }
  int offset() const { return zero ? 0 : 1; }
  bool self_free() const { return !(zero ? self_zero : self_one); }
};

TsneUniformScan tsne_scan_neighbors(const int* ids, const void* distances,
    int n, int k, bool float_input, int requested, int& workers);

// Borrow the three one-based int columns until all upload streams finish.
// One page uses at most 384 KiB of the not-yet-populated 2D layout.
struct TsneCudaCorrections {
  const int* rows = nullptr;
  const int* ids = nullptr;
  int count = 0;

  template<class Send>
  int pages(int n, int first, int length, Send send) const {
    if (!count) return 0;
    const auto* row = std::upper_bound(rows, rows + count, first);
    const auto* end = std::upper_bound(row, rows + count, first + length);
    const int capacity = static_cast<int>(std::min<std::size_t>(
      32768, static_cast<std::size_t>(n) * 2 / 3));
    while (row != end) {
      const int size = std::min(capacity, static_cast<int>(end - row));
      const auto* id = ids + (row - rows);
      const int* columns[] = {row, id, id + count};
      if (send(columns, size)) return 1;
      row += size;
    }
    return 0;
  }
};

inline std::vector<double> tsne_repulsion_rows(int n, int devices) {
  std::vector<double> rows(devices, 0.0);
  if (devices > 0) rows[0] = n;
  return rows;
}

#endif
