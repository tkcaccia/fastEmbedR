// SPDX-License-Identifier: MIT
#ifndef FASTEMBEDR_TSNE_CUDA_INPUT_H
#define FASTEMBEDR_TSNE_CUDA_INPUT_H

#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

// Validate on the host before omitting the distance allocation. R float
// matrices store IEEE values in integer slots. Read them without aliasing.
struct TsneUniformScan {
  bool zero = false, upper = false, invalid = false;
  bool self_zero = false, self_one = false;

  template <typename Distance>
  void scan(const int* indices, const void* distances, int n, int k,
      int first, int last) {
    const auto* source = static_cast<const char*>(distances);
    for (int col = 0; col < k; ++col) {
      const auto base = static_cast<std::size_t>(col) * n;
      for (int row = first; row < last; ++row) {
        const int id = indices[base + row];
        Distance d;
        std::memcpy(&d, source + (base + row) * sizeof(d), sizeof(d));
        invalid |= id < 0 || id > n || !std::isfinite(d) || d < 0;
        zero |= id == 0;
        upper |= id == n;
        self_zero |= id == row;
        self_one |= id == row + 1;
      }
    }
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

inline std::vector<double> tsne_repulsion_rows(int n, int devices) {
  std::vector<double> rows(devices, 0.0);
  if (devices > 0) rows[0] = n;
  return rows;
}

#endif
