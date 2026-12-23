// In-memory graph cache for validated, uniform, symmetric rank-30 CSR.
// Coalesced rows already exist. Do not construct another transpose.
#pragma once
#include <algorithm>
#include <Rcpp.h>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include "resident_tsne_attraction.h"

namespace tsne_cached {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr U64 degree = kTsneCompactDegree;
constexpr U64 block = 65536;
inline void check(bool ok) {
  if (!ok) throw std::invalid_argument("Invalid uniform CSR cache");
}

template<class T>
void read(std::ifstream& f, T* p, U64 n) {
  f.read(reinterpret_cast<char*>(p), sizeof(T) * n);
  check(bool(f));
}

class Cache {
 public:
  Cache(const std::string& offsets_path, const std::string& indices_path,
        const std::string& weights_path, U64 n, int dims, int remaining) {
    check(resident_tsne_can_premerge(n, dims, sizeof(U32), remaining));
    const U64 m = std::filesystem::file_size(indices_path) / sizeof(U32);
    check(m >= degree * n && m <= 2 * degree * n);
    auto open = [](const std::string& name, U64 bytes) {
      check(std::filesystem::file_size(name) == bytes);
      return std::ifstream(name, std::ios::binary);
    };
    auto off = open(offsets_path, 8 * (n + 1));
    auto ids = open(indices_path, 4 * m);
    auto wt = open(weights_path, 4 * m);
    offsets.resize(n + 1);
    read(off, offsets.data(), n + 1);
    check(offsets.front() == 0 && offsets.back() == m);
    for (U64 i = 0; i < n; ++i) {
      check(offsets[i] <= m && offsets[i + 1] >= offsets[i] + degree &&
            offsets[i + 1] <= offsets[i] + n - 1 && offsets[i + 1] <= m);
    }
    unit = static_cast<float>(0.5 / double(n * degree));
    tags.resize(m);
    std::vector<float> weights(block);
    U64 row = 0, count = 0;
    U32 last = 0;
    for (U64 start = 0; start < m;) {
      const auto len = std::min(block, m - start);
      read(ids, tags.data() + start, len);
      read(wt, weights.data(), len);
      for (U64 j = 0; j < len; ++j) {
        const auto pos = start + j;
        if (pos == offsets[row + 1]) { ++row; last = 0; }
        auto& id = tags[pos];
        check(id > last && id <= n && id != row + 1);
        last = id;
        if (weights[j] == 2 * unit) { id |= tsne_mutual_bit; ++count; }
        else check(weights[j] == unit);
      }
      start += len;
      Rcpp::checkUserInterrupt();
    }
    check(m + count == 2 * n * degree);
  }

  void row(const float* y, float* g, float ex, U64 i) const {
    const auto* first = tags.data() + offsets[i];
    const auto* end = tags.data() + offsets[i + 1];
    tsne_tagged_attraction(y, g, first, first + degree, end, i, ex * unit);
  }

 private:
  std::vector<U64> offsets;
  std::vector<U32> tags;
  float unit = 0;
};
}
