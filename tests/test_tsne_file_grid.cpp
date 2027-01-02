// SPDX-License-Identifier: MIT
// Host-only audit of the same owner ranges and admission used by CUDA.
#include "../src/tsne_cuda_input.h"
#include <cassert>
#include <climits>
#include <numeric>

int main() {
  // A tight budget can keep a complete prefix without truncating a
  // single hub row. Probe >32-bit offsets without allocating a graph.
  for (auto n : {1000000001ull, 2147483647ull}) {
    for (int ranks : {2, 4, 8}) {
      const auto block = (n - 1) / ranks + 1;
      const auto start = block * (ranks - 1);
      const auto degree = [](std::uint64_t r) { return r * 60; };
      auto size = [&](std::uint64_t cap) {
        return tsne_owner_cache(start, n, cap, degree(n), degree);
      };
      assert(size(59).rows == 0 && size(60).rows == 1);
      assert(size(61).edges == 60 && size(0).edges == 0);
      assert(size(degree(n)).rows == n - start);
      assert(size(degree(n - start) - 1).edges == degree(n - start - 1));
    }
  }
  const std::uint64_t ptr[] = {0, 0, 3, 3, 9, 10000000000ull};
  auto row = [&](std::uint64_t i) { return ptr[i]; };
  assert(tsne_owner_cache(1, 5, 7, ptr[5], row).rows == 2);
  assert(tsne_owner_cache(1, 5, 15, ptr[5], row).edges == 9);
  bool invalid = false;
  try { tsne_owner_cache(1, 5, 7, 9, row); }
  catch (const std::runtime_error&) { invalid = true; }
  assert(invalid);
  for (int count : {1, 3, 5, 6, 7, 9})
    assert(!tsne_grid_payload(count, 50000000, 1024, true));
  for (int ranks : {2, 4, 8}) {
    assert(!tsne_grid_payload(ranks, 3, 1, true));
    assert(!tsne_grid_payload(ranks, 100000000, 2048, true));
    assert(!tsne_grid_payload(ranks, 0, 32, true));
    for (int grid : {32, 64, 128, 256, 512, 1024}) {
      const int block = 6 * grid * grid / ranks;
      assert(!tsne_grid_payload(ranks, block - 1, grid, true));
      assert(tsne_grid_payload(ranks, block - 1, grid));
      const auto bytes = tsne_grid_payload(ranks, block, grid, true);
      assert(bytes == 32u + 12u * grid * grid);
      assert(bytes <= 24u * grid * grid);
      // The root stores both the reduced bins and the packed result
      // inside one inactive complex plane of the 2x padded global FFT.
      assert(24u * grid * grid <= 8u * (2 * grid) * (2 * grid));
    }
    for (int n : {8193, 10000001, 50000000, 1000000000, INT_MAX}) {
      const auto rows = tsne_repulsion_rows(n, ranks, true);
      const auto single = tsne_repulsion_rows(n, ranks);
      const int block = (n - 1) / ranks + 1;
      assert(single[0] == n && rows.size() == std::size_t(ranks));
      assert(std::accumulate(rows.begin(), rows.end(), 0.0) == n);
      for (int r = 0; r < ranks; ++r) {
        assert(r == 0 || !single[r]);
        assert(rows[r] == std::min(block, n - r * block));
      }
    }
  }
}
