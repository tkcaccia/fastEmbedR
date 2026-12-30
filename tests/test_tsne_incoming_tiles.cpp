// SPDX-License-Identifier: MIT
// Host-only test of the schedule used by the NCCL exchange.
#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <vector>
#include "../src/tsne_incoming_shards.cuh"

static void check(int n, int ranks, int k = 30) {
  const int block = (n - 1) / ranks + 1;
  std::vector<std::size_t> next(ranks);
  const auto common = std::size_t(n - (ranks - 1) * block) * k;
  std::size_t gathers = 0, tails = 0;
  auto visit = [&](int first, int senders, std::size_t p, int size) {
    assert(size > 0 && std::size_t(size) <= 2ull * (common / k));
    assert(std::size_t(size) * senders <= 2ull * n);
    if (p < common) {
      assert(first == 0 && senders == ranks && p + size <= common);
      ++gathers;
    } else {
      assert(senders == 1 && first >= 0 && first < ranks - 1);
      ++tails;
    }
    for (int r = first; r < first + senders; ++r) {
      const int rows = std::min(block, n - r * block);
      assert(p == next[r] && p + size <= std::size_t(rows) * k);
      const TsneIncomingSpan span{r * block, 1, unsigned(rows),
                                  unsigned(p % rows)};
      auto check_id = [&](unsigned q) {
        assert(span.source(q) == r * block + int((p + q) % rows));
      };
      if (n < 1000) {
        for (int q = 0; q < size; ++q) check_id(q);
      } else {
        check_id(0);
        check_id(size - 1);
        for (unsigned q = rows - span.start; q < unsigned(size);
             q += rows) {
          check_id(q - 1);
          check_id(q);
        }
      }
      next[r] += size;
    }
    return 0;
  };
  assert(!tsne_incoming_tiles(n, ranks, block, k, visit));
  assert(gathers == std::size_t((k + 1) / 2));
  assert((tails > 0) == (n % ranks != 0));
  for (int r = 0; r < ranks; ++r)
    assert(next[r] == std::size_t(std::min(block, n - r * block)) * k);
}

int main() {
  static_assert(tsne_pair_cursor(1500000000ull, 750395093ull));
  static_assert(tsne_pair_cursor(3000000000ull, 1294967295ull));
  static_assert(!tsne_pair_cursor(3000000000ull, 1294967296ull));
  static_assert(!tsne_pair_cursor(30000000000ull, 3750000000ull));
  static_assert(!tsne_pair_cursor(1ull << 32, 0));
  for (int ranks : {2, 4, 8}) {
    for (int gap = 0; gap < ranks; ++gap) {
      check(ranks * ranks - gap, ranks);
      check(50000000 - gap, ranks);
      check(INT_MAX - gap, ranks);
    }
    for (int n = ranks * ranks; n < 300; ++n) check(n, ranks, 31);
  }
  int calls = 0;
  assert(tsne_incoming_tiles(65, 8, 9, 30,
    [&](int, int, std::size_t, int) { return ++calls == 2; }));
  assert(calls == 2);
}
