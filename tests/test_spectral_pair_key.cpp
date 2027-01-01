// SPDX-License-Identifier: MIT
#include "../src/spectral_pair_key.h"
#include <algorithm>
#include <cassert>
#include <random>
#include <vector>

int main() {
  using Word = SpectralPairKey::Word;
  std::mt19937 rng(42);
  for (unsigned b = 1; b <= 31; ++b) {
    const SpectralPairKey key(b);
    const unsigned max_id = (1u << b) - 1;
    const unsigned last = key.capacity() - 1;
    assert(last >= 16383 && last < (1u << 22));
    if (b == 26) assert(last == (1u << 22) - 1);
    std::vector<Word> pairs(last + 1), keys;
    struct Arc { unsigned row, column, weight; };
    std::vector<Arc> expected;
    for (unsigned i = 0; i < 1001; ++i) {
      const unsigned j = i == 1000 ? last : i;
      unsigned x = rng() & max_id;
      unsigned y = rng() & max_id;
      if (i % 5 == 0) x = max_id - 1;
      if (i % 3 == 0 || i == 1000) y = max_id;
      if (x == y) y ^= 1;
      if (x > y) std::swap(x, y);
      const unsigned weight = 0x3f800000u - i;
      pairs[j] = (Word(weight) << 32) | ((y & 65535u) << 16) |
        (x & 65535u);
      keys.push_back(key.make(x, y, 2 * j));
      keys.push_back(key.make(y, x, 2 * j + 1));
      expected.push_back({x, y, weight});
      expected.push_back({y, x, weight});
    }
    std::stable_sort(keys.begin(), keys.end(), [&](Word a, Word b) {
      return key.row(a) < key.row(b);
    });
    std::stable_sort(expected.begin(), expected.end(), [](Arc a, Arc b) {
      return a.row < b.row;
    });
    for (unsigned i = 0; i < keys.size(); ++i) {
      unsigned w;
      assert(key.row(keys[i]) == expected[i].row);
      assert(key.column(keys[i], pairs.data(), w) == expected[i].column);
      assert(w == expected[i].weight);
    }
  }
}
