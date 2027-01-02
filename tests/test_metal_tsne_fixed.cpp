#include "../src/metal_tsne_fixed.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

namespace {
using uint = std::uint32_t;
using std::ldexp;

uint clz(uint x) {
  uint n = 0;
  while (x && (x >> 31) == 0u) {
    ++n;
    x <<= 1;
  }
  return n;
}

#define HOST_CODE(...) __VA_ARGS__
FASTEMBEDR_TSNE_FIXED_FLOAT(HOST_CODE)
#undef HOST_CODE

bool check(std::int64_t value) {
  const auto bits = static_cast<std::uint64_t>(value);
  const float expected = static_cast<float>(value);
  const float observed = tsne_fixed_float(uint(bits >> 32), uint(bits));
  if (std::memcmp(&observed, &expected, sizeof(float)) == 0) return true;
  std::fprintf(stderr, "Mismatch at %lld: %.9g versus %.9g\n",
               static_cast<long long>(value), observed, expected);
  return false;
}
}  // namespace

int main() {
  using Int = std::int64_t;
  static_assert(std::numeric_limits<float>::digits == 24);
  if (!check(0) || !check(std::numeric_limits<Int>::min()) ||
      !check(std::numeric_limits<Int>::max())) return 1;
  for (int bit = 0; bit <= 62; ++bit) {
    const Int base = Int{1} << bit;
    for (Int value = base - 1; value <= base + 1; ++value) {
      if (!check(value) || !check(-value)) return 2;
    }
    if (bit < 24) continue;
    const Int spacing = Int{1} << (bit - 23);
    for (Int i : {0, 1, 2, 3, 0x7ffffe, 0x7fffff}) {
      const Int tie = base + i * spacing + spacing / 2;
      for (Int value = tie - 1; value <= tie + 1; ++value) {
        if (!check(value) || !check(-value)) return 3;
      }
    }
  }
  std::mt19937_64 rng(27);
  for (int i = 0; i < 1000000; ++i) {
    const auto value = static_cast<Int>(rng() >> 1);
    if (!check(value) || !check(-value)) return 4;
  }
}
