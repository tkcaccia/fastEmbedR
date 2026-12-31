// Check the bisection screen against an exact search, including ties,
// underflow, the stopping tolerance and the fixed-grid boundaries.
#include "../src/umap_membership.h"
#include <cassert>
#include <random>
#include <vector>

int main() {
  std::mt19937 gen(2026);
  std::uniform_real_distribution<float> random(0.f, 1.f);
  for (int k : {8, 10, 30, 90, 256, 2048}) {
    std::vector<float> d(k);
    for (int trial = 0; trial < 1024; ++trial) {
      const float rho = std::ldexp(1.f, (trial % 120) - 60);
      for (int i = 0; i < k; ++i)
        d[i] = trial % 23 == 0 ? rho : rho * (1.f + random(gen));
      d[0] = rho;
      if (trial % 7 == 0) d[1] = 0.f;
      if (trial % 11 == 0) d[2] = std::numeric_limits<float>::max();
      const auto screened = umap_membership_sigma<true>(d.data(), k, rho);
      const auto exact = umap_membership_sigma<false>(d.data(), k, rho);
      assert(!screened || screened == exact);
      const auto sum = umap_screen_sum(d.data(), k, rho, 1. / rho);
      const auto control = umap_exact_sum(d.data(), k, rho, rho);
      assert(std::abs(sum - control) < 4.e-11 * k);
    }
  }
  for (int i = 0; i <= 2048; ++i) {
    const float x = std::nextafter(i / 64.f, 0.f);
    assert(std::abs(umap_screen_sum(&x, 1, 0., 1.) -
                    std::exp(-double(x))) < 4.e-11);
  }
}
