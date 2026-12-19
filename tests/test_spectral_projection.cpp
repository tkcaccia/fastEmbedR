// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#include "spectral_projection.h"
#include "massive_umap_metal.h"
#include <cmath>
#include <random>
#include <stdexcept>

int main() {
  const auto window = fastembedr_metal_spectral_window;
  if (window(1500, 31, 3000, 1e7, 1e7) != 1500 ||
      window(1500, 31, 3000, 1e7, -1) >= 1500 ||
      window(1500, 31, 3000, 1e7, -1) < 31 ||
      window(1500, 31, 3000, 16 * 30, 1e7) != 0 ||
      window(1500, 1500, 3000, 1e7, -1) != 0 ||
      window(1500, 31, 512, 1e7, 1e7) != 512)
    throw std::runtime_error("Invalid Metal spectral window.");
  constexpr int n = 131075;
  std::mt19937 rng(437);
  std::normal_distribution<double> normal;
  for (const int width : {8, 9}) {
    std::vector<double> data(n * width);
    for (double& a : data) a = normal(rng);
    const auto test = [&](int workers) {
      auto q = data;
      SpectralProjection pool(n, workers);
      if (pool.workers() != workers || pool.scratch() > 144 * 1024)
        throw std::runtime_error("Incorrect worker or memory bound.");
      SpectralProjection::Pass pass;
      const auto unit = [&](int) { return 1 / std::sqrt(double(n)); };
      double norm = pool.project(pass, q, width, 0, width, unit, unit);
      for (int j = 0; j < width; ++j) {
        const auto col = [&](int r) -> double& { return q[r * width + j]; };
        const double scale = 1 / std::sqrt(norm);
        if (j + 1 == width) pool.scale(col, scale);
        else norm = pool.project(pass, q, width, j + 1, width,
          [&](int row) { return col(row) *= scale; }, col);
      }
      return q;
    };
    const auto q = test(1);
    if (q != test(4)) throw std::runtime_error("Worker-dependent basis.");
    for (int i = 0; i < width; ++i) {
      for (int j = -1; j <= i; ++j) {
        double dot = 0;
        for (int r = 0; r < n; ++r) {
          const auto* p = q.data() + r * width;
          dot += p[i] * (j < 0 ? 1 / std::sqrt(double(n)) : p[j]);
        }
        if (!(std::abs(dot - double(i == j)) < 1e-11))
          throw std::runtime_error("Non-orthogonal basis.");
      }
    }
  }
}
