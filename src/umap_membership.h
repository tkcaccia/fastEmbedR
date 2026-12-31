// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT

#ifndef FASTEMBEDR_UMAP_MEMBERSHIP_H
#define FASTEMBEDR_UMAP_MEMBERSHIP_H

#include <algorithm>
#include <cmath>
#include <limits>

struct UmapMembershipScale {
  float rho;
  float sigma;
};

inline double umap_exact_sum(const float* d, int k, double rho, double sigma) {
  double sum = 0.;
  for (int j = 0; j < k; ++j) {
    if (!std::isfinite(d[j])) continue;
    sum += d[j] <= rho ? 1. : std::exp(-(d[j] - rho) / sigma);
  }
  return sum;
}

// Screen only the direction of bisection. On [0,32], exp(-x) is a table
// entry times exp(r), -1/64 <= r <= 0. The fourth-degree Taylor remainder
// is <= (1/64)^5/120 < 8e-12. The discarded tail is <= exp(-32) < 2e-14.
// The guard below also covers double rounding and summation for k <= 2048.
inline double umap_screen_sum(const float* d, int k, double rho, double inv) {
  struct Table {
    double v[2049];
    Table() {
      for (int i = 0; i <= 2048; ++i) v[i] = std::exp(-i / 64.);
    }
  };
  static const Table table;
  double sum = 0.;
  for (int j = 0; j < k; ++j) {
    const double x = std::min(32., std::max(0., (d[j] - rho) * inv));
    const int b = static_cast<int>(x * 64.);
    const double r = b / 64. - x;
    sum += table.v[b] * (1. + r * (1. + r * (.5 + r *
      (1. / 6. + r * (1. / 24.)))));
  }
  return sum;
}

template<bool Screen>
inline double umap_membership_sigma(const float* distances, int k, double rho) {
  const double target = std::log2(static_cast<double>(k));
  const double maximum = std::numeric_limits<double>::max();
  double sigma = 1.0;
  double best = sigma;
  double best_diff = maximum;
  double lo = 0.0;
  double hi = maximum;
  for (int iteration = 0; iteration < 64; ++iteration) {
    double sum = 0.0;
    const double safe_sigma = std::max(sigma, 1.0e-12);
    if constexpr (Screen) {
      sum = umap_screen_sum(distances, k, rho, 1. / safe_sigma);
      if (std::abs(sum - target) <= 1.e-5 + 4.e-11 * k) {
        // Always confirm convergence using the original calculation.
        // If a close call fails, replay to recover the exact best trial.
        sum = umap_exact_sum(distances, k, rho, safe_sigma);
        return std::abs(sum - target) < 1.e-5 ? sigma : 0.;
      }
    } else {
      sum = umap_exact_sum(distances, k, rho, safe_sigma);
      const double diff = std::abs(sum - target);
      if (diff < 1.e-5) return sigma;
      if (diff < best_diff) {
        best_diff = diff;
        best = sigma;
      }
    }
    if (sum > target) {
      hi = sigma;
      sigma = 0.5 * (lo + hi);
    } else {
      lo = sigma;
      sigma = hi == maximum ? sigma * 2.0 : 0.5 * (lo + hi);
    }
  }
  return Screen ? 0. : best;
}

inline UmapMembershipScale umap_membership_scale(
    const float* distances, int k, double global_mean) {
  double rho = std::numeric_limits<double>::infinity();
  double row_sum = 0.0;
  int row_count = 0;
  for (int j = 0; j < k; ++j) {
    const float d = distances[j];
    if (!std::isfinite(d)) continue;
    if (d >= 0.0f) {
      row_sum += static_cast<double>(d);
      ++row_count;
    }
    if (d > 0.0f && static_cast<double>(d) < rho) {
      rho = static_cast<double>(d);
    }
  }
  if (!std::isfinite(rho)) rho = 0.0;

  double best = 0.;
  if (k >= 8 && k <= 2048 && row_count == k && rho > 0.)
    best = umap_membership_sigma<true>(distances, k, rho);
  if (!best) best = umap_membership_sigma<false>(distances, k, rho);
  const double row_mean = row_count > 0 ?
    row_sum / static_cast<double>(row_count) : global_mean;
  const double floor = 1.0e-3 * (rho > 0.0 ? row_mean : global_mean);
  return {static_cast<float>(rho),
          static_cast<float>(std::max(std::max(best, floor), 1.0e-12))};
}

#endif
