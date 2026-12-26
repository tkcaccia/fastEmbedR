/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */

#ifndef FASTEMBEDR_MASSIVE_GRAPH_ATTRACTION_H
#define FASTEMBEDR_MASSIVE_GRAPH_ATTRACTION_H

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

// A compiler can fuse a scalar update and leave its vectorized counterpart
// unfused. Apply one rule to distances and forces across CPU graph layouts.
inline float tsne_add_product(float sum, float a, float b) {
#if defined(FP_FAST_FMAF) || defined(__FMA__) || defined(__ARM_FEATURE_FMA)
  return std::fma(a, b, sum);
#else
  return sum + a * b;
#endif
}

void massive_csr_attraction(const std::string& offsets_path,
                            const std::string& indices_path,
                            const std::string& weights_path,
                            std::uint64_t n, const std::string& access,
                            const std::vector<float>& y, int dims,
                            float exaggeration, int n_threads,
                            std::vector<float>& grad);

#endif
