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

// Keep the same rounding for stored, streamed and implicit weights.
// Multiplying by a rounded reciprocal changes small 3D FFT updates.
inline void tsne_accumulate_attraction(const float* source,
    const float* target, int dims, float scaled_weight, float* gradient) {
  float difference[3]{};
  float squared = 0.0f;
  for (int axis = 0; axis < dims; ++axis) {
    difference[axis] = source[axis] - target[axis];
    squared = tsne_add_product(squared, difference[axis], difference[axis]);
  }
  const float factor = scaled_weight / (1.0f + squared);
  for (int axis = 0; axis < dims; ++axis) {
    gradient[axis] = tsne_add_product(gradient[axis], factor, difference[axis]);
  }
}

void massive_csr_attraction(const std::string& offsets_path,
                            const std::string& indices_path,
                            const std::string& weights_path,
                            std::uint64_t n, const std::string& access,
                            const std::vector<float>& y, int dims,
                            float exaggeration, int n_threads,
                            std::vector<float>& grad);

#endif
