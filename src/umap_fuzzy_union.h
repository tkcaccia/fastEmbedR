// SPDX-FileCopyrightText: 2026 Stefano Cacciatore
// SPDX-License-Identifier: MIT
#pragma once

// An edge with unit membership is due at the first active epoch. Rounding
// (1 + b) - b down by a single ulp would postpone that edge by one epoch.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float umap_fuzzy_union(float a, float b) {
  if (a == 1.0f || b == 1.0f) return 1.0f;
#ifdef __CUDA_ARCH__
  return __fsub_rn(__fadd_rn(a, b), __fmul_rn(a, b));
#else
  return a + b - a * b;
#endif
}
