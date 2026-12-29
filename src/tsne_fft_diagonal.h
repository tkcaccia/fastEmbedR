/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

// Depositing and sampling a point with bilinear weights gives a self
// interaction smaller than one. Restore the missing mass before the common
// subtraction of n. The two stencil draws differ on an axis with probability
// 2t(1-t), and their squared separation is 0, h^2 or 2h^2.
struct TsneFftDiagonal {
  double side, corner;

#ifdef __CUDACC__
  __host__ __device__
#endif
  explicit TsneFftDiagonal(double h)
      : side(h * h / (1.0 + h * h)),
        corner(2.0 * h * h / (1.0 + 2.0 * h * h)) {}

#ifdef __CUDACC__
  __host__ __device__
#endif
  double deficit(float x, float y) const {
    // Coordinates have already been clamped to the nonnegative grid.
    const double tx = x - static_cast<int>(x);
    const double ty = y - static_cast<int>(y);
    const double a = 2.0 * tx * (1.0 - tx);
    const double b = 2.0 * ty * (1.0 - ty);
    return (a + b - 2.0 * a * b) * side + a * b * corner;
  }
};
