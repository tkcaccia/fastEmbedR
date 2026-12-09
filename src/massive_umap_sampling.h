/*
 * SPDX-FileCopyrightText: 2026 Stefano Cacciatore
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <algorithm>
#include <cmath>

inline double massive_umap_period(float maximum, float weight) {
  return maximum / std::max(static_cast<double>(weight), 1e-6);
}

inline bool massive_umap_due(int epoch, double period) {
  if (epoch < 1) return false;
  return std::floor(epoch / period) > std::floor((epoch - 1) / period);
}

inline int massive_umap_negative_count(int epoch, double period, int rate) {
  if (rate == 0) return 0;
  const double sample_index = std::floor(epoch / period);
  const int previous_epoch = sample_index <= 1.0 ? 0 :
    static_cast<int>(std::ceil((sample_index - 1.0) * period));
  const double negative_period = period / rate;
  const double due = std::max(0.0,
    std::floor(epoch / negative_period - 1.0));
  const double previous = previous_epoch == 0 ? 0.0 :
    std::max(0.0, std::floor(previous_epoch / negative_period - 1.0));
  return static_cast<int>(std::max(0.0, due - previous));
}
