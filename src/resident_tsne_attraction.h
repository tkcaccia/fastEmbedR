#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "tsne_compact_ids.h"

template <int Dimensions, typename Id>
inline void resident_tsne_attraction_row(const float* coordinates,
    float* gradient, std::size_t row, const Id* outgoing, const Id* out_end,
    const Id* incoming, const Id* in_end, float weight, float mutual_weight) {
  const auto from = row * Dimensions;
  std::array<float, Dimensions> origin, force;
  for (int axis = 0; axis < Dimensions; ++axis) {
    origin[axis] = coordinates[from + axis];
    force[axis] = gradient[from + axis];
  }
  constexpr int lookahead = 16;
  std::array<std::size_t, lookahead> destination;
  std::array<float, lookahead> strength;
  while (outgoing != out_end || incoming != in_end) {
    int count = 0;
    do {
      const auto target = incoming == in_end ||
          (outgoing != out_end && *outgoing < *incoming) ?
        *outgoing : *incoming;
      const auto forward = outgoing != out_end && *outgoing == target;
      const auto reverse = incoming != in_end && *incoming == target;
      outgoing += forward;
      incoming += reverse;
      const auto to = static_cast<std::size_t>(target - 1) * Dimensions;
#if defined(__GNUC__) || defined(__clang__)
      __builtin_prefetch(coordinates + to, 0, 0);
#endif
      destination[count] = to;
      strength[count++] = forward && reverse ? mutual_weight : weight;
    } while (count < lookahead &&
             (outgoing != out_end || incoming != in_end));
    for (int entry = 0; entry < count; ++entry) {
      std::array<float, Dimensions> difference;
      float squared = 0.0f;
      for (int axis = 0; axis < Dimensions; ++axis) {
        difference[axis] = origin[axis] -
          coordinates[destination[entry] + axis];
        squared += difference[axis] * difference[axis];
      }
      const float factor = strength[entry] / (1.0f + squared);
      for (int axis = 0; axis < Dimensions; ++axis)
        force[axis] += factor * difference[axis];
    }
  }
  for (int axis = 0; axis < Dimensions; ++axis)
    gradient[from + axis] = force[axis];
}


template <typename Id>
bool resident_tsne_prefetch_worthwhile(std::uint64_t rows, int dims,
    const Id* outgoing, const Id* incoming, const std::uint64_t* offsets) {
  constexpr std::uint64_t minimum_layout_bytes = 64 * 1024 * 1024;
  constexpr std::uint64_t minimum_neighbor_span_bytes = 256 * 1024;
  constexpr std::uint64_t samples = 4096;
  if (rows < minimum_layout_bytes / (sizeof(float) * dims)) return false;
  const auto wide_span = [dims](const Id* first, std::uint64_t count) {
    if (count < 2) return false;
    const auto trim = count / 8;
    const auto span = first[count - 1 - trim] - first[trim];
    return span > minimum_neighbor_span_bytes / (sizeof(float) * dims);
  };
  const auto step = (rows - 1) / (samples - 1);
  std::uint64_t dispersed = 0;
  for (std::uint64_t sample = 0; sample < samples; ++sample) {
    const auto row = sample * step;
    if (wide_span(outgoing + kTsneCompactDegree * row, kTsneCompactDegree) ||
        wide_span(incoming + offsets[row], offsets[row + 1] - offsets[row]))
      ++dispersed;
  }
  return 10 * dispersed >= 9 * samples;
}
