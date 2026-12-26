#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "massive_graph_attraction.h"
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
        squared = tsne_add_product(squared, difference[axis], difference[axis]);
      }
      const float factor = strength[entry] / (1.0f + squared);
      for (int axis = 0; axis < Dimensions; ++axis)
        force[axis] = tsne_add_product(force[axis], factor, difference[axis]);
    }
  }
  for (int axis = 0; axis < Dimensions; ++axis)
    gradient[from + axis] = force[axis];
}


constexpr std::uint64_t tsne_prefetch_layout_bytes = 64 * 1024 * 1024;

// Restrict the tagged representation to small 2D layouts with sufficient
// reuse. This also leaves dispersed and locally ordered large graphs alone.
inline bool resident_tsne_can_premerge(std::uint64_t rows, int dims,
    std::uint64_t width, int remaining) {
  return dims == 2 && width == 4 && remaining >= 64 &&
    rows > kTsneCompactDegree && rows <= INT32_MAX &&
    rows < tsne_prefetch_layout_bytes / (2 * sizeof(float));
}

template <typename Id>
bool resident_tsne_prefetch_worthwhile(std::uint64_t rows, int dims,
    const Id* outgoing, const Id* incoming, const std::uint64_t* offsets) {
  constexpr std::uint64_t minimum_neighbor_span_bytes = 256 * 1024;
  constexpr std::uint64_t samples = 4096;
  if (rows < tsne_prefetch_layout_bytes / (sizeof(float) * dims))
    return false;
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

// Store each merged row in its two original spans. At most k outgoing
// entries need a temporary copy. Each write to the incoming span follows
// the matching read, even for a hub with many incoming edges.
constexpr std::uint32_t tsne_mutual_bit = std::uint32_t{1} << 31;

inline void tsne_merge_resident_ids(std::uint32_t* out,
    std::uint32_t* incoming, std::uint32_t* end) {
  std::array<std::uint32_t, kTsneCompactDegree> saved;
  std::copy_n(out, saved.size(), saved.begin());
  auto next = saved.begin();
  auto read = incoming;
  auto tail = incoming;
  auto limit = out + saved.size();
  while (next != saved.end() || read != end) {
    const auto id = read == end ||
        (next != saved.end() && *next < *read) ? *next : *read;
    const bool forward = next != saved.end() && *next == id;
    const bool reverse = read != end && *read == id;
    next += forward;
    read += reverse;
    const auto tagged = id | (forward && reverse ? tsne_mutual_bit : 0u);
    if (out != limit) *out++ = tagged;
    else *tail++ = tagged;
  }
  if (tail != end) *tail = 0;
}

inline void tsne_tagged_attraction(const float* y, float* grad,
    const std::uint32_t* out, const std::uint32_t* tail,
    const std::uint32_t* end, std::size_t row, float mass) {
  constexpr int D = 2;
  const auto from = row * D;
  std::array<float, D> sum;
  std::copy_n(grad + from, D, sum.begin());
  const auto add = [&](std::uint32_t id) {
    const auto to = std::size_t((id & ~tsne_mutual_bit) - 1u) * D;
    std::array<float, D> delta;
    float squared = 0.0f;
    for (int axis = 0; axis < D; ++axis) {
      delta[axis] = y[from + axis] - y[to + axis];
      squared = tsne_add_product(squared, delta[axis], delta[axis]);
    }
    const float weight = (id & tsne_mutual_bit) ? 2 * mass : mass;
    const float factor = weight / (1.0f + squared);
    for (int axis = 0; axis < D; ++axis)
      sum[axis] = tsne_add_product(sum[axis], factor, delta[axis]);
  };
  for (int i = 0; i < kTsneCompactDegree; ++i) add(out[i]);
  while (tail != end && *tail) add(*tail++);
  std::copy_n(sum.begin(), D, grad + from);
}
