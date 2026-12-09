#include "pair_id_bits.hpp"
#include "pair_attraction_geometry.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace {
template <typename Id>
struct RawTargets {
  const Id* values;
  __device__ std::uint64_t operator[](unsigned edge) const { return values[edge]; }
};

struct PackedTargets {
  const std::uint32_t* values;
  unsigned bits, shift;
  __device__ std::uint64_t operator[](unsigned edge) const {
    return pairtiles::read_id_words(values, std::uint64_t(edge) * bits + shift, bits);
  }
};

template <int D>
__device__ void pair_accumulate(float* out, const float (&values)[D]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if constexpr (D == 2) {
    atomicAdd(reinterpret_cast<float2*>(out), make_float2(values[0], values[1]));
  } else
#endif
  {
    for (int axis = 0; axis < D; ++axis) atomicAdd(out + axis, values[axis]);
  }
}

template <int D, unsigned Lanes, typename Targets>
__global__ void pair_attraction(const std::uint32_t* ends, Targets targets,
    const float* current, float* source_gradient, float* target_gradient,
    std::uint64_t source_first, std::uint64_t target_first,
    std::uint64_t first_row_in_source, std::uint64_t target_rows,
    unsigned int rows, unsigned int edges, float mass, unsigned int* invalid,
    const unsigned int* prefix_status) {
  if (prefix_status && *prefix_status) return;
  const auto lane = threadIdx.x % Lanes;
  const auto row = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
  if (row >= rows) return;
  const auto stop = ends[row], start = row ? ends[row - 1] : 0u;
  if (start > stop || stop > edges) {
    if (!lane) atomicOr(invalid, 1u);
    return;
  }
  if (start == stop) return;
  const auto local_source = first_row_in_source + row;
  const auto global_source = source_first + local_source;
  constexpr unsigned group = 0xffffffffu >> (32 - Lanes);
  const auto mask = group << ((threadIdx.x % 32) - lane);
  float sum[D]{};
  for (auto e = start + lane; e < stop; e += Lanes) {
    const auto local_target = static_cast<std::uint64_t>(targets[e]);
    const auto global_target = target_first + local_target;
    if (local_target >= target_rows || global_target == global_source) {
      atomicOr(invalid, 1u);
      continue;
    }
    float diff[D], denom = 1.0f;
    for (int axis = 0; axis < D; ++axis) {
      diff[axis] = current[D * global_source + axis] -
        current[D * global_target + axis];
      denom += diff[axis] * diff[axis];
    }
    const float weight = mass / denom;
    for (int axis = 0; axis < D; ++axis) {
      const float value = diff[axis] * weight;
      sum[axis] += value;
      diff[axis] = -value;
    }
    pair_accumulate<D>(target_gradient + D * local_target, diff);
  }
  for (unsigned stride = Lanes / 2; stride; stride /= 2)
    for (int axis = 0; axis < D; ++axis)
      sum[axis] += __shfl_down_sync(mask, sum[axis], stride, Lanes);
  if (!lane) pair_accumulate<D>(source_gradient + D * local_source, sum);
}
}

// An attraction component only. All pointers refer to already-provisioned GPU
// buffers. Current coordinates stay read-only until all cell forces merge.
static cudaError_t pair_tsne_attract(int dims, unsigned int width,
    unsigned int bits, unsigned int shift,
    const std::uint32_t* ends, const void* targets, const float* current,
    float* source_gradient, float* target_gradient, std::uint64_t vertices,
    std::uint64_t source_first, std::uint64_t source_rows,
    std::uint64_t target_first, std::uint64_t target_rows,
    std::uint64_t first_row_in_source, unsigned int rows, unsigned int edges,
    int k, float exaggeration, unsigned int* invalid, cudaStream_t stream,
    const unsigned int* prefix_status) {
  if ((dims != 2 && dims != 3) || (width != 4 && width != 8) ||
      !ends || !targets || !current || !source_gradient || !target_gradient ||
      !invalid || k <= 0 || k > 255 ||
      !std::isfinite(exaggeration) || exaggeration <= 0 ||
      vertices <= static_cast<unsigned int>(k) ||
      vertices > std::numeric_limits<std::size_t>::max() /
        (static_cast<unsigned int>(dims) * sizeof(float)) ||
      source_first >= vertices || source_rows > vertices - source_first ||
      target_first >= vertices || target_rows > vertices - target_first ||
      !target_rows || first_row_in_source >= source_rows ||
      !rows || rows > source_rows - first_row_in_source ||
      rows > 0x7fffffffu / static_cast<unsigned int>(k) ||
      !edges || edges > rows * static_cast<unsigned int>(k) ||
      (width == 4 && target_rows > std::uint64_t{UINT32_MAX} + 1) ||
      bits > 8 * width || shift > 7 ||
      (bits == 8 * width && shift != 0) ||
      (bits < 8 * width && bits != pairtiles::id_bit_width(target_rows - 1))) {
    return cudaErrorInvalidValue;
  }
  const float mass = static_cast<float>(exaggeration / (2.0 * vertices * k));
  const auto lanes = pairtiles::pair_attraction_lanes(rows, edges);
  const auto blocks = pairtiles::pair_attraction_blocks(rows, lanes);
  const auto launch = [&](auto cols, auto dimension) {
    const auto kernel = [&](auto width) {
      pair_attraction<decltype(dimension)::value, decltype(width)::value>
        <<<blocks, pairtiles::pair_threads, 0, stream>>>(
          ends, cols, current, source_gradient, target_gradient, source_first,
          target_first, first_row_in_source, target_rows, rows, edges, mass,
          invalid, prefix_status);
    };
    switch (lanes) {
    case 4: kernel(std::integral_constant<unsigned, 4>{}); break;
    case 8: kernel(std::integral_constant<unsigned, 8>{}); break;
    case 16: kernel(std::integral_constant<unsigned, 16>{}); break;
    default: kernel(std::integral_constant<unsigned, 32>{}); break;
    }
  };
  const auto dispatch = [&](auto ids) {
    if (dims == 2) launch(ids, std::integral_constant<int, 2>{});
    else launch(ids, std::integral_constant<int, 3>{});
  };
  if (bits < 8 * width)
    dispatch(PackedTargets{static_cast<const std::uint32_t*>(targets), bits, shift});
  else if (width == 4)
    dispatch(RawTargets<std::uint32_t>{static_cast<const std::uint32_t*>(targets)});
  else
    dispatch(RawTargets<std::uint64_t>{static_cast<const std::uint64_t*>(targets)});
  return cudaGetLastError();
}

extern "C" cudaError_t fastembedr_pair_tsne_attract(int dims, unsigned int width,
    unsigned int bits, unsigned int shift,
    const std::uint32_t* ends, const void* targets, const float* current,
    float* source_gradient, float* target_gradient, std::uint64_t vertices,
    std::uint64_t source_first, std::uint64_t source_rows,
    std::uint64_t target_first, std::uint64_t target_rows,
    std::uint64_t first_row_in_source, unsigned int rows, unsigned int edges,
    int k, float exaggeration, unsigned int* invalid, cudaStream_t stream) {
  return pair_tsne_attract(dims, width, bits, shift, ends, targets, current,
    source_gradient, target_gradient, vertices, source_first, source_rows,
    target_first, target_rows, first_row_in_source, rows, edges, k,
    exaggeration, invalid, stream, nullptr);
}

extern "C" cudaError_t fastembedr_pair_tsne_attract_unary(int dims, unsigned int width,
    unsigned int bits, unsigned int shift,
    const std::uint32_t* ends, const void* targets, const float* current,
    float* source_gradient, float* target_gradient, std::uint64_t vertices,
    std::uint64_t source_first, std::uint64_t source_rows,
    std::uint64_t target_first, std::uint64_t target_rows,
    std::uint64_t first_row_in_source, unsigned int rows, unsigned int edges,
    int k, float exaggeration, unsigned int* invalid, cudaStream_t stream) {
  return pair_tsne_attract(dims, width, bits, shift, ends, targets, current,
    source_gradient, target_gradient, vertices, source_first, source_rows,
    target_first, target_rows, first_row_in_source, rows, edges, k,
    exaggeration, invalid, stream, invalid);
}
