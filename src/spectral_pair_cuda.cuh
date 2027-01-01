// SPDX-License-Identifier: MIT
#pragma once
#include "spectral_pair_key.h"
#include <type_traits>

// Traverse the upper triangle in file order. For every endpoint this
// visits lower tiles, the diagonal, then upper tiles, in exactly the
// sequence used by Reader::decode. Stable sorting only groups equal
// sources. Partial FP32 accumulators carry across chunks, never across
// products. Each multiply transfers at most one copy of each pair.
extern "C" int fastembedr_spectral_pair_plan(
    SpectralPairPlan* plan, int vertices, std::uint64_t total,
    double device_room, double host_room) {
  SpectralPairPlan p;
  p.tiles = 1 + (vertices - 1) / 65536;
  p.cells = p.tiles * (p.tiles + 1) / 2;
  p.total = total;
  for (int v = vertices - 1; v; v >>= 1) ++p.bits;
  const auto dir = align_bytes((p.cells + 1ull) * 8);
  const SpectralPairKey codec(p.bits);
  for (int n = codec.capacity(); n >= 16384; n >>= 1) {
    // Two upload slots and two buffers of 2*n packed directed keys.
    const auto fixed = dir + 48ull * n + align_bytes(sizeof(int));
    if (fixed > device_room || 16ull * n > host_room) continue;
    cub::DoubleBuffer<std::uint64_t> keys(nullptr, nullptr);
    std::size_t scratch = 0;
    if (check_cuda(cub::DeviceRadixSort::SortKeys(nullptr, scratch,
          keys, 2 * n, 0, p.bits), "spectral pair sort sizing"))
      return 1;
    p.bytes = fixed + align_bytes(scratch);
    if (p.bytes > device_room) continue;
    p.batch = n;
    p.scratch = scratch;
    // Cache only complete frames so that no frame crosses two buffers.
    const auto room = static_cast<std::uint64_t>((device_room - p.bytes) / 8);
    p.cached = align_bytes(8 * total) <= device_room - p.bytes ?
      total : std::min(total, room) / n * n;
    p.bytes += align_bytes(8 * p.cached);
    *plan = p;
    break;
  }
  return 0;
}

static int spectral_pair_init(MassiveSpectralCudaContext& ctx,
                              const SpectralPairPlan& p) {
  ctx.pairs = p;
  // Stream the device prefix into its final location on the first product.
  ctx.pair_prefix_ready = !p.refill;
  auto& w = ctx.workspace;
  const auto dir = p.cells + 1;
  ctx.offsets = w.alloc<std::uint64_t>(dir, "spectral pair directory");
  ctx.records = w.alloc<std::uint64_t>(p.cached + 2ull * p.batch,
                                       "spectral pair staging");
  ctx.sort = w.alloc<char>(p.scratch, "spectral pair sort");
  ctx.pair_error = w.alloc<int>(1, "spectral pair error");
  for (int i = 0; i < 2; ++i) {
    ctx.arcs[i] = w.alloc<std::uint64_t>(2 * p.batch, "pair keys");
    if (!ctx.arcs[i]) return 1;
  }
  if (!ctx.offsets || !ctx.records || !ctx.sort || !ctx.pair_error)
    return 1;
  return check_cuda(cudaMemcpyAsync(ctx.offsets, p.starts, 8ull * dir,
      cudaMemcpyHostToDevice, ctx.compute), "spectral pair directory");
}

__device__ int spectral_pair_cell(const std::uint64_t* starts,
    int lo, int hi, std::uint64_t pos) {
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (starts[mid + 1] <= pos) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__global__ void spectral_pair_expand(const std::uint64_t* starts,
    const std::uint64_t* pairs, int first, int last, int tiles,
    std::uint64_t origin, int count, unsigned vertices,
    SpectralPairKey codec, std::uint64_t* keys, int* error) {
  const int begin = blockIdx.x * blockDim.x;
  const int j = begin + threadIdx.x;
  __shared__ int left, right;
  if (threadIdx.x == 0)
    left = spectral_pair_cell(starts, first, last, origin + begin);
  if (threadIdx.x == 1) {
    const auto end = min(count - 1, begin + int(blockDim.x) - 1);
    right = spectral_pair_cell(starts, first, last, origin + end);
  }
  __syncthreads();
  if (j >= count) return;
  const int cell = spectral_pair_cell(starts, left, right, origin + j);
  // Invert row * (2 * tiles - row + 1) / 2. Correct the rounded
  // square root against the exact integer bounds of the triangular row.
  const int b = 2 * tiles + 1;
  int lo = int((b - sqrt(double(b) * b - 8.0 * cell)) * 0.5);
  if (lo * (b - lo) / 2 > cell) --lo;
  if ((lo + 1) * (b - lo - 1) / 2 <= cell) ++lo;
  const int hi = lo + cell - lo * (b - lo) / 2;
  const auto word = pairs[j];
  const unsigned x = (unsigned(lo) << 16) + unsigned(word & 65535u);
  const unsigned y = (unsigned(hi) << 16) + unsigned((word >> 16) & 65535u);
  const auto weight = word & 0xffffffff00000000ull;
  if (x >= y || y >= vertices || !weight || (word >> 32) > 0x3f800000u) {
    atomicExch(error, 1);
    keys[2 * j] = keys[2 * j + 1] = 0;
    return;
  }
  keys[2 * j] = codec.make(x, y, 2 * j);
  keys[2 * j + 1] = codec.make(y, x, 2 * j + 1);
}

template <int Width>
__global__ void spectral_pair_sum(const std::uint64_t* keys,
    const std::uint64_t* pairs, SpectralPairKey codec, int size,
    const int* error, const float* inverse, const float* input,
    float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size || *error) return;
  const auto row = codec.row(keys[i]);
  if (i && codec.row(keys[i - 1]) == row) return;
  const auto base = static_cast<std::size_t>(row) * Width;
  // A 2D solve has eight columns. All rows and both workspace
  // allocations start at 16-byte boundaries. A 3D solve has nine
  // columns and uses the unaligned scalar path. Preserve FMA order.
  using Part = typename std::conditional<Width == 8, float4, float>::type;
  constexpr int Parts = Width == 8 ? 2 : Width;
  auto* result = reinterpret_cast<Part*>(output + base);
  Part sum[Parts];
  #pragma unroll
  for (int d = 0; d < Parts; ++d) sum[d] = result[d];
  do {
    unsigned weight;
    const auto col = codec.column(keys[i], pairs, weight);
    const float scaled = __uint_as_float(weight) * inverse[col];
    const auto offset = static_cast<std::size_t>(col) * Width;
    const auto* src = reinterpret_cast<const Part*>(input + offset);
    #pragma unroll
    for (int d = 0; d < Parts; ++d) {
      const auto v = src[d];
      if constexpr (Width == 8) {
        sum[d].x += scaled * v.x;
        sum[d].y += scaled * v.y;
        sum[d].z += scaled * v.z;
        sum[d].w += scaled * v.w;
      } else {
        sum[d] += scaled * v;
      }
    }
  } while (++i < size && codec.row(keys[i]) == row);
  #pragma unroll
  for (int d = 0; d < Parts; ++d) result[d] = sum[d];
}

__global__ void spectral_pair_scale(int n, int width,
    const float* inverse, float* output) {
  const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (row >= static_cast<std::size_t>(n)) return;
  for (int d = 0; d < width; ++d)
    output[row * width + d] *= inverse[row];
}

extern "C" int fastembedr_spectral_pair_step(void* raw, std::uint64_t pos) {
  auto& ctx = *static_cast<MassiveSpectralCudaContext*>(raw);
  const auto& p = ctx.pairs;
  if (!p.batch || pos != ctx.next_edge || pos >= p.total)
    return spectral_cuda_failure("invalid spectral pair frame");
  const int count = std::min<std::uint64_t>(p.batch, p.total - pos);
  const bool tail = pos >= p.cached;
  const bool upload = tail || !ctx.pair_prefix_ready;
  auto& tile = ctx.tiles[ctx.slot];
  auto* input = ctx.records + (tail ? p.cached + ctx.slot * p.batch : pos);
  if (upload) {
    // Host reuse waits for DMA. Device reuse must wait for the last
    // reference to this frame in the sum kernel on the compute stream.
    if (tile.used && (check_cuda(cudaEventSynchronize(tile.copied),
          "spectral pair host reuse") ||
        check_cuda(cudaStreamWaitEvent(ctx.transfer, tile.done, 0),
          "spectral pair device reuse"))) return 1;
    if (p.refill) p.refill(pos, count, tile.neighbors);
    else std::memcpy(tile.neighbors, p.words + pos, 8ull * count);
    if (check_cuda(cudaMemcpyAsync(input, tile.neighbors, 8ull * count,
          cudaMemcpyHostToDevice, ctx.transfer), "spectral pair upload") ||
        check_cuda(cudaEventRecord(tile.copied, ctx.transfer),
          "spectral pair uploaded") ||
        check_cuda(cudaStreamWaitEvent(ctx.compute, tile.copied, 0),
          "spectral pair wait")) return 1;
  }
  const auto* end = p.starts + p.cells + 1;
  const auto* a = std::upper_bound(p.starts, end, pos) - 1;
  const auto* b = std::upper_bound(a, end, pos + count - 1) - 1;
  const SpectralPairKey codec(p.bits);
  spectral_pair_expand<<<(count + 255) / 256, 256, 0, ctx.compute>>>(
    ctx.offsets, input, int(a - p.starts), int(b - p.starts), p.tiles,
    pos, count, ctx.vertices, codec, ctx.arcs[0], ctx.pair_error);
  if (check_cuda(cudaGetLastError(), "spectral pair expansion")) return 1;
  cub::DoubleBuffer<std::uint64_t> keys(ctx.arcs[0], ctx.arcs[1]);
  auto scratch = p.scratch;
  const int size = count * 2;
  if (check_cuda(cub::DeviceRadixSort::SortKeys(ctx.sort, scratch,
        keys, size, 0, p.bits, ctx.compute), "spectral stable sort"))
    return 1;
  const int blocks = (size + 255) / 256;
  if (ctx.block == 8)
    spectral_pair_sum<8><<<blocks, 256, 0, ctx.compute>>>(keys.Current(),
      input, codec, size, ctx.pair_error, ctx.inv_degree, ctx.input,
      ctx.output);
  else
    spectral_pair_sum<9><<<blocks, 256, 0, ctx.compute>>>(keys.Current(),
      input, codec, size, ctx.pair_error, ctx.inv_degree, ctx.input,
      ctx.output);
  if (check_cuda(cudaGetLastError(), "spectral pair sum")) return 1;
  if (upload) {
    if (check_cuda(cudaEventRecord(tile.done, ctx.compute),
          "spectral pair consumed")) return 1;
    tile.used = true;
    ctx.slot ^= 1;
  }
  ctx.next_edge += count;
  if (ctx.next_edge == p.total) {
    ctx.next_row = ctx.vertices;
    ctx.pair_prefix_ready = true;
  }
  return 0;
}

static int spectral_pair_finish(MassiveSpectralCudaContext& ctx) {
  if (ctx.next_edge != ctx.pairs.total)
    return spectral_cuda_failure("incomplete spectral pair product");
  spectral_pair_scale<<<(ctx.vertices - 1) / 256 + 1, 256, 0, ctx.compute>>>(
    ctx.vertices, ctx.block, ctx.inv_degree, ctx.output);
  int error = 0;
  if (check_cuda(cudaGetLastError(), "spectral pair normalization") ||
      check_cuda(cudaMemcpyAsync(&error, ctx.pair_error, sizeof(int),
          cudaMemcpyDeviceToHost, ctx.compute), "spectral pair status") ||
      check_cuda(cudaStreamSynchronize(ctx.compute), "spectral pair drain"))
    return 1;
  return error ? spectral_cuda_failure("invalid spectral pair record") : 0;
}
