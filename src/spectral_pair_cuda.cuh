// SPDX-License-Identifier: MIT
#pragma once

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
  for (int n = 1 << 22; n >= 16384; n >>= 1) {
    // Allocate two upload slots and two sets of 2*n key/value pairs.
    const auto fixed = dir + 64ull * n + align_bytes(sizeof(int));
    if (fixed > device_room || 16ull * n > host_room) continue;
    cub::DoubleBuffer<std::uint32_t> keys(nullptr, nullptr);
    cub::DoubleBuffer<std::uint64_t> vals(nullptr, nullptr);
    std::size_t scratch = 0;
    if (check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, scratch,
          keys, vals, 2 * n, 0, p.bits), "spectral pair sort sizing"))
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
    ctx.sources[i] = w.alloc<std::uint32_t>(2 * p.batch, "pair keys");
    ctx.arcs[i] = w.alloc<std::uint64_t>(2 * p.batch, "pair values");
    if (!ctx.sources[i] || !ctx.arcs[i]) return 1;
  }
  if (!ctx.offsets || !ctx.records || !ctx.sort || !ctx.pair_error)
    return 1;
  return check_cuda(cudaMemcpyAsync(ctx.offsets, p.starts, 8ull * dir,
      cudaMemcpyHostToDevice, ctx.compute), "spectral pair directory") ||
    (p.cached && ctx.pair_prefix_ready &&
      check_cuda(cudaMemcpyAsync(ctx.records, p.words, 8 * p.cached,
        cudaMemcpyHostToDevice, ctx.compute), "spectral pair cache"));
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
    std::uint32_t* keys, std::uint64_t* arcs, int* error) {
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
    arcs[2 * j] = arcs[2 * j + 1] = 0;
    return;
  }
  keys[2 * j] = x;
  keys[2 * j + 1] = y;
  arcs[2 * j] = weight | y;
  arcs[2 * j + 1] = weight | x;
}

template <int Width>
__global__ void spectral_pair_sum(const std::uint32_t* keys,
    const std::uint64_t* arcs, int size, const float* inverse,
    const float* input, float* output) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size || (i && keys[i - 1] == keys[i])) return;
  const auto row = keys[i];
  const auto base = static_cast<std::size_t>(row) * Width;
  float sum[Width];
  #pragma unroll
  for (int d = 0; d < Width; ++d) sum[d] = output[base + d];
  do {
    const auto word = arcs[i];
    const auto col = static_cast<std::uint32_t>(word);
    const float scaled = __uint_as_float(unsigned(word >> 32)) * inverse[col];
    const auto offset = static_cast<std::size_t>(col) * Width;
    #pragma unroll
    for (int d = 0; d < Width; ++d)
      sum[d] += scaled * input[offset + d];
  } while (++i < size && keys[i] == row);
  #pragma unroll
  for (int d = 0; d < Width; ++d) output[base + d] = sum[d];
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
    // Host reuse waits only for DMA. Device reuse waits for expansion,
    // leaving the radix sort and accumulation overlapped with the upload.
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
  spectral_pair_expand<<<(count + 255) / 256, 256, 0, ctx.compute>>>(
    ctx.offsets, input, int(a - p.starts), int(b - p.starts), p.tiles,
    pos, count, ctx.vertices, ctx.sources[0], ctx.arcs[0], ctx.pair_error);
  if (check_cuda(cudaGetLastError(), "spectral pair expansion")) return 1;
  if (upload) {
    if (check_cuda(cudaEventRecord(tile.done, ctx.compute),
          "spectral pair consumed")) return 1;
    tile.used = true;
    ctx.slot ^= 1;
  }
  cub::DoubleBuffer<std::uint32_t> keys(ctx.sources[0], ctx.sources[1]);
  cub::DoubleBuffer<std::uint64_t> arcs(ctx.arcs[0], ctx.arcs[1]);
  auto scratch = p.scratch;
  const int size = count * 2;
  if (check_cuda(cub::DeviceRadixSort::SortPairs(ctx.sort, scratch,
        keys, arcs, size, 0, p.bits, ctx.compute), "spectral stable sort"))
    return 1;
  const int blocks = (size + 255) / 256;
  if (ctx.block == 8)
    spectral_pair_sum<8><<<blocks, 256, 0, ctx.compute>>>(keys.Current(),
      arcs.Current(), size, ctx.inv_degree, ctx.input, ctx.output);
  else
    spectral_pair_sum<9><<<blocks, 256, 0, ctx.compute>>>(keys.Current(),
      arcs.Current(), size, ctx.inv_degree, ctx.input, ctx.output);
  ctx.next_edge += count;
  if (ctx.next_edge == p.total) {
    ctx.next_row = ctx.vertices;
    ctx.pair_prefix_ready = true;
  }
  return check_cuda(cudaGetLastError(), "spectral pair sum");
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
