// SPDX-License-Identifier: MIT
namespace tsne_team {
// Preserve the original warp's lane order and both edge directions.
static constexpr int K = 30;
__device__ __forceinline__ void add_term(float2 a, float2 b, float mass,
                                       float& x, float& y) {
  const float dx = a.x - b.x, dy = a.y - b.y;
  const float w = mass * (1.0f / (1.0f + dx * dx + dy * dy));
  x += dx * w;
  y += dy * w;
}

__global__ void independent(TsneIncoming g, const float2* __restrict__ xy,
    float2* __restrict__ grad, int count, const int* __restrict__ perm,
    float mass, int first) {
  const int r = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (r >= count) return;
  const int i = perm[first + r] - first;
  const int lane = int(threadIdx.x) % 32;
  const float2 a = __ldg(xy + first + r);
  const auto start = g.row[i];
  const auto len = g.row[i + 1] - start;
  const auto b = TsneOffset(lane + 32 - K);
  const auto c = b + 32;
  const auto z = lane < K ? 0 : TsneOffset(lane - K);
  // These three loads share no data dependency. No sentinel XY load.
  const int id0 = lane < K ? __ldcs(g.out + std::size_t(i) * K + lane) :
    (z < len ? __ldcs(g.in + start + z) : -1);
  const int id1 = b < len ? __ldcs(g.in + start + b) : -1;
  const int id2 = c < len ? __ldcs(g.in + start + c) : -1;
  float2 p, q, t;
  if (id0 >= 0) p = __ldg(xy + id0);
  if (id1 >= 0) q = __ldg(xy + id1);
  if (id2 >= 0) t = __ldg(xy + id2);
  float x = 0.0f, y = 0.0f;
  if (id0 >= 0) add_term(a, p, mass, x, y);
  if (id1 >= 0) add_term(a, q, mass, x, y);
  if (id2 >= 0) add_term(a, t, mass, x, y);
  for (auto at = c + 32; at < len; at += 32) {
    const auto j = __ldcs(g.in + start + at);
    add_term(a, __ldg(xy + j), mass, x, y);
  }
  for (int step = 16; step; step /= 2) {
    x += __shfl_down_sync(0xffffffffu, x, step);
    y += __shfl_down_sync(0xffffffffu, y, step);
  }
  // All attraction terms are local. The owner initializes each row
  // exactly once before FFT interpolation adds repulsion.
  if (!lane) grad[first + i] = make_float2(0.0f + x, 0.0f + y);
}

// Min-hash is a scheduling key only. Two hops use only outgoing rows.
template<bool Next>
__global__ void labels(const int* ids, int n, const unsigned* previous,
    unsigned* out, int* index, int first) {
  const int i = int(blockIdx.x) * 8 + threadIdx.x / 32;
  if (i >= n) return;
  const int lane = threadIdx.x % 32;
  const int j = lane < K ? ids[std::size_t(i) * K + lane] : first + i;
  unsigned v = Next ? previous[j] : mix_uint(j);
  for (int s = 16; s; s /= 2)
    v = min(v, __shfl_down_sync(0xffffffffu, v, s));
  if (!lane) {
    out[i] = v;
    index[i] = first + i;
  }
}

__global__ void invert(const int* perm, int* inverse, int n) {
  const auto p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < unsigned(n)) inverse[perm[p]] = int(p);
}

__global__ void relocate(TsneIncoming g, const int* map,
    std::size_t in, std::size_t out) {
  const auto p = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < in) g.in[p] = map[g.in[p]];
  if (p < out) g.out[p] = map[g.out[p]];
}

__global__ void order_layout(const float2* layout, const int* perm,
    float2* grouped, int n) {
  const auto p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < unsigned(n)) grouped[p] = layout[perm[p]];
}

// Local rows keep their owners. Two one-time all-gathers exchange the
// one-hop keys and the final permutation. The packed layout is private
// to attraction because the FFT reads the canonical coordinates in
// parallel. All iterations use the existing canonical layout exchange.
static int share(MassiveTsneMultiCudaContext& ctx, bool sorted) {
  const auto count = std::size_t(ctx.block_rows);
  if (massive_umap_nccl_check(ncclGroupStart(), "begin t-SNE order"))
    return 1;
  int bad = 0;
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    auto& w = *ctx.workers[r];
    int* here = reinterpret_cast<int*>(w.current);
    const auto base = sorted ? ctx.devices.size() * count : 0;
    int* from = here + base + r * count;
    int* into = sorted ? ctx.knn_shards[r].order : here;
    bad |= massive_umap_nccl_check(ncclAllGather(
      from, into, count, ncclInt32, ctx.comms[r], w.stream),
      "exchange t-SNE row keys");
  }
  bad |= massive_umap_nccl_check(ncclGroupEnd(), "end t-SNE order");
  return bad;
}

static int prepare(MassiveTsneMultiCudaContext& ctx) {
  const auto padded = ctx.devices.size() * ctx.block_rows;
  if (ctx.devices.size() < 2 || ctx.dimensions != 2) return 1;
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    auto& s = ctx.knn_shards[r];
    auto& w = *ctx.workers[r];
    auto* one = reinterpret_cast<unsigned*>(w.current);
    auto* idx = reinterpret_cast<int*>(w.gradient) + padded;
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "select t-SNE owner") ||
        (padded > ctx.n && check_cuda(cudaMemsetAsync(one + ctx.n, 0,
          (padded - ctx.n) * sizeof(*one), w.stream),
          "pad t-SNE keys"))) return 1;
    labels<false><<<(s.rows - 1) / 8 + 1, 256, 0, w.stream>>>(
      s.incoming.out, s.rows, nullptr, one + s.first, idx, s.first);
    if (check_cuda(cudaGetLastError(), "label t-SNE owners")) return 1;
  }
  if (share(ctx, false)) return 1;
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    auto& s = ctx.knn_shards[r];
    auto& w = *ctx.workers[r];
    auto* one = reinterpret_cast<unsigned*>(w.current);
    auto* two = reinterpret_cast<unsigned*>(w.gradient);
    auto* idx = reinterpret_cast<int*>(two + padded);
    auto* perm = reinterpret_cast<int*>(one + padded);
    auto bytes = std::size_t(s.rows) * K * sizeof(int);
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "sort t-SNE owner") ||
        (padded > ctx.n && check_cuda(cudaMemsetAsync(perm + ctx.n, 0,
          (padded - ctx.n) * sizeof(*perm), w.stream),
          "pad t-SNE order"))) return 1;
    labels<true><<<(s.rows - 1) / 8 + 1, 256, 0, w.stream>>>(
      s.incoming.out, s.rows, one, two, idx, s.first);
    // The verified incoming graph has replaced the column-major IDs.
    // Borrow those bytes for sorting before releasing them.
    if (check_cuda(cudaGetLastError(), "label adjacent t-SNE owners") ||
        check_cuda(cub::DeviceRadixSort::SortPairs(s.indices, bytes,
          two, one, idx, perm + s.first, s.rows, 0, 32, w.stream),
          "sort t-SNE owner IDs")) return 1;
  }
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    auto& s = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "resize t-SNE order") ||
        check_cuda(cudaFree(s.indices), "release column IDs")) return 1;
    s.indices = nullptr;
    const auto bytes = padded * (sizeof(int) + sizeof(float2));
    // Keep the float2 array aligned even when the padded length is odd.
    if (check_cuda(cudaMalloc(&s.grouped, bytes), "t-SNE packed rows"))
      return 1;
    s.order = reinterpret_cast<int*>(s.grouped + padded);
  }
  if (share(ctx, true)) return 1;
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    auto& s = ctx.knn_shards[r];
    auto& w = *ctx.workers[r];
    auto* map = reinterpret_cast<int*>(w.gradient);
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "remap t-SNE owner"))
      return 1;
    invert<<<(ctx.n - 1) / 256 + 1, 256, 0, w.stream>>>(
      s.order, map, ctx.n);
    const auto out = std::size_t(s.rows) * K;
    const auto in = std::size_t(s.incoming_edges);
    const auto blocks = (std::max(out, in) - 1) / 256 + 1;
    relocate<<<blocks, 256, 0, w.stream>>>(s.incoming, map, in, out);
    if (check_cuda(cudaGetLastError(), "remap t-SNE owners")) return 1;
  }
  return 0;
}
}  // namespace tsne_team
