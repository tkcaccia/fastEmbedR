// SPDX-License-Identifier: MIT
namespace tsne_team {
using tsne_keys::K;
using tsne_keys::vote;
using tsne_keys::labels;
using tsne_keys::invert;
using tsne_keys::relocate;
using tsne_keys::order_layout;

// Preserve the original warp's lane order and both edge directions.
__device__ __forceinline__ void add_term(float2 a, float2 b, float mass,
                                       float& x, float& y) {
  const float dx = a.x - b.x, dy = a.y - b.y;
  const float w = mass * (1.0f / (1.0f + dx * dx + dy * dy));
  x += dx * w;
  y += dy * w;
}

template<bool Slice = false>
__global__ void independent(TsneIncoming g, const float2* __restrict__ xy,
    float2* __restrict__ grad, int count, const int* __restrict__ perm,
    float mass, int first, const int* selected, bool ordered_rows) {
  const int pos = int(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (pos >= count) return;
  const int r = Slice ? selected[pos] : first + pos;
  const int i = perm[r] - first;
  const int lane = int(threadIdx.x) % 32;
  const float2 a = __ldg(xy + r);
  const int edge_row = ordered_rows ? pos : i;
  const auto start = g.row[edge_row] - (Slice ? g.row[0] : 0);
  const auto len = g.row[edge_row + 1] - g.row[edge_row];
  const auto b = TsneOffset(lane + 32 - K);
  const auto c = b + 32;
  const auto z = lane < K ? 0 : TsneOffset(lane - K);
  // These three loads share no data dependency. No sentinel XY load.
  const auto index = std::size_t(edge_row) * K + lane;
  const int id0 = lane < K ? __ldcs(g.out + index) :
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
  if (!lane)
    grad[Slice ? i : first + i] = make_float2(0.0f + x, 0.0f + y);
}

// The FFT owner stores a forward permutation for its own block and
// an inverse permutation elsewhere. This permits a contiguous write
// when unpacking the FFT input. The mapping never crosses owners.
__global__ void mixed_layout(const float2* from, const int* order,
    float2* into, int n, int forward) {
  const auto p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p < unsigned(forward)) into[p] = from[order[p]];
  else if (p < unsigned(n)) into[order[p]] = from[p];
}

// Call after graph remapping and before assist setup reuses gradient.
static int enable_exchange(MassiveTsneMultiCudaContext& ctx) {
  const auto ranks = ctx.devices.size();
  if (!ctx.grid_bytes || ctx.dimensions != 2 ||
      (ranks != 4 && ranks != 8 &&
       (ranks != 2 || !ctx.deposit_bytes))) return 0;
  auto& root = *ctx.workers[0];
  auto& s = ctx.knn_shards[0];
  if (!root.grid_stream.get() || ctx.n <= ctx.block_rows ||
      s.rows != ctx.block_rows || s.first != 0) {
    set_embedding_error("inconsistent ordered t-SNE grid");
    return 1;
  }
  for (std::size_t r = 0; r < ranks; ++r) {
    const auto& part = ctx.knn_shards[r];
    if (!part.order || !part.grouped || !part.incoming.out ||
        part.k != K || part.probabilities || part.rows <= 0 ||
        std::size_t(part.first) != r * ctx.block_rows ||
        part.rows != std::min(ctx.block_rows, ctx.n - part.first)) {
      set_embedding_error("inconsistent ordered t-SNE block");
      return 1;
    }
  }
  const auto* inverse = reinterpret_cast<const int*>(root.gradient);
  if (check_cuda(cudaSetDevice(ctx.devices[0]), "t-SNE exchange owner") ||
      check_cuda(cudaMemcpyAsync(s.order + s.rows, inverse + s.rows,
        std::size_t(ctx.n - s.rows) * sizeof(int),
        cudaMemcpyDeviceToDevice, root.stream),
        "store inverse t-SNE tail")) return 1;
  ctx.layout = TsneLayout::initial;
  return 0;
}

// The first iteration follows canonical uploads. Later iterations
// already have the complete grouped array from the last all-gather.
static int initial_layout(MassiveTsneMultiCudaContext& ctx, int rank,
    const float2* xy) {
  if (ctx.layout != TsneLayout::initial &&
      ctx.layout != TsneLayout::canonical) return 0;
  const auto& s = ctx.knn_shards[rank];
  auto& w = *ctx.workers[rank];
  const auto blocks = (ctx.n - 1) / 256 + 1;
  if (rank == 0 && ctx.layout == TsneLayout::initial) {
    mixed_layout<<<blocks, 256, 0, w.stream>>>(
      xy, s.order, s.grouped, ctx.n, s.rows);
  } else {
    order_layout<<<blocks, 256, 0, w.stream>>>(
      xy, s.order, s.grouped, ctx.n);
  }
  return check_cuda(cudaGetLastError(), "order t-SNE positions");
}

// Each rank writes its own in-place NCCL contribution. The final
// block may be shorter than the fixed count and has no padding IDs.
static int pack_local(MassiveTsneMultiCudaContext& ctx, int rank) {
  auto& w = *ctx.workers[rank];
  const auto& s = ctx.knn_shards[rank];
  auto* here = s.grouped + s.first;
  order_layout<<<(s.rows - 1) / 256 + 1, 256, 0, w.stream>>>(
    reinterpret_cast<const float2*>(w.current), s.order + s.first,
    here, s.rows);
  if (check_cuda(cudaGetLastError(), "pack t-SNE owner layout")) return 1;
  return s.rows < ctx.block_rows && check_cuda(cudaMemsetAsync(
    here + s.rows, 0, std::size_t(ctx.block_rows - s.rows) * sizeof(float2),
    w.stream), "pad t-SNE owner layout");
}

// The barrier at the end of the previous update covers all NCCL
// writes. Restore before a full-layout FFT, or on demand when the FFT
// reads the packed tail. A chunked host read waits only once.
static int restore_root(MassiveTsneMultiCudaContext& ctx, bool wait) {
  if (ctx.layout != TsneLayout::gathered &&
      ctx.layout != TsneLayout::restoring) return 0;
  if (check_cuda(cudaSetDevice(ctx.devices[0]), "select t-SNE FFT owner"))
    return 1;
  auto& w = *ctx.workers[0];
  auto stream = w.grid_stream.get();
  if (ctx.layout == TsneLayout::gathered) {
    const auto& s = ctx.knn_shards[0];
    auto* xy = reinterpret_cast<float2*>(w.current);
    const int n = ctx.n - s.rows;
    order_layout<<<(n - 1) / 256 + 1, 256, 0, stream>>>(
      s.grouped, s.order + s.rows, xy + s.rows, n);
    if (check_cuda(cudaGetLastError(), "unpack t-SNE FFT positions"))
      return 1;
    ctx.layout = TsneLayout::restoring;
  }
  if (wait) {
    if (check_cuda(cudaStreamSynchronize(stream),
          "finish t-SNE FFT positions")) return 1;
    ctx.layout = TsneLayout::restored;
  }
  return 0;
}

// Upload may replace only a subset of XY. Restore all other rows once
// on peers, on the same streams used for the subsequent host copies.
static int prepare_upload(MassiveTsneMultiCudaContext& ctx) {
  if (ctx.layout == TsneLayout::canonical ||
      ctx.layout == TsneLayout::initial) return 0;
  if (restore_root(ctx, true)) return 1;
  for (std::size_t r = 1; r < ctx.devices.size(); ++r) {
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "select t-SNE peer"))
      return 1;
    const auto& s = ctx.knn_shards[r];
    auto& w = *ctx.workers[r];
    mixed_layout<<<(ctx.n - 1) / 256 + 1, 256, 0, w.stream>>>(
      s.grouped, s.order, reinterpret_cast<float2*>(w.current), ctx.n, 0);
    if (check_cuda(cudaGetLastError(), "restore t-SNE peer")) return 1;
  }
  ctx.layout = TsneLayout::initial;
  return 0;
}

// Exchange canonical labels before each vote, then the final permutation.
enum class Buffer { current, gradient, order };

static int share(MassiveTsneMultiCudaContext& ctx, Buffer buffer) {
  const bool sorted = buffer == Buffer::order;
  const auto count = std::size_t(ctx.block_rows);
  return tsne_nccl_group(ctx, "exchange t-SNE row keys", [&](int r) {
    auto& w = *ctx.workers[r];
    int* here = reinterpret_cast<int*>(
      buffer == Buffer::gradient ? w.gradient : w.current);
    const auto base = sorted ? ctx.devices.size() * count : 0;
    int* from = here + base + r * count;
    int* into = sorted ? ctx.knn_shards[r].order : here;
    return ncclAllGather(from, into, count, ncclInt32, ctx.comms[r],
      w.stream);
  });
}

// The low halves hold canonical labels. The two upper halves alternate
// owner permutations. With at least two owners, a second block fits in
// the upper gradient half for sort keys. Sort output reuses spent labels.
static int refine(MassiveTsneMultiCudaContext& ctx) {
  const auto padded = ctx.devices.size() * ctx.block_rows;
  bool in_current = false;
  for (int round = 0; round < tsne_vote_rounds; ++round) {
    const bool sort = tsne_vote_sort(round + 1);
    const bool even = round % 2 == 0;
    if (share(ctx, even ? Buffer::gradient : Buffer::current)) return 1;
    for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
      auto& s = ctx.knn_shards[r];
      auto& w = *ctx.workers[r];
      auto* one = reinterpret_cast<unsigned*>(w.current);
      auto* two = reinterpret_cast<unsigned*>(w.gradient);
      auto* idx = reinterpret_cast<int*>(two + padded);
      auto* perm = reinterpret_cast<int*>(one + padded) + s.first;
      if (in_current) std::swap(idx, perm);
      auto* keys = two + padded + ctx.block_rows;
      auto* prev = even ? two : one;
      auto* next = (even ? one : two) + s.first;
      if (check_cuda(cudaSetDevice(ctx.devices[r]), "select vote owner"))
        return 1;
      vote<<<(s.rows - 1) / 8 + 1, 256, 0, w.stream>>>(
        s.incoming.out, s.rows, s.first, prev, next, idx,
        sort ? keys : nullptr);
      if (check_cuda(cudaGetLastError(), "vote t-SNE row keys")) return 1;
      if (!sort) continue;
      auto bytes = std::size_t(s.rows) * K * sizeof(int);
      if (check_cuda(cub::DeviceRadixSort::SortPairs(s.indices, bytes,
            keys, prev, idx, perm, s.rows, 0, 32, w.stream),
            "refine t-SNE owner order")) return 1;
    }
    if (sort) in_current = !in_current;
  }
  // The final exchange reads the upper half of current.
  if (!in_current) {
    set_embedding_error("invalid t-SNE vote sort parity");
    return 1;
  }
  return 0;
}

static int prepare(MassiveTsneMultiCudaContext& ctx, double* workspace) {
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
  if (share(ctx, Buffer::current)) return 1;
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    auto& s = ctx.knn_shards[r];
    auto& w = *ctx.workers[r];
    auto* one = reinterpret_cast<unsigned*>(w.current);
    auto* two = reinterpret_cast<unsigned*>(w.gradient);
    auto* idx = reinterpret_cast<int*>(one + padded);
    auto* perm = reinterpret_cast<int*>(two + padded);
    auto bytes = std::size_t(s.rows) * K * sizeof(int);
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "sort t-SNE owner"))
      return 1;
    if (padded > ctx.n) {
      auto tail = (padded - ctx.n) * sizeof(int);
      if (check_cuda(cudaMemsetAsync(idx + ctx.n, 0, tail, w.stream),
            "pad t-SNE order") ||
          check_cuda(cudaMemsetAsync(two + ctx.n, 0, tail, w.stream),
            "pad t-SNE labels")) return 1;
    }
    labels<true><<<(s.rows - 1) / 8 + 1, 256, 0, w.stream>>>(
      s.incoming.out, s.rows, one, two + s.first, idx, s.first);
    // All sorts reuse the original column-major ID allocation.
    if (check_cuda(cudaGetLastError(), "label adjacent t-SNE owners") ||
        check_cuda(cub::DeviceRadixSort::SortPairs(s.indices, bytes,
          two + s.first, one, idx, perm, s.rows, 0, 32, w.stream),
          "sort t-SNE owner IDs")) return 1;
  }
  if (refine(ctx)) return 1;
  // On two devices the state alone cannot hold the IDs. Pack complete
  // rows before retiring the column buffer. The elementwise ID remap
  // below commutes with row packing. Larger teams need canonical rows
  // until helper assignment and pack after it instead.
  if (ctx.devices.size() == 2) {
    for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
      auto& s = ctx.knn_shards[r];
      auto& w = *ctx.workers[r];
      const auto* order = reinterpret_cast<const int*>(w.current) + padded;
      tsne_rows::Part part{s.incoming, s.first, s.rows,
        std::size_t(s.incoming_edges), order, nullptr};
      if (check_cuda(cudaSetDevice(ctx.devices[r]), "pack t-SNE rows") ||
          tsne_rows::pack(part, w, w.gradient, padded, workspace[r],
            s.indices)) return 1;
      s.ordered_rows = workspace[r] > 0;
    }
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
  if (share(ctx, Buffer::order)) return 1;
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
