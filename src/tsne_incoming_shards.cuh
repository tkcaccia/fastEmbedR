// SPDX-License-Identifier: MIT
// Sort reverse IDs once on each owner. Repeated IDs are retained.
template<typename Size>
__device__ __forceinline__ void tsne_order_long_row(int* keys, Size count,
    int lane) {
  for (Size half = 1; half < count; half *= 2) {
    const Size span = ((count - 1) | (2 * half - 1)) + 1;
    for (Size step = half; step; step /= 2) {
      const Size mask = step == half ? 2 * step - 1 : step;
      for (Size pair = lane; pair < span / 2; pair += 32) {
        const Size lo = pair + (pair & ~(step - 1));
        const Size hi = lo ^ mask;
        if (hi < count) {
          const int a = keys[lo], b = keys[hi];
          if (a > b) {
            keys[lo] = b;
            keys[hi] = a;
          }
        }
      }
      __syncwarp();
    }
  }
}

__global__ void tsne_order_sources(TsneIncoming graph, int rows) {
  __shared__ int scratch[8][256];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const auto i = TsneOffset(blockIdx.x) * 8 + warp;
  if (i >= TsneOffset(rows)) return;
  const auto start = graph.row[i];
  const auto count = graph.row[i + 1] - start;
  if (count < 2) return;
  auto* keys = graph.in + start;
  if (count <= 32) {
    int x = lane < int(count) ? keys[lane] : INT_MAX;
    for (int half = 1; half < int(count); half *= 2) {
      for (int step = half; step; step /= 2) {
        const int mask = step == half ? 2 * step - 1 : step;
        const int y = __shfl_xor_sync(0xffffffffu, x, mask);
        if ((lane & step) ? y > x : y < x) x = y;
      }
    }
    if (lane < int(count)) keys[lane] = x;
  } else if (count <= 256) {
    auto* local = scratch[warp];
    for (int j = lane; j < int(count); j += 32) local[j] = keys[j];
    __syncwarp();
    tsne_order_long_row(local, int(count), lane);
    for (int j = lane; j < int(count); j += 32) keys[j] = local[j];
  } else {
    // The tail needs no degree limit, padding or global work array.
    tsne_order_long_row(keys, count, lane);
  }
}

static int tsne_order_incoming(TsneIncoming graph, int rows,
    cudaStream_t stream) {
  if (rows <= 0) return 0;
  tsne_order_sources<<<(rows - 1) / 8 + 1, 256, 0, stream>>>(graph, rows);
  return check_cuda(cudaGetLastError(), "order incoming t-SNE sources");
}

// For the uniform 2D optimizer only. Count all incoming IDs, reduce their
// counts to the row owners, then distribute each original ID tile once.
// current and gradient are scratch until the initial layout is uploaded.
__global__ void tsne_route_incoming(TsneIncoming graph,
    TsneOffset* cursor, const int* tile, std::size_t offset, int size,
    int origin, int stride, int base, int first, int rows) {
  const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= size) return;
  const int target = tile[p] - base - first;
  if (target < 0 || target >= rows) return;
  const auto pos = graph.row[target] + atomicAdd(cursor + target, 1ull);
  // Count excess arrivals but never overwrite another row. The audit
  // below rejects either an extra arrival or an unfilled slot.
  if (pos < graph.row[target + 1])
    graph.in[pos] = origin + int((offset + p) % stride);
}

__global__ void tsne_check_incoming(const TsneOffset* row,
    const TsneOffset* cursor, int rows, unsigned* bad) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < rows && cursor[i] != row[i + 1] - row[i]) atomicOr(bad, 1u);
}

static int tsne_exchange_incoming(MassiveTsneMultiCudaContext& ctx) {
  const int ranks = int(ctx.devices.size());
  const auto capacity = std::min<std::size_t>(
    4u << 20, 2u * std::size_t(ctx.n));
  for (int owner = 0; owner < ranks; ++owner) {
    const auto& source = ctx.knn_shards[owner];
    const auto total = std::size_t(source.rows) * source.k;
    for (std::size_t p = 0; p < total; p += capacity) {
      const int size = int(std::min(capacity, total - p));
      if (massive_umap_nccl_check(ncclGroupStart(),
          "start t-SNE ID exchange")) return 1;
      int error = 0;
      for (int r = 0; r < ranks; ++r) {
        auto* w = ctx.workers[r];
        auto* tile = reinterpret_cast<int*>(w->current);
        error |= massive_umap_nccl_check(ncclBroadcast(
          r == owner ? source.indices + p : tile, tile, size,
          ncclInt32, owner, ctx.comms[r], w->stream),
          "exchange t-SNE ID tile");
      }
      error |= massive_umap_nccl_check(ncclGroupEnd(),
        "end t-SNE ID exchange");
      if (error) return 1;
      for (int r = 0; r < ranks; ++r) {
        if (check_cuda(cudaSetDevice(ctx.devices[r]), "ID owner")) return 1;
        auto* w = ctx.workers[r];
        const auto& s = ctx.knn_shards[r];
        tsne_route_incoming<<<(size + 255) / 256, 256, 0, w->stream>>>(
          s.incoming, reinterpret_cast<TsneOffset*>(w->gradient),
          reinterpret_cast<const int*>(w->current), p, size,
          source.first, source.rows, source.offset, s.first, s.rows);
        if (check_cuda(cudaGetLastError(), "route t-SNE IDs")) return 1;
      }
    }
  }
  return 0;
}

// NCCL can allocate communication buffers on the first reduce-scatter.
// Recheck the post-collective free bytes before admitting all owners.
static bool tsne_incoming_room(TsneOffset entries, std::size_t planned,
    std::size_t reserve, std::size_t available) {
  return available >= reserve &&
    entries <= std::min(planned, available - reserve) / sizeof(int);
}

static int tsne_prepare_incoming(MassiveTsneMultiCudaContext& ctx,
    bool& enabled) {
  const int ranks = int(ctx.devices.size());
  const auto block = std::size_t(ctx.block_rows);
  const auto padded = ranks * block;
  const auto bytes = padded * sizeof(TsneOffset);
  const auto row_bytes = (block + 1) * sizeof(TsneOffset);
  // Leave the original direct upload intact if any owner lacks space.
  std::vector<std::size_t> budget(ranks), reserve(ranks);
  for (int r = 0; r < ranks; ++r) {
    const auto& s = ctx.knn_shards[r];
    std::size_t avail, total, scratch = 0;
    int l2;
    TsneOffset* counts = nullptr;
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "preflight owner") ||
        check_cuda(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize,
          ctx.devices[r]), "get cache size") ||
        check_cuda(cudaMemGetInfo(&avail, &total), "get memory") ||
        check_cuda(cub::DeviceScan::InclusiveSum(nullptr, scratch,
          counts, counts, s.rows), "size shard scan")) return 1;
    const auto out = std::size_t(s.rows) * s.k * sizeof(int);
    // The old IDs back the radix sort, then make room for a global
    // permutation and packed layout. Check the shortest shard as well.
    auto& w = *ctx.workers[r];
    auto* keys = reinterpret_cast<unsigned*>(w.gradient);
    auto* sorted = reinterpret_cast<unsigned*>(w.current);
    auto* ids = reinterpret_cast<int*>(keys + padded);
    auto* perm = reinterpret_cast<int*>(sorted + padded) + s.first;
    std::size_t sort_bytes = 0;
    if (check_cuda(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes,
          keys, sorted, ids, perm, s.rows, 0, 32, w.stream),
          "size t-SNE owner sort")) return 1;
    if (sort_bytes > out ||
        padded * (sizeof(int) + sizeof(float2)) > out) return 0;
    reserve[r] = avail / 20;
    const auto available = avail - reserve[r];
    if (s.k != 30 || 2 * bytes <= std::size_t(l2) || scratch > bytes ||
        row_bytes + 2 * out > available) return 0;
    budget[r] = available - row_bytes - out;
  }
  for (int r = 0; r < ranks; ++r) {
    auto& s = ctx.knn_shards[r];
    auto* w = ctx.workers[r];
    const auto edges = std::size_t(s.rows) * s.k;
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "count owner") ||
        check_cuda(cudaMalloc(&s.incoming.out, edges * sizeof(int)),
          "allocate owner IDs") ||
        check_cuda(cudaMalloc(&s.incoming.row, row_bytes),
          "allocate owner offsets") ||
        check_cuda(cudaMemsetAsync(w->gradient, 0, bytes, w->stream),
          "clear degree counts")) return 1;
    tsne_count_incoming<<<(edges + 255) / 256, 256, 0, w->stream>>>(
      s.indices, s.incoming.out, reinterpret_cast<TsneOffset*>(
        w->gradient), s.rows, s.k, s.offset);
    if (check_cuda(cudaGetLastError(), "count incoming IDs")) return 1;
  }
  if (massive_umap_nccl_check(ncclGroupStart(),
      "start t-SNE counts")) return 1;
  int error = 0;
  for (int r = 0; r < ranks; ++r) {
    auto* w = ctx.workers[r];
    auto* count = reinterpret_cast<TsneOffset*>(w->gradient);
    error |= massive_umap_nccl_check(ncclReduceScatter(
      count, count + r * block, block, ncclUint64, ncclSum,
      ctx.comms[r], w->stream), "reduce t-SNE counts");
  }
  error |= massive_umap_nccl_check(ncclGroupEnd(), "end t-SNE counts");
  if (error) return 1;
  std::vector<TsneOffset> entries(ranks);
  for (int r = 0; r < ranks; ++r) {
    auto& s = ctx.knn_shards[r];
    auto* w = ctx.workers[r];
    auto* count = reinterpret_cast<TsneOffset*>(w->gradient);
    auto* row = s.incoming.row;
    auto scratch = bytes;
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "scan owner") ||
        check_cuda(cudaMemsetAsync(row, 0, sizeof(*row), w->stream),
          "clear shard offset") ||
        check_cuda(cub::DeviceScan::InclusiveSum(w->current, scratch,
          count + r * block, row + 1, s.rows, w->stream),
          "scan incoming shard") ||
        check_cuda(cudaMemcpyAsync(&entries[r], row + s.rows,
          sizeof(*row), cudaMemcpyDeviceToHost, w->stream),
          "get shard size") ||
        check_cuda(cudaMemsetAsync(count, 0, row_bytes - sizeof(*row),
          w->stream), "clear shard cursor")) return 1;
  }
  bool fit = true;
  TsneOffset sum = 0;
  for (int r = 0; r < ranks; ++r) {
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "check owner") ||
        check_cuda(cudaStreamSynchronize(ctx.workers[r]->stream),
          "confirm shard size")) return 1;
    std::size_t available = 0, total = 0;
    if (check_cuda(cudaMemGetInfo(&available, &total),
        "recheck incoming memory")) return 1;
    fit &= tsne_incoming_room(entries[r], budget[r], reserve[r], available);
    sum += entries[r];
  }
  if (sum != std::size_t(ctx.n) * ctx.knn_shards.front().k) {
    set_embedding_error("Incorrect t-SNE incoming edge count.");
    return 1;
  }
  for (int r = 0; r < ranks; ++r) {
    auto& g = ctx.knn_shards[r].incoming;
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "size owner")) return 1;
    if (!fit) {
      if (check_cuda(cudaFree(g.row), "release shard offsets")) return 1;
      g.row = nullptr;
      if (check_cuda(cudaFree(g.out), "release shard IDs")) return 1;
      g.out = nullptr;
    } else if (entries[r] && check_cuda(cudaMalloc(&g.in,
        entries[r] * sizeof(int)), "allocate shard inputs")) return 1;
  }
  if (!fit) return 0;
  if (tsne_exchange_incoming(ctx)) return 1;
  for (int r = 0; r < ranks; ++r) {
    auto& s = ctx.knn_shards[r];
    auto* w = ctx.workers[r];
    // No layout has been uploaded. Reuse the final broadcast buffer.
    auto* flag = reinterpret_cast<unsigned*>(w->current);
    unsigned bad = 0;
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "finalize owner") ||
        check_cuda(cudaMemsetAsync(flag, 0, sizeof(bad), w->stream),
          "clear t-SNE incoming audit")) return 1;
    tsne_check_incoming<<<(s.rows - 1) / 256 + 1, 256, 0, w->stream>>>(
      s.incoming.row, reinterpret_cast<TsneOffset*>(w->gradient),
      s.rows, flag);
    if (check_cuda(cudaGetLastError(), "audit incoming edges") ||
        check_cuda(cudaMemcpyAsync(&bad, flag, sizeof(bad),
          cudaMemcpyDeviceToHost, w->stream), "get incoming audit") ||
        check_cuda(cudaStreamSynchronize(w->stream),
          "finish incoming edges")) return 1;
    if (bad) {
      set_embedding_error("t-SNE incoming row lengths do not match.");
      return 1;
    }
    s.incoming_edges = entries[r];
  }
  // Audit all owners before changing ID order. Queue independent sorts
  // before waiting for completion so devices can prepare in parallel.
  for (int r = 0; r < ranks; ++r) {
    const auto& s = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "order owner") ||
        tsne_order_incoming(s.incoming, s.rows, ctx.workers[r]->stream))
      return 1;
  }
  for (int r = 0; r < ranks; ++r) {
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "finish owner") ||
        check_cuda(cudaStreamSynchronize(ctx.workers[r]->stream),
          "finish ordering incoming t-SNE sources")) return 1;
  }
  if (tsne_team::prepare(ctx)) return 1;
  enabled = true;
  return 0;
}
