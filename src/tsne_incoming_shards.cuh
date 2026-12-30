// SPDX-License-Identifier: MIT
// Only the final shard can be short. Gather equal prefixes of the flat
// ID arrays, then send the exact suffix of each full shard. Two columns
// of the shortest shard per sender fit in the idle 2D layout.
template<class Visit>
static int tsne_incoming_tiles(int n, int ranks, int block, int k,
    Visit visit) {
  const auto shortest = std::size_t(n - (ranks - 1) * block);
  const auto capacity = 2 * shortest;
  const auto common = shortest * k;
  const auto full = std::size_t(block) * k;
  for (std::size_t p = 0; p < full; ) {
    const auto end = p < common ? common : full;
    const int size = int(std::min(capacity, end - p));
    if (p < common) {
      if (visit(0, ranks, p, size)) return 1;
    } else {
      for (int r = 0; r < ranks - 1; ++r)
        if (visit(r, 1, p, size)) return 1;
    }
    p += size;
  }
  return 0;
}

// The last sender may use a shorter column stride. A tile starts
// anywhere in a column and crosses at most two column boundaries.
struct TsneIncomingSpan {
  int first, base;
  unsigned rows, start;

#ifdef __CUDACC__
  __host__ __device__
#endif
  int source(unsigned p) const {
    unsigned i = start + p;
    if (i >= rows) i -= rows;
    if (i >= rows) i -= rows;
    return first + int(i);
  }
};

// Leave room even for a malformed exchange directing every graph
// edge to a single row. Never let the cursor carry into its row end.
static constexpr bool tsne_pair_cursor(unsigned long long edges,
    unsigned long long largest_shard) {
  return edges <= 0xffffffffull && largest_shard <= 0xffffffffull - edges;
}

#ifdef __CUDACC__
struct TsneIncomingBatch {
  TsneIncomingSpan span[8];
};

__global__ void tsne_seed_incoming(TsneOffset* cursor,
    const TsneOffset* row, int rows) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < rows) cursor[i] = (row[i + 1] << 32) | row[i];
}

// For the uniform 2D optimizer only. Count all incoming IDs, reduce their
// counts to the row owners, then distribute each original ID tile once.
// current and gradient are scratch until the initial layout is uploaded.
__global__ void tsne_route_incoming(TsneIncoming graph,
    TsneOffset* cursor, const int* tile,
#if defined(__grid_constant__) && __CUDA_ARCH__ >= 700
    const __grid_constant__ TsneIncomingBatch batch,
#else
    const TsneIncomingBatch batch,
#endif
    int size, int first, int rows, bool paired) {
  const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= size) return;
  const auto& span = batch.span[blockIdx.y];
  const auto at = std::size_t(blockIdx.y) * size + p;
  const int target = tile[at] - span.base - first;
  if (target < 0 || target >= rows) return;
  // One atomic yields both the position and its upper bound for
  // narrow shards. Larger inputs keep full-width CSR addressing.
  const auto state = atomicAdd(cursor + target, 1ull);
  if (paired) {
    if (unsigned(state) < unsigned(state >> 32))
      graph.in[unsigned(state)] = span.source(p);
  } else {
    const auto pos = graph.row[target] + state;
    if (pos < graph.row[target + 1]) graph.in[pos] = span.source(p);
  }
}

__global__ void tsne_check_incoming(const TsneOffset* row,
    const TsneOffset* cursor, int rows, unsigned* bad, bool paired) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= rows) return;
  const auto end = row[i + 1];
  const auto expected = paired ? (end << 32) | end : end - row[i];
  if (cursor[i] != expected) atomicOr(bad, 1u);
}

static int tsne_exchange_incoming(MassiveTsneMultiCudaContext& ctx,
    bool paired) {
  const int ranks = int(ctx.devices.size());
  if (ranks > 8) {
    set_embedding_error("Too many t-SNE ID senders.");
    return 1;
  }
  auto exchange = [&](int owner, int senders, std::size_t p, int size) {
    // Each grid row consumes one sender's contiguous NCCL contribution.
    TsneIncomingBatch batch{};
    const dim3 blocks((size - 1) / 256 + 1, senders);
    for (int i = 0; i < senders; ++i) {
      const auto& s = ctx.knn_shards[owner + i];
      batch.span[i] = {s.first, s.offset, unsigned(s.rows),
                       unsigned(p % s.rows)};
    }
    if (tsne_nccl_group(ctx, "exchange t-SNE ID tile", [&](int r) {
      auto* w = ctx.workers[r];
      auto* tile = reinterpret_cast<int*>(w->current);
      const int* ids = ctx.knn_shards[r].indices;
      if (senders == ranks)
        return ncclAllGather(ids + p, tile, size, ncclInt32,
          ctx.comms[r], w->stream);
      return ncclBroadcast(r == owner ? ids + p : tile, tile, size,
        ncclInt32, owner, ctx.comms[r], w->stream);
    })) return 1;
    for (int r = 0; r < ranks; ++r) {
      if (check_cuda(cudaSetDevice(ctx.devices[r]), "ID owner")) return 1;
      auto* w = ctx.workers[r];
      const auto& s = ctx.knn_shards[r];
      const auto* tile = reinterpret_cast<const int*>(w->current);
      tsne_route_incoming<<<blocks, 256, 0, w->stream>>>(
        s.incoming, reinterpret_cast<TsneOffset*>(w->gradient),
        tile, batch, size, s.first, s.rows, paired);
      if (check_cuda(cudaGetLastError(), "route t-SNE IDs")) return 1;
    }
    return 0;
  };
  return tsne_incoming_tiles(ctx.n, ranks, ctx.block_rows,
    ctx.knn_shards.front().k, exchange);
}

// NCCL can allocate communication buffers on the first reduce-scatter.
// Recheck the post-collective free bytes before admitting all owners.
static bool tsne_incoming_room(TsneOffset entries, std::size_t planned,
    std::size_t reserve, std::size_t available) {
  return available >= reserve &&
    entries <= std::min(planned, available - reserve) / sizeof(int);
}

static int tsne_prepare_incoming(MassiveTsneMultiCudaContext& ctx,
    bool& enabled, double* workspace) {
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
  if (tsne_nccl_group(ctx, "reduce t-SNE counts", [&](int r) {
    auto* w = ctx.workers[r];
    auto* count = reinterpret_cast<TsneOffset*>(w->gradient);
    return ncclReduceScatter(count, count + r * block, block, ncclUint64,
      ncclSum, ctx.comms[r], w->stream);
  })) return 1;
  // The first pinned batch slot is idle until optimization and holds
  // at least three floats. Enqueue all size reads before waiting.
  static_assert(sizeof(TsneOffset) <= 3 * sizeof(float));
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
        check_cuda(cudaMemcpyAsync(ctx.staged[2 * r].host, row + s.rows,
          sizeof(*row), cudaMemcpyDeviceToHost, w->stream),
          "get shard size")) return 1;
  }
  bool fit = true;
  TsneOffset sum = 0;
  for (int r = 0; r < ranks; ++r) {
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "check owner") ||
        check_cuda(cudaStreamSynchronize(ctx.workers[r]->stream),
          "confirm shard size")) return 1;
    std::memcpy(&entries[r], ctx.staged[2 * r].host, sizeof(TsneOffset));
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
  const bool paired = tsne_pair_cursor(sum,
    *std::max_element(entries.begin(), entries.end()));
  for (int r = 0; r < ranks; ++r) {
    auto* w = ctx.workers[r];
    auto* cursor = reinterpret_cast<TsneOffset*>(w->gradient);
    const auto& s = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "cursor owner")) return 1;
    if (paired) {
      tsne_seed_incoming<<<(s.rows - 1) / 256 + 1, 256, 0, w->stream>>>(
        cursor, s.incoming.row, s.rows);
      if (check_cuda(cudaGetLastError(), "seed incoming cursor")) return 1;
    } else if (check_cuda(cudaMemsetAsync(cursor, 0,
        s.rows * sizeof(*cursor), w->stream), "clear shard cursor")) return 1;
  }
  if (tsne_exchange_incoming(ctx, paired)) return 1;
  for (int r = 0; r < ranks; ++r) {
    auto& s = ctx.knn_shards[r];
    auto* w = ctx.workers[r];
    // No layout has been uploaded. Reuse the final receive buffer.
    auto* flag = reinterpret_cast<unsigned*>(w->current);
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "finalize owner") ||
        check_cuda(cudaMemsetAsync(flag, 0, sizeof(*flag), w->stream),
          "clear t-SNE incoming audit")) return 1;
    tsne_check_incoming<<<(s.rows - 1) / 256 + 1, 256, 0, w->stream>>>(
      s.incoming.row, reinterpret_cast<TsneOffset*>(w->gradient),
      s.rows, flag, paired);
    if (check_cuda(cudaGetLastError(), "audit incoming edges") ||
        check_cuda(cudaMemcpyAsync(ctx.staged[2 * r].host, flag,
          sizeof(*flag), cudaMemcpyDeviceToHost, w->stream),
          "get incoming audit")) return 1;
  }
  for (int r = 0; r < ranks; ++r) {
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "audit owner") ||
        check_cuda(cudaStreamSynchronize(ctx.workers[r]->stream),
          "finish incoming edges")) return 1;
    unsigned bad;
    std::memcpy(&bad, ctx.staged[2 * r].host, sizeof(bad));
    if (bad) {
      set_embedding_error("t-SNE incoming row lengths do not match.");
      return 1;
    }
    ctx.knn_shards[r].incoming_edges = entries[r];
  }
  // All owners passed. Sorting and remapping use the same stream on
  // each GPU, so preparing row keys needs no host barrier here.
  for (int r = 0; r < ranks; ++r) {
    const auto& s = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "order owner") ||
        tsne_order_incoming(s.incoming, s.rows, ctx.workers[r]->stream))
      return 1;
  }
  if (tsne_team::prepare(ctx, workspace)) return 1;
  enabled = true;
  return 0;
}
#endif
