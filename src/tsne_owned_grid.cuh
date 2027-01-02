// SPDX-License-Identifier: MIT
// Each rank deposits only its own coordinates. One FFT covers the entire
// layout. Each owner interpolates three shared fields after its attraction
// is complete, either locally or by reducing the directed contributions.
static float* tsne_grid_buffer(MassiveTsneMultiCudaContext& ctx, int rank) {
  auto& root = *ctx.workers[0];
  // Direct IDs accumulate attraction into the entire gradient. The root
  // uses the q plane instead. It is free until the FFT multiplication,
  // then free again after normalization. Each payload fits in one plane.
  if (!rank && root.compact_end)
    return reinterpret_cast<float*>(root.slab + 5ull * root.fft_size *
      root.fft_size);
  // Peers finish reducing bins before attraction clears the gradient.
  // After reduce-scatter only the owned gradient rows are still live.
  const auto padded = ctx.devices.size() * ctx.block_rows;
  const auto bins = 3ull * ctx.workers[0]->grid_size *
    ctx.workers[0]->grid_size * sizeof(TsneBin);
  const auto space = std::max<std::size_t>(bins, ctx.grid_bytes);
  const auto end = std::min<std::size_t>(padded / 2, (space + 7) / 8);
  const auto skip = rank < int(ctx.devices.size() / 2) ?
    2 * (padded - end) : 0;
  return ctx.workers[rank]->gradient + skip;
}

// Use the same inactive gradient range for the integer partial grid and
// the subsequent, smaller floating-point broadcast. They never coexist.
static std::size_t tsne_deposit_workspace(
    MassiveTsneMultiCudaContext& ctx) {
  const int ranks = int(ctx.devices.size());
  const int grid = ctx.workers[0]->grid_size;
  if ((ranks != 2 && ranks != 4 && ranks != 8) ||
      grid <= 0 || grid > 1024 ||
      ctx.workers[0]->layout_blocks < ranks) return 0;
  const auto bytes = 3 * std::size_t(grid) * grid * sizeof(TsneBin);
  const auto room = std::size_t(ranks / 2) * ctx.block_rows * sizeof(float2);
  if (bytes > room) return 0;
  for (int r = 0; r < ranks; ++r) {
    auto* grid_base = tsne_grid_buffer(ctx, r);
    if (reinterpret_cast<std::uintptr_t>(grid_base) % alignof(TsneBin))
      return 0;
  }
  return bytes;
}

// Bounds use only the centered canonical rows owned by each rank.
// The packed layout exchanged by NCCL is a separate allocation.
static int tsne_owner_bins(MassiveTsneMultiCudaContext& ctx,
    bool ahead) {
  auto& root = *ctx.workers[0];
  const int ranks = int(ctx.devices.size());
  const int g = root.grid_size;
  const int blocks = root.layout_blocks / ranks;
  const int count = 4 * blocks;
  for (int r = 0; r < ranks; ++r) {
    auto& w = *ctx.workers[r];
    const auto& s = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "t-SNE bounds device"))
      return 1;
    opentsne_layout_stats_blocks_kernel<<<blocks, 256,
      1024 * sizeof(double), w.stream>>>(w.current + 2ull * s.first,
      w.partial + r * count, s.rows);
    if (check_cuda(cudaGetLastError(), "t-SNE owner bounds")) return 1;
  }
  // The combined bounds occupy at most the original partial workspace.
  if (tsne_nccl_group(ctx, "gather t-SNE bounds", [&](int r) {
    auto& w = *ctx.workers[r];
    return ncclAllGather(w.partial + r * count, w.partial, count,
      ncclFloat64, ctx.comms[r], w.stream);
  })) return 1;
  for (int r = 0; r < ranks; ++r) {
    auto& w = *ctx.workers[r];
    const auto& s = ctx.knn_shards[r];
    auto* bins = reinterpret_cast<TsneBin*>(tsne_grid_buffer(ctx, r));
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "t-SNE deposit device"))
      return 1;
    const auto stream = ahead ? w.grid_stream.get() : w.stream;
    if (ahead && (check_cuda(cudaEventRecord(s.bounds_ready, w.stream),
          "record owner bounds") ||
        check_cuda(cudaStreamWaitEvent(stream, s.bounds_ready, 0),
          "wait for owner bounds"))) return 1;
    if (check_cuda(cudaMemsetAsync(bins, 0, ctx.deposit_bytes, stream),
          "clear partial t-SNE grid")) return 1;
    opentsne_finalize_layout_stats_kernel<<<1, 256,
      1024 * sizeof(double), stream>>>(
      w.partial, w.stats, blocks * ranks, g, ctx.n);
    if (check_cuda(cudaGetLastError(), "global t-SNE bounds")) return 1;
    opentsne_fft_scatter_kernel<<<(s.rows - 1) / 256 + 1, 256, 0,
      stream>>>(w.current + 2ull * s.first, bins, bins + g * g,
      bins + 2 * g * g, w.stats, s.rows, g, g, w.partial);
    if (check_cuda(cudaGetLastError(), "deposit t-SNE owner grid") ||
        (ahead && check_cuda(cudaEventRecord(s.bins_ready, stream),
          "record local t-SNE bins"))) return 1;
  }
  return 0;
}

// The first layout and replacements have no prepared bins. Subsequent
// bins are ready at the preceding step's barrier, before reduction.
static int tsne_deposit_grid(MassiveTsneMultiCudaContext& ctx,
    const TsneBin*& reduced, bool mapped) {
  auto& root = *ctx.workers[0];
  // Prepared bins use scratch outside the attraction rows. The previous
  // barrier joined all deposit streams and consumed their bin timers.
  ctx.reduce_ahead = mapped && ctx.bins_pending;
  const auto stream = ctx.reduce_ahead ? root.grid_stream.get() : root.stream;
  if (check_cuda(cudaEventRecord(root.repulsion_start, stream),
        "start t-SNE deposition")) return 1;
  if (!ctx.bins_pending && tsne_owner_bins(ctx, false)) return 1;
  ctx.bins_pending = false;
  // Match the unsigned CUDA atomic sums. Convert to float only on root.
  if (tsne_nccl_group(ctx, "reduce t-SNE grid", [&](int r) {
    auto* bins = tsne_grid_buffer(ctx, r);
    auto& w = *ctx.workers[r];
    return ncclReduce(bins, bins, ctx.deposit_bytes / sizeof(TsneBin),
      ncclUint64, ncclSum, 0, ctx.comms[r],
      ctx.reduce_ahead ? w.grid_stream.get() : w.stream);
  })) return 1;
  if (ctx.reduce_ahead) {
    for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
      const auto& s = ctx.knn_shards[r];
      if (check_cuda(cudaSetDevice(ctx.devices[r]), "t-SNE grid device") ||
          check_cuda(cudaEventRecord(s.bins_ready,
            ctx.workers[r]->grid_stream.get()), "mark t-SNE reduction"))
        return 1;
    }
  }
  reduced = reinterpret_cast<TsneBin*>(tsne_grid_buffer(ctx, 0));
  return check_cuda(cudaSetDevice(ctx.devices[0]), "select t-SNE FFT") ||
    check_cuda(cudaEventRecord(ctx.deposited, stream),
      "finish t-SNE deposition") ||
    (!ctx.reduce_ahead && check_cuda(cudaStreamWaitEvent(
      root.grid_stream.get(), ctx.deposited, 0), "wait for t-SNE deposit"));
}

// A completed root sum alone does not release peer input buffers. Join
// after local attraction, before the next collective on each communicator.
static int tsne_join_reduction(MassiveTsneMultiCudaContext& ctx) {
  if (!ctx.reduce_ahead) return 0;
  for (std::size_t r = 0; r < ctx.devices.size(); ++r) {
    const auto& s = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "t-SNE join device") ||
        check_cuda(cudaStreamWaitEvent(ctx.workers[r]->stream,
          s.bins_ready, 0), "join t-SNE grid reduction")) return 1;
  }
  ctx.reduce_ahead = false;
  ++ctx.reduction_steps;
  return 0;
}

static int tsne_prepare_owner_grid(MassiveTsneMultiCudaContext& ctx,
    std::size_t payload) {
  ctx.deposit_bytes = tsne_deposit_workspace(ctx);
  for (int r = 0; r < int(ctx.devices.size()); ++r) {
    auto& shard = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "layout timer device") ||
        check_cuda(cudaEventCreate(&shard.centered), "centering event") ||
        check_cuda(cudaEventCreate(&shard.gathered), "layout gather event"))
      return 1;
    auto& w = *ctx.workers[r];
    if (ctx.deposit_bytes && (w.grid_stream.init() ||
        check_cuda(cudaEventCreate(&shard.bounds_ready), "bounds event") ||
        check_cuda(cudaEventCreate(&shard.bins_ready), "bin event")))
      return 1;
    if (r && (check_cuda(cudaEventCreate(&w.interpolate_start),
          "peer interpolation start event") ||
        check_cuda(cudaEventCreate(&w.interpolate_end),
          "peer interpolation end event"))) return 1;
  }
  ctx.grid_bytes = payload;
  return check_cuda(cudaSetDevice(ctx.devices[0]), "grid coordinator") ||
    (ctx.deposit_bytes && check_cuda(cudaEventCreate(&ctx.deposited),
      "t-SNE deposit marker")) ||
    check_cuda(cudaEventCreate(&ctx.grid_packed), "grid packed event") ||
    check_cuda(cudaEventCreate(&ctx.grid_sent), "grid broadcast event");
}

__global__ void tsne_pack_fft_real(const cufftComplex* fields,
    const double* stats, float* buffer, int grid, int stride) {
  const int p = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= grid * grid) return;
  if (p < 4) reinterpret_cast<double*>(buffer)[p] = stats[p];
  auto* data = buffer + 4 * sizeof(double) / sizeof(float);
  const int from = (p / grid) * stride + p % grid;
  for (int j = 0; j < 3; ++j)
    data[j * grid * grid + p] = fields[j * stride * stride + from].x;
}

static int tsne_pack_owner_grid(MassiveTsneMultiCudaContext& ctx) {
  auto& root = *ctx.workers[0];
  const int g = root.grid_size, f = root.fft_size;
  const auto stream = root.grid_stream.get();
  tsne_pack_fft_real<<<(g * g + 255) / 256, 256, 0, stream>>>(
    root.slab + 6 * f * f, root.stats, tsne_grid_buffer(ctx, 0), g, f);
  return check_cuda(cudaGetLastError(), "pack t-SNE FFT fields") ||
    check_cuda(cudaEventRecord(ctx.grid_packed, stream), "grid packed");
}

static int tsne_share_owner_grid(MassiveTsneMultiCudaContext& ctx) {
  auto& root = *ctx.workers[0];
  // For direct IDs, use the same stream as gradient reduce-scatter
  // on every rank. The root additionally waits for the packed fields.
  const auto grid = root.compact_end ? root.stream : root.grid_stream.get();
  if (root.compact_end &&
      (check_cuda(cudaSetDevice(ctx.devices[0]), "t-SNE grid owner") ||
       check_cuda(cudaStreamWaitEvent(grid, ctx.grid_packed, 0),
         "join t-SNE grid") ||
       check_cuda(cudaEventRecord(ctx.grid_ready, grid),
         "start t-SNE grid broadcast"))) return 1;
  if (tsne_nccl_group(ctx, "share t-SNE grid", [&](int r) {
    float* buffer = tsne_grid_buffer(ctx, r);
    return ncclBroadcast(buffer, buffer, ctx.grid_bytes, ncclUint8, 0,
      ctx.comms[r], r ? ctx.workers[r]->stream : grid);
  })) return 1;
  if (check_cuda(cudaSetDevice(ctx.devices[0]), "grid root") ||
      check_cuda(cudaEventRecord(ctx.grid_sent, grid), "grid sent") ||
      (!root.compact_end &&
       check_cuda(cudaStreamWaitEvent(root.stream, ctx.grid_sent, 0),
         "wait for grid broadcast"))) return 1;
  return 0;
}

// All attraction slices have returned before the grid is shared. Each
// thread reads only its own position, so it can advance that row in place.
static int tsne_update_owner_2d(MassiveTsneMultiCudaContext& ctx, int rank,
    std::size_t offset, int rows, int blocks, float rate, float momentum,
    float min_gain, float max_step) {
  auto& w = *ctx.workers[rank];
  const auto state = ctx.file_backed ? 0 : offset;
  constexpr auto scratch = 2u * 256u * sizeof(double);
  if (!ctx.grid_bytes) {
    opentsne_update_reduce_kernel<<<blocks, 256, scratch, w.stream>>>(
      w.current + offset, w.gradient + offset, w.gains + state,
      w.update + state, w.partial, rows, rate, momentum, min_gain, max_step);
    return check_cuda(cudaGetLastError(), "update t-SNE owner");
  }
  const auto& root = *ctx.workers[0];
  const auto* stats = reinterpret_cast<const double*>(
    tsne_grid_buffer(ctx, rank));
  const int f = root.fft_size;
  if (check_cuda(cudaEventRecord(w.interpolate_start, w.stream),
        "start t-SNE owner update")) return 1;
  // The packed stride is g, but the FFT scaling still uses (2g)^2.
  opentsne_update_reduce_kernel<true><<<blocks, 256, scratch, w.stream>>>(
    w.current + offset, w.gradient + offset, w.gains + state,
    w.update + state, w.partial, rows, rate, momentum, min_gain, max_step,
    stats, root.grid_size, 1.0f / float(f * f), ctx.n);
  return check_cuda(cudaGetLastError(), "interpolate and update t-SNE") ||
    check_cuda(cudaEventRecord(w.interpolate_end, w.stream),
      "finish t-SNE owner update");
}

static int tsne_time_owner_grid(MassiveTsneMultiCudaContext& ctx,
    int rank) {
  auto& w = *ctx.workers[rank];
  auto add = [](double& total, cudaEvent_t begin, cudaEvent_t end) {
    float ms = 0;
    if (check_cuda(cudaEventElapsedTime(&ms, begin, end),
        "time owner grid")) return 1;
    total += ms / 1000.0;
    return 0;
  };
  auto& s = ctx.knn_shards[rank];
  if (!rank) {
    if (ctx.deposited && add(ctx.deposit_seconds, w.repulsion_start,
          ctx.deposited)) return 1;
    auto start = w.compact_end ? ctx.grid_ready : ctx.grid_packed;
    if (ctx.slices_done) {
      if (add(ctx.slice_seconds, s.end, ctx.slices_done) ||
          add(ctx.grid_wait_seconds, start, ctx.grid_ready)) return 1;
      start = ctx.grid_ready;
    }
    if (add(ctx.pack_seconds, w.repulsion_end, ctx.grid_packed) ||
        add(ctx.broadcast_seconds, start, ctx.grid_sent)) return 1;
  }
  if (ctx.bins_pending &&
      (add(s.bounds_seconds, s.centered, s.bounds_ready) ||
       add(s.bin_seconds, s.bounds_ready, s.bins_ready))) return 1;
  const auto start = ctx.bins_pending ? s.bounds_ready : s.centered;
  return add(s.interpolation_seconds,
             w.interpolate_start, w.interpolate_end) ||
    add(s.gathered_seconds, start, s.gathered) ||
    (s.end && add(s.joined_seconds, s.end, w.interpolate_start));
}
