// SPDX-License-Identifier: MIT
// With complete incoming rows, each owner has its entire attraction.
// Preserve the global FFT, including the global normalizer. Only the real
// values in the active square are needed to interpolate its three fields.
static std::size_t tsne_grid_payload(int ranks, int block, int grid) {
  if (ranks != 2 || block <= 0 || grid < 2 || grid > 1024) return 0;
  const auto bytes = 4 * sizeof(double) +
    3 * std::size_t(grid) * grid * sizeof(float);
  // One side of every owner has at least floor(ranks / 2) free blocks.
  const auto room = std::size_t(ranks / 2) * block * sizeof(float2);
  return bytes <= room ? bytes : 0;
}

static float* tsne_grid_buffer(MassiveTsneMultiCudaContext& ctx, int rank) {
  // Store the grid at the opposite end from the owned gradient block.
  const auto skip = rank < int(ctx.devices.size() / 2) ?
    2 * std::size_t(rank + 1) * ctx.block_rows : 0;
  return ctx.workers[rank]->gradient + skip;
}

static int tsne_prepare_owner_grid(MassiveTsneMultiCudaContext& ctx,
    std::size_t payload) {
  for (int r = 0; r < int(ctx.devices.size()); ++r) {
    auto& shard = ctx.knn_shards[r];
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "layout timer device") ||
        check_cuda(cudaEventCreate(&shard.centered), "centering event") ||
        check_cuda(cudaEventCreate(&shard.gathered), "layout gather event"))
      return 1;
    auto& w = *ctx.workers[r];
    if (r && (check_cuda(cudaEventCreate(&w.interpolate_start),
          "peer interpolation start event") ||
        check_cuda(cudaEventCreate(&w.interpolate_end),
          "peer interpolation end event"))) return 1;
  }
  ctx.grid_bytes = payload;
  return check_cuda(cudaSetDevice(ctx.devices[0]), "grid coordinator") ||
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

static int tsne_interpolate_owner_grid(MassiveTsneMultiCudaContext& ctx) {
  auto& root = *ctx.workers[0];
  const auto grid = root.grid_stream.get();
  if (massive_umap_nccl_check(ncclGroupStart(), "start grid sharing"))
    return 1;
  int error = 0;
  for (int r = 0; r < int(ctx.devices.size()); ++r) {
    float* buffer = tsne_grid_buffer(ctx, r);
    error |= massive_umap_nccl_check(ncclBroadcast(
      buffer, buffer, ctx.grid_bytes, ncclUint8, 0, ctx.comms[r],
      r ? ctx.workers[r]->stream : grid), "share t-SNE grid");
  }
  error |= massive_umap_nccl_check(ncclGroupEnd(), "end grid sharing");
  if (error || check_cuda(cudaSetDevice(ctx.devices[0]), "grid root") ||
      check_cuda(cudaEventRecord(ctx.grid_sent, grid), "grid sent") ||
      check_cuda(cudaStreamWaitEvent(root.stream, ctx.grid_sent, 0),
        "wait for grid broadcast")) return 1;
  for (int r = 0; r < int(ctx.devices.size()); ++r) {
    auto& w = *ctx.workers[r];
    const auto& s = ctx.knn_shards[r];
    const int g = root.grid_size, f = root.fft_size;
    const auto* stats = reinterpret_cast<double*>(tsne_grid_buffer(ctx, r));
    const auto* q2 = reinterpret_cast<const float*>(stats + 4);
    const auto offset = 2 * std::size_t(s.first);
    if (check_cuda(cudaSetDevice(ctx.devices[r]), "grid owner") ||
        check_cuda(cudaEventRecord(w.interpolate_start, w.stream),
          "start owner interpolation")) return 1;
    // The packed stride is g, but the FFT scaling still uses (2g)^2.
    opentsne_fft_repulsive_gradient_kernel<<<(s.rows - 1) / 256 + 1,
      256, 0, w.stream>>>(w.current + offset, w.gradient + offset,
      q2, q2 + g * g, q2 + 2 * g * g, stats, s.rows, g, g,
      1.0f / float(f * f), ctx.n, true);
    if (check_cuda(cudaGetLastError(), "interpolate t-SNE owner grid") ||
        check_cuda(cudaEventRecord(w.interpolate_end, w.stream),
          "finish owner interpolation")) return 1;
  }
  return 0;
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
  if (!rank && (add(ctx.pack_seconds, w.repulsion_end, ctx.grid_packed) ||
      add(ctx.broadcast_seconds, ctx.grid_packed, ctx.grid_sent)))
    return 1;
  auto& s = ctx.knn_shards[rank];
  return add(s.interpolation_seconds,
             w.interpolate_start, w.interpolate_end) ||
    add(s.gathered_seconds, s.centered, s.gathered) ||
    add(s.joined_seconds, s.end, w.interpolate_start);
}
