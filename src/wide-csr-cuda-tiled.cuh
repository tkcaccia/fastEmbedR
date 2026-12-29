// With sufficient device memory, retain both directions until all owners
// have consumed them. Only row boundaries go through the host. Otherwise
// stage incoming records in RAM and regenerate outgoing keys per tile.
constexpr int wide_tile_rows = 1 << 18;
constexpr WideRecordCount wide_target_records = 8LL << 20;

struct WideExchange {
  WideExchange(int device, WideRecordCount count) : sorted(device, count) {}
  ~WideExchange() { cudaSetDevice(sorted.device); }
  WideBuildRecords sorted;
  CudaWorkspace local{false};
  WideEdgeKey* keys = nullptr;
  float* weights = nullptr;
  std::vector<std::uint64_t> offsets;
  std::size_t bytes = 0;
};

__global__ void wide_reverse_records(const WideEdgeKey* keys,
    const float* weights, WideEdgeKey* reverse, float* values,
    WideRecordCount count) {
  const auto i = static_cast<WideRecordCount>(blockIdx.x) * blockDim.x +
    threadIdx.x;
  if (i >= count) return;
  const auto key = keys[i];
  reverse[i] = (key >> 32) | (key << 32);
  values[i] = -weights[i];
}

bool wide_can_exchange(int n, int k, int block, const int* devices,
    int cards, double limit, std::size_t reserve = 0) {
  if (8.0 * cards * (n + 1.0) > 12.0 * n * k) return false;
  const auto items = static_cast<WideRecordCount>(block) * k;
  // Bound the worst possible owner skew, including sort and tile scratch.
  if (items > INT_MAX) return false;
  const double bound = 40.0 * items + 8.0 * n * (k + 1.0) +
    8.0 * block + 512.0 * 1024 * 1024;
  for (int rank = 0; rank < cards; ++rank) {
    std::size_t free = 0, total = 0;
    wide_build_check(cudaSetDevice(devices[rank]), "graph budget device");
    wide_build_check(cudaMemGetInfo(&free, &total), "graph exchange budget");
    if (reserve >= free || bound >
        0.85 * std::min(limit, static_cast<double>(free - reserve))) {
      return false;
    }
  }
  return true;
}

struct WideHostTile {
  std::unique_ptr<WideEdgeKey[]> keys;
  std::unique_ptr<float[]> weights;
  WideRecordCount size;
  std::unique_ptr<WideExchange> device;

  WideRecordCount lower(int row) const {
    if (device) return device->offsets[row];
    return std::lower_bound(keys.get(), keys.get() + size,
      static_cast<WideEdgeKey>(row) << 32) - keys.get();
  }
};

using WideTiles = std::vector<WideHostTile>;
using WideTileRanks = std::vector<WideTiles>;

WideTiles exchange_wide_tiles(const WideNeighborSource& source, int first,
    int rows, int device, double limit, float2* parameters) {
  const auto count = static_cast<WideRecordCount>(rows) * source.k;
  auto cache = std::make_unique<WideExchange>(device, count);
  auto& sorted = cache->sorted;
  sorted.allocate(0, limit);
  pack_wide_records(sorted, source, first, rows, true, limit, parameters);
  const auto outgoing = sorted.bytes / 2;
  const auto bounds = align_bytes(sizeof(std::uint64_t) * (source.n + 1ULL));
  wide_build_require(sorted.bytes, outgoing + bounds, limit);
  if (cache->local.init(outgoing, "wide graph outgoing edges"))
    throw std::runtime_error(embedding_last_error);
  cache->keys = cache->local.alloc<WideEdgeKey>(count, "local keys");
  cache->weights = cache->local.alloc<float>(count, "local weights");
  if (!cache->keys || !cache->weights)
    throw std::runtime_error(embedding_last_error);
  wide_reverse_records<<<wide_build_blocks(count), wide_build_threads>>>(
    sorted.keys.Current(), sorted.weights.Current(), cache->keys,
    cache->weights, count);
  wide_build_check(cudaGetLastError(), "wide graph reverse edges");
  sorted.sort(outgoing, limit);
  sorted.release_scratch_weights();
  cache->bytes = sorted.bytes + outgoing;
  CudaWorkspace work{false};
  if (work.init(bounds, "wide graph exchange boundaries"))
    throw std::runtime_error(embedding_last_error);
  auto* offsets = work.alloc<std::uint64_t>(source.n + 1ULL, "row boundaries");
  if (!offsets) throw std::runtime_error(embedding_last_error);
  const auto bins = wide_build_blocks(source.n + 1LL);
  wide_compact_offsets<<<bins, wide_build_threads>>>(source.n, count,
    static_cast<const WideRecordCount*>(nullptr), sorted.keys.Current(),
    offsets, 0);
  wide_build_check(cudaGetLastError(), "wide graph row ranges");
  cache->offsets.resize(source.n + 1ULL);
  wide_build_check(cudaMemcpy(cache->offsets.data(), offsets,
    cache->offsets.size() * sizeof(*offsets), cudaMemcpyDeviceToHost),
    "wide graph exchange ranges");
  WideTiles result;
  result.push_back({nullptr, nullptr, count, std::move(cache)});
  return result;
}

WideTiles stage_wide_tiles(const WideNeighborSource& source, int first,
    int rows, int device, double limit, float2* parameters) {
  const auto batch = std::min(rows, wide_tile_rows);
  WideBuildRecords records(device,
    static_cast<WideRecordCount>(batch) * source.k);
  records.allocate(0, limit);
  WideTiles staged;
  staged.reserve((rows - 1) / batch + 1);
  for (int offset = 0; offset < rows;) {
    const int active = std::min(batch, rows - offset);
    records.items = static_cast<WideRecordCount>(active) * source.k;
    pack_wide_records(records, source, first + offset, active, true,
      limit, parameters + offset);
    records.sort(0, limit);
    auto keys = std::unique_ptr<WideEdgeKey[]>(new WideEdgeKey[records.items]);
    wide_build_check(cudaMemcpy(keys.get(), records.keys.Current(),
      records.items * sizeof(WideEdgeKey), cudaMemcpyDeviceToHost),
      "wide graph stage keys to host");
    const auto last = std::lower_bound(keys.get(), keys.get() + records.items,
      ULLONG_MAX) - keys.get();
    auto weights = std::unique_ptr<float[]>(new float[last]);
    if (last) {
      wide_build_check(cudaMemcpy(weights.get(), records.weights.Current(),
        last * sizeof(float), cudaMemcpyDeviceToHost),
        "wide graph stage weights to host");
    }
    staged.push_back({std::move(keys), std::move(weights), last, nullptr});
    offset += active;
  }
  return staged;
}


WideRecordCount wide_tile_count(const WideTileRanks& staged,
    int first, int end) {
  WideRecordCount count = 0;
  for (const auto& source : staged) {
    for (const auto& tile : source) count += tile.lower(end) - tile.lower(first);
  }
  return count;
}

void ingest_wide_tiles(WideBuildRecords& records, const WideTileRanks& staged,
    int first, int end, int owner, WideRecordCount output, double& routed) {
  for (std::size_t rank = 0; rank < staged.size(); ++rank) {
    for (const auto& tile : staged[rank]) {
      const auto begin = tile.lower(first);
      const auto length = tile.lower(end) - begin;
      if (!length) continue;
      if (tile.device && tile.device->sorted.device == records.device) {
        auto& src = tile.device->sorted;
        wide_build_check(cudaMemcpyAsync(records.keys.Current() + output,
          src.keys.Current() + begin, length * sizeof(WideEdgeKey),
          cudaMemcpyDeviceToDevice), "wide graph local incoming keys");
        wide_build_check(cudaMemcpyAsync(records.weights.Current() + output,
          src.weights.Current() + begin, length * sizeof(float),
          cudaMemcpyDeviceToDevice), "wide graph local incoming weights");
      } else if (tile.device) {
        auto& src = tile.device->sorted;
        wide_build_check(cudaMemcpyPeerAsync(records.keys.Current() + output,
          records.device, src.keys.Current() + begin, src.device,
          length * sizeof(WideEdgeKey)), "wide graph CUDA key transfer");
        wide_build_check(cudaMemcpyPeerAsync(records.weights.Current() + output,
          records.device, src.weights.Current() + begin, src.device,
          length * sizeof(float)), "wide graph CUDA weight transfer");
      } else {
        wide_build_check(cudaMemcpy(records.keys.Current() + output,
          tile.keys.get() + begin, length * sizeof(WideEdgeKey),
          cudaMemcpyHostToDevice), "wide graph owner keys");
        wide_build_check(cudaMemcpy(records.weights.Current() + output,
          tile.weights.get() + begin, length * sizeof(float),
          cudaMemcpyHostToDevice), "wide graph owner weights");
      }
      if (rank != static_cast<std::size_t>(owner)) routed += length;
      output += length;
    }
  }
  if (output != records.items) {
    throw std::runtime_error("CUDA fuzzy graph staged record count differs.");
  }
}

float build_staged_owner(WideDiffusionShard& shard,
    const WideNeighborSource& source, const WideTileRanks& staged, int owner,
    double limit, double& routed, float2* parameters) {
  const auto* local = staged[owner].front().device.get();
  if (local) limit -= local->bytes;
  const int end = shard.first + shard.rows;
  const auto records_in = [&](int first, int rows) {
    return static_cast<WideRecordCount>(rows) * source.k +
      wide_tile_count(staged, first, first + rows);
  };
  const auto raw = records_in(shard.first, shard.rows);
  shard.edges = raw;
  shard.graph_bytes = wide_graph_bytes(shard.rows, shard.edges);
  wide_build_require(0, shard.graph_bytes, limit);
  if (allocate_wide_graph(shard)) {
    throw std::runtime_error(embedding_last_error);
  }
  shard.edges = 0;
  std::size_t free_bytes = 0, total_bytes = 0;
  wide_build_check(cudaMemGetInfo(&free_bytes, &total_bytes),
    "wide graph owner workspace budget");
  const double available = std::min(
    std::max(0.0, limit - shard.graph_bytes), 0.9 * free_bytes);
  routed = 0;
  float maximum = 0;
  for (int first = shard.first; first < end;) {
    int rows = std::min(wide_tile_rows, end - first);
    auto count = records_in(first, rows);
    const auto work_bytes = [&](int active, WideRecordCount items) {
      const auto upload = static_cast<std::size_t>(
        wide_knn_upload_rows(active, source.k)) * source.k;
      return wide_build_record_bytes(items) +
        2 * align_bytes(upload * sizeof(int));
    };
    while (rows > 1 && (count > wide_target_records ||
        work_bytes(rows, count) > 0.9 * available)) {
      rows /= 2;
      count = records_in(first, rows);
    }
    const auto outgoing = static_cast<WideRecordCount>(rows) * source.k;
    WideBuildRecords records(shard.device, count);
    records.allocate(shard.graph_bytes, limit);
    if (local) {
      const auto start = static_cast<std::size_t>(first - shard.first) *
        source.k;
      wide_build_check(cudaMemcpyAsync(records.keys.Current(),
        local->keys + start, outgoing * sizeof(WideEdgeKey),
        cudaMemcpyDeviceToDevice), "wide local outgoing keys");
      wide_build_check(cudaMemcpyAsync(records.weights.Current(),
        local->weights + start, outgoing * sizeof(float),
        cudaMemcpyDeviceToDevice), "wide local outgoing weights");
    } else {
      pack_wide_records(records, source, first, rows, false,
        limit - shard.graph_bytes, parameters + (first - shard.first));
    }
    ingest_wide_tiles(records, staged, first, first + rows, owner, outgoing,
      routed);
    records.sort(shard.graph_bytes, limit);
    const auto weight = wide_build_dispatch(count, [&](auto items) {
      return compact_wide_records_typed(shard, records, items, limit,
        first, rows);
    });
    maximum = std::max(maximum, weight);
    first += rows;
  }
  return maximum;
}
